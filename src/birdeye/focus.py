"""Eye localisation + sharpness scoring.

Localisation: the main path is the GroundingDINO detector (see detector.py).
The rule-based locator below is only a fallback when the detector finds no eye box.

Rule-based idea (pure local, no model download): a bird's eye has three
nearly constant features in a photo --
  1. it is the darkest small blob on the bird (pupil nearly pure black);
  2. it is a compact, roughly circular dark spot, while bills and wing
     shadows are elongated or large;
  3. it is surrounded by brighter tissue (eye ring, eyelids, head feathers)
     and the pupil usually holds a small catchlight.
So candidates are collected with "dark connected components + area/roundness
filter + bright ring + catchlight" and sharpness is then measured in a small
window around each candidate: the eye is the most detailed spot on the head,
and when in focus its pixel-level high-frequency energy is clearly higher than
its surroundings; when out of focus the whole head goes soft.

If no valid candidate is found (e.g. backlit silhouette, tiny bird), we fall
back to the sharpest tile on the body and flag it in the report for manual
review.
"""

from __future__ import annotations

import numpy as np

# Working scale: the bird crop is resized so its long side equals this, so different focal lengths / crops are comparable
CANONICAL_LONG_SIDE = 640
MAX_UPSCALE = 1.25
BLUR_RADIUS = 2
MIN_TILE_STD = 0.012

# Size range for an eye candidate (relative to bird area)
EYE_AREA_MIN = 0.0004
EYE_AREA_MAX = 0.02


def _box_blur(a: np.ndarray, r: int) -> np.ndarray:
    r = int(r)
    if r <= 0:
        return a
    pad = np.pad(a, r, mode="edge")
    c = np.cumsum(np.cumsum(pad, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    k = 2 * r + 1
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def _grad_mag(g: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    return np.abs(gx) + np.abs(gy)


def tile_metrics(gray: np.ndarray) -> dict:
    """High-frequency energy: pixel-level gradient energy minus gradient energy after blurring, normalised by luminance."""
    lum = float(np.mean(np.abs(gray))) + 1e-6
    acu = float(_grad_mag(gray).mean()) / lum
    acu_b = float(_grad_mag(_box_blur(gray, BLUR_RADIUS)).mean()) / lum
    return {"hf": acu - acu_b, "acutance": acu, "acutance_blur": acu_b,
            "std": float(gray.std()), "lum": lum}


def _resize_long_side(arr: np.ndarray, long_side: int, max_upscale: float = MAX_UPSCALE) -> np.ndarray:
    from PIL import Image

    h, w = arr.shape[:2]
    cur = max(h, w)
    if cur == long_side:
        return arr
    scale = long_side / cur
    if scale > 1.0:
        scale = min(scale, max_upscale)
    if abs(scale - 1.0) < 0.02:
        return arr
    nw, nh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
    pil = Image.fromarray(arr.astype(np.uint8))
    return np.asarray(pil.resize((nw, nh), Image.LANCZOS if scale < 1 else Image.BICUBIC))


# ---------------------------------------------------------------- eye candidates

def locate_eye_candidates(gray: np.ndarray, coverage: np.ndarray, top_k: int = 4,
                          roi: tuple[int, int, int, int] | None = None) -> list[dict]:
    """Find "dark, round, brighter outside" blobs on the bird; return candidates in normalised coordinates.

    roi=(x0,y0,x1,y1) pixel box: only search inside it (e.g. the bird-head box
    from the detector) so dark spots on wings or branches are not taken for eyes.
    """
    from scipy import ndimage as ndi

    if gray.max() > 1.5:          # scale to 0..1 so the thresholds make sense
        gray = gray / 255.0

    h, w = gray.shape
    if roi is not None:
        rx0, ry0, rx1, ry1 = roi
        rx0, ry0 = max(0, int(rx0)), max(0, int(ry0))
        rx1, ry1 = min(w, int(rx1)), min(h, int(ry1))
        if rx1 - rx0 < 6 or ry1 - ry0 < 6:
            return []
        cover = np.zeros_like(coverage, dtype=bool)
        cover[ry0:ry1, rx0:rx1] = True
        coverage = coverage & cover
        if not coverage.any():
            return []
    bg = ndi.uniform_filter(gray, size=max(9, int(min(h, w) * 0.05)))
    dark = (gray < bg - 0.055) & coverage
    if not dark.any():
        return []

    r = max(2, int(round(min(h, w) * 0.004)))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    disk = (xx ** 2 + yy ** 2) <= r * r
    opened = ndi.binary_opening(dark, structure=disk)
    if not opened.any():
        opened = dark

    lab, n = ndi.label(opened)
    if n == 0:
        return []

    bird_area = float(coverage.sum()) or 1.0
    # An eye is always surrounded by head feathers and stays away from the
    # bird's silhouette; claws, bill tips and wing tips sit on the outline --
    # use a distance transform to down-weight them.
    dist_map = ndi.distance_transform_edt(coverage)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        area = len(ys)
        if area < 6:
            continue
        bh = ys.max() - ys.min() + 1
        bw = xs.max() - xs.min() + 1
        fill = area / (bh * bw)
        if fill < 0.45 or max(bh, bw) / max(1, min(bh, bw)) > 2.2:
            continue                      # elongated (bill, feather edge) or sparse -> not an eye
        frac = area / bird_area
        if frac > EYE_AREA_MAX:
            continue                      # too large (whole shadow patch) -> not an eye
        cy, cx = float(ys.mean()), float(xs.mean())
        rad = max(3.0, max(bh, bw) * 1.1)

        y0, y1 = int(max(0, cy - rad * 2.5)), int(min(h, cy + rad * 2.5))
        x0, x1 = int(max(0, cx - rad * 2.5)), int(min(w, cx + rad * 2.5))
        if y1 - y0 < 3 or x1 - x0 < 3:
            continue
        patch = gray[y0:y1, x0:x1]
        ring = float(np.percentile(patch, 90))
        core_px = gray[ys, xs]
        core = float(np.percentile(core_px, 15))
        contrast = ring - core
        if contrast < 0.04:
            continue                      # no bright ring -> likely an ordinary shadow

        # Hallmark of an eye: a catchlight inside the pupil (much brighter than the pupil).
        # Bills and feather shadows are uniform dark blobs without such a highlight.
        blob = np.zeros_like(opened)
        blob[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] = (
            lab[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] == i
        )
        dil = ndi.binary_dilation(blob, iterations=max(1, int(round(rad * 0.25))))
        inner = gray[dil]
        catch = float(inner.max() - core) if inner.size else 0.0
        catch = max(0.0, catch - 0.15)

        score = contrast * (0.35 + fill) * (1.0 + 4.0 * min(1.0, catch))
        if frac > EYE_AREA_MAX * 3:
            score *= 0.35                  # down-weight oversized dark blobs (bill, large shadow)

        # Dark blobs too close to the outline (claws, bill tip, wing tip) cannot be eyes
        edge = float(dist_map[min(h - 1, int(cy)), min(w - 1, int(cx))])
        edge_factor = min(1.0, edge / (1.4 * rad + 1e-6))
        if edge_factor < 0.25:
            continue
        score *= edge_factor

        out.append({"x": cx / w, "y": cy / h, "r": rad / max(h, w),
                    "score": float(score), "contrast": float(contrast),
                    "fill": float(fill), "catch": float(catch), "edge": edge})

    out.sort(key=lambda d: -d["score"])
    return out[:top_k]


def candidates_from_boxes(eye_boxes: list[dict], shape: tuple[int, int]) -> list[dict]:
    """Convert detector eye boxes into candidates (same format as locate_eye_candidates).

    Coordinates in eye_boxes are 0..1 relative to the long side of the crop.
    """
    if not eye_boxes:
        return []
    h, w = shape
    L = float(max(h, w))
    out = []
    smax = max(b["conf"] for b in eye_boxes) or 1.0
    for b in eye_boxes[:3]:
        cx = (b["x0"] + b["x1"]) / 2 * L
        cy = (b["y0"] + b["y1"]) / 2 * L
        side = max(b["x1"] - b["x0"], b["y1"] - b["y0"]) * L
        out.append({
            "x": cx / w, "y": cy / h,
            "r": 0.55 * side / L,
            "score": float(b["conf"] / smax),
            "conf": float(b["conf"]),
            "source": "model",
        })
    return out


def eye_zone(cands: list[dict], shape: tuple[int, int]) -> np.ndarray:
    """Union of small discs around each candidate ("eye search zone"; radius scaled by candidate size)."""
    h, w = shape
    zone = np.zeros((h, w), dtype=bool)
    yy, xx = np.ogrid[:h, :w]
    for c in cands:
        cx, cy = c["x"] * w, c["y"] * h
        r = max(6.0, c["r"] * max(h, w) * 1.5)
        zone |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    return zone


def eye_patch(shape: tuple[int, int], cand: dict, half_scale: float = 0.6,
              min_half: int = 8, max_half: int = 24) -> tuple[int, int, int, int]:
    """Compute the scoring window (x0,y0,x1,y1) in pixels from an eye candidate.

    Convention: cand["r"] = 0.55 * eye-box side / long side. Recover the side
    length and use 0.6 * side as the half-window (slightly larger than the eye
    box, but not dominated by surrounding feathers).
    """
    h, w = shape[:2]
    L = float(max(h, w))
    side_px = cand["r"] / 0.55 * L
    half = int(max(min_half, min(max_half, round(half_scale * side_px))))
    cx, cy = cand["x"] * w, cand["y"] * h
    x0 = int(max(0, round(cx - half)))
    y0 = int(max(0, round(cy - half)))
    x1 = int(min(w, round(cx + half)))
    y1 = int(min(h, round(cy + half)))
    return x0, y0, x1, y1


# ------------------------------------------------- canonical eye-scale measurement

# Sharpness is measured with the eye box scaled to a fixed size, so a close-up
# bird and a distant bird are judged on the same scale (the old working-scale
# window mixed eye sizes from 8 to 100+ px and was not comparable).
EYE_CANON_SIDE = 36.0     # eye-box side (px) at measurement scale
EYE_CANON_MAX_UP = 5.0    # cap on upscale: beyond this the pixels are interpolated, not real detail
EYE_MIN_PROXY_SIDE = 6.0  # below this (proxy px) even the capped upscale leaves too few real pixels
CANON_MIN_PROXY_SIDE = 20.0  # canonical measurement trusted only at/above this proxy eye side (<=1.8x upscale)


def eye_hf_canonical(proxy_rgb: np.ndarray, cx: float, cy: float, side: float,
                     half_factor: float = 0.6) -> dict:
    """High-frequency energy of the eye window at canonical eye scale.

    cx, cy, side are in proxy pixels. A local patch (6x eye side) is extracted
    with edge padding, rescaled so the eye side becomes EYE_CANON_SIDE (upscale
    capped), and the window (half = half_factor x eye side, 8..26 px) is scored
    with tile_metrics. Returns {"ok", "hf", "eye_px", "scale"}.

    half_factor=0.6 (default) includes some surrounding plumage; a tighter
    half_factor (~0.3) isolates the eye itself, which matters for smooth-headed
    birds whose crisp eye is diluted by featureless surround in the wide window.
    """
    from PIL import Image

    if side < 2:
        return {"ok": False}
    h, w = proxy_rgb.shape[:2]
    scale = min(EYE_CANON_SIDE / side, EYE_CANON_MAX_UP)
    half_src = side * 3.0
    ix0, iy0 = int(np.floor(cx - half_src)), int(np.floor(cy - half_src))
    ix1, iy1 = int(np.ceil(cx + half_src)), int(np.ceil(cy + half_src))
    pl, pt = max(0, -ix0), max(0, -iy0)
    pr, pb = max(0, ix1 - w), max(0, iy1 - h)
    patch = proxy_rgb[max(0, iy0):min(h, iy1), max(0, ix0):min(w, ix1)]
    if patch.size == 0:
        return {"ok": False}
    if pl or pt or pr or pb:
        patch = np.pad(patch, ((pt, pb), (pl, pr), (0, 0)), mode="edge")
    nw, nh = max(8, int(round(patch.shape[1] * scale))), max(8, int(round(patch.shape[0] * scale)))
    im = Image.fromarray(patch.astype(np.uint8)).resize((nw, nh), Image.LANCZOS if scale < 1 else Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32)
    gray = arr @ np.array([0.299, 0.587, 0.114], np.float32) if arr.ndim == 3 else arr
    eye_px = side * scale
    half = int(max(8, min(26, round(half_factor * eye_px))))
    pcx, pcy = (cx - ix0 + pl) * scale, (cy - iy0 + pt) * scale
    x0, y0 = int(max(0, round(pcx - half))), int(max(0, round(pcy - half)))
    x1, y1 = int(min(nw, round(pcx + half))), int(min(nh, round(pcy + half)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return {"ok": False}
    m = tile_metrics(gray[y0:y1, x0:x1])
    return {"ok": True, "hf": float(m["hf"]), "eye_px": float(eye_px), "scale": float(scale)}


# ---------------------------------------------------------------- scoring

def score_region(rgb: np.ndarray, coverage: np.ndarray, eye_cands: list[dict] | None = None,
                 tile_long: int = 26) -> dict:
    if rgb.ndim == 3:
        gray = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    else:
        gray = rgb.astype(np.float32)

    h, w = gray.shape
    ts = max(14, int(round(tile_long * min(h, w) / CANONICAL_LONG_SIDE)))
    ts = min(ts, min(h, w))
    if ts < 8:
        return {"ok": False, "reason": "region too small"}

    ny = max(1, h // ts)
    nx = max(1, w // ts)
    ys = np.linspace(0, h - ts, ny).astype(int)
    xs = np.linspace(0, w - ts, nx).astype(int)

    zone = eye_zone(eye_cands, (h, w)) if eye_cands else None

    tiles = []
    for y in ys:
        for x in xs:
            cov = coverage[y : y + ts, x : x + ts]
            if cov.mean() < 0.5:
                continue
            t = gray[y : y + ts, x : x + ts]
            if t.std() < MIN_TILE_STD:
                continue
            m = tile_metrics(t)
            m["x"] = float((x + ts / 2) / w)
            m["y"] = float((y + ts / 2) / h)
            m["in_eye"] = bool(zone[y : y + ts, x : x + ts].mean() > 0.15) if zone is not None else True
            tiles.append(m)

    if not tiles:
        return {"ok": False, "reason": "no usable texture in bird region"}

    hf = np.array([t["hf"] for t in tiles])
    in_eye = np.array([t["in_eye"] for t in tiles])

    # With an eye candidate: measure a small window centred on the candidate
    # (window size derived from the eye-box size). Do NOT pick the sharpest tile
    # within a radius -- that gets stolen by sharper feathers or noise nearby and
    # no longer measures the eye.
    peak, eye_located = None, False
    if eye_cands:
        top = max(eye_cands, key=lambda c: c.get("score", 0.0))
        px0, py0, px1, py1 = eye_patch((h, w), top)
        if px1 - px0 >= 8 and py1 - py0 >= 8:
            pm = tile_metrics(gray[py0:py1, px0:px1])
            peak = {
                "x": float((px0 + px1) / 2 / w),
                "y": float((py0 + py1) / 2 / h),
                "hf": float(pm["hf"]),
                "std": float(pm["std"]),
                "in_eye": True,
                "patch": int(px1 - px0),
            }
            eye_located = True

    if peak is None:
        # No usable candidate: fall back to the sharpest tile on the body and flag "eye not located"
        peak = tiles[int(np.argmax(hf))]
        if zone is not None and in_eye.any():
            idx = in_eye.nonzero()[0]
            peak = tiles[int(idx[np.argmax(hf[idx])])]
            eye_located = True

    peak_hf = float(peak["hf"])

    body_excl = float(np.median(hf[hf < np.percentile(hf, 80)])) if len(hf) > 3 else float(np.median(hf))
    ratio_body = peak_hf / (body_excl + 1e-6) if peak_hf > 0 else 0.0

    return {
        "ok": True,
        "peak": peak,
        "peak_hf": peak_hf,
        "body_hf": body_excl,
        "ratio_body": float(ratio_body),
        "n_tiles": len(tiles),
        "tile_px": int(ts),
        "eye_located": bool(eye_located),
        "hf_max": float(hf.max()),
        "hf_median": float(np.median(hf)),
        "tiles": tiles,
    }


def grade(score: float) -> str:
    if score >= 60:
        return "Sharp"
    if score >= 32:
        return "Check"
    return "Blurry"


def combine(peak_hf: float, ratio_body: float, global_ratio: float,
            eye_located: bool = True, k: float = 0.33) -> float:
    """Combine into a 0-100 score (hf measured in the small window at the eye-box centre).

    At working scale (bird long side = 640), window hf at the eye is roughly:
      sharp eye ~0.18-0.66, slightly soft 0.13-0.18, clearly out of focus <0.13.
    So:
      s_abs = (peak_hf / k) ** 0.85   -> k=0.33 at working scale, k=0.26 at canonical eye scale
    Penalise when the eye is clearly softer than the body (ratio_body < 1,
    focus is elsewhere), and slightly when something else in the frame is
    sharper (global_ratio < 1).
    """
    s_abs = min(1.0, max(0.0, peak_hf / k))
    s = 100.0 * (s_abs ** 0.85)
    if ratio_body < 1.0:
        s *= max(0.55, 0.6 + 0.4 * ratio_body)
    s *= 0.88 + 0.12 * min(1.0, max(0.0, global_ratio))
    if not eye_located:
        s *= 0.9
    return float(min(100.0, max(0.0, s)))
