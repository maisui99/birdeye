"""Per-image analysis pipeline."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import birdcheck, bridge, detector
from .focus import (
    CANONICAL_LONG_SIDE,
    CANON_MIN_PROXY_SIDE,
    _resize_long_side,
    candidates_from_boxes,
    combine,
    eye_hf_canonical,
    grade,
    score_region,
    tile_metrics,
)

# Normalisation constant for the absolute sharpness term at canonical eye scale
# (eye box rescaled to 36 px). Calibrated on a 558-photo scan: sharp eyes cluster
# at hf 0.18-0.42, soft eyes 0.07-0.15, out-of-focus eyes < 0.09.
K_CANON = 0.26
# Smooth-plumage rescue: a tight eye window (half = TIGHT_HALF x eye side) that is
# strong in absolute terms (>= TIGHT_MIN_HF) AND much stronger than the wide
# window (>= TIGHT_RATIO x) signals "crisp eye on a featureless head", where the
# wide window under-reads focus. Calibrated: true out-of-focus eyes stay below
# TIGHT_MIN_HF even in the tight window, so this never rescues a genuinely soft eye.
TIGHT_HALF = 0.3
TIGHT_MIN_HF = 0.20
TIGHT_RATIO = 1.8
# Second-pass (head-zoom) eye-box confidence bar.
ZOOM_EYE_CONF_MIN = 0.35

RAW_EXT = {
    ".cr3", ".cr2", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".raf",
    ".dng", ".orf", ".rw2", ".rwl", ".pef", ".x3f", ".3fr", ".erf", ".mrw",
    ".kdc", ".dcr", ".mos", ".iiq", ".pfx", ".mef", ".cap", ".ipt",
}
JPG_EXT = {".jpg", ".jpeg", ".jp2", ".png", ".tif", ".tiff", ".heic", ".heif", ".webp"}
SUPPORTED = RAW_EXT | JPG_EXT


@dataclass
class Result:
    path: str
    name: str
    grade: str = "No bird"
    score: float = 0.0
    peak_hf: float = 0.0
    ratio_body: float = 0.0
    global_ratio: float = 1.0
    peak_x: float = 0.0
    peak_y: float = 0.0
    bird_x: float = 0.0
    bird_y: float = 0.0
    bird_w: float = 0.0
    bird_h: float = 0.0
    eye_located: bool = False
    eye_source: str = ""          # model = accepted eye box from the detector, empty = not located
    eye_conf: float = 0.0         # detector confidence of the accepted eye box
    eye_px: float = 0.0           # eye-box side in proxy pixels (measurement input size)
    bird_conf: float = 0.0
    note: str = ""
    elapsed: float = 0.0
    error: str = ""
    crop: str = ""
    thumb: str = ""

    def to_row(self) -> dict:
        d = asdict(self)
        d.pop("crop", None)
        d.pop("thumb", None)
        return d


def _label_components(mask: np.ndarray):
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    comps = []
    cur = 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and labels[y, x] == 0:
                cur += 1
                q = deque([(y, x)])
                labels[y, x] = cur
                n = 0
                while q:
                    cy, cx = q.popleft()
                    n += 1
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = cur
                            q.append((ny, nx))
                comps.append((cur, n))
    return labels, comps


def _select_bird(mask512: np.ndarray, saliency: list[dict]):
    """Pick the "bird" connected component from the foreground mask (the saliency box usually lands on the bird's head/body)."""
    h, w = mask512.shape
    small = np.array(
        Image.fromarray(mask512.astype(np.uint8) * 255).resize((96, 96), Image.BOX)
    ) > 96
    labels, comps = _label_components(small)
    if not comps:
        return mask512, (0.0, 0.0, 1.0, 1.0)

    sal_box = None
    if saliency:
        s = max(saliency, key=lambda d: d.get("conf", 0))
        sal_box = (s["x"], s["y"], s["x"] + s["w"], s["y"] + s["h"])

    def overlap(lab: int) -> float:
        if not sal_box:
            return 0.0
        ys, xs = np.nonzero(labels == lab)
        x0, x1 = xs.min() / 96, (xs.max() + 1) / 96
        y0, y1 = ys.min() / 96, (ys.max() + 1) / 96
        ix = max(0.0, min(x1, sal_box[2]) - max(x0, sal_box[0]))
        iy = max(0.0, min(y1, sal_box[3]) - max(y0, sal_box[1]))
        area = (x1 - x0) * (y1 - y0)
        return (ix * iy) / area if area > 0 else 0.0

    best, best_score = None, -1.0
    for lab, size in comps:
        sc = 0.75 * overlap(lab) + 0.25 * min(1.0, size / (96 * 96) * 4)
        if sc > best_score:
            best, best_score = lab, sc

    chosen = labels == best
    up = np.array(
        Image.fromarray(chosen.astype(np.uint8) * 255).resize((w, h), Image.BILINEAR)
    )
    chosen = up > 64
    ys, xs = np.nonzero(chosen)
    if len(ys) == 0:
        return mask512, (0.0, 0.0, 1.0, 1.0)
    box = (float(xs.min() / w), float(ys.min() / h),
           float((xs.max() + 1 - xs.min()) / w), float((ys.max() + 1 - ys.min()) / h))
    return chosen, box


# Acceptance gate for detector eye boxes. A box below these bars (or outside the
# "bird head" box) is typically a wing patch, a back feather or a twig rather
# than an eye -- in that case we report "eye not located" and draw no marker.
EYE_CONF_MIN = 0.30          # minimum eye-box confidence when a head box exists
EYE_CONF_MIN_NO_HEAD = 0.40  # stricter bar when the detector found no head box
HEAD_PAD = 0.03              # tolerance around the head box (normalised)
BIRD_CONF_MIN = 0.10         # classifier must have some confidence there is a bird


def _reliable_eye(det: dict, bird_conf: float):
    """Pick the first detector eye box that passes the reliability gate, or None."""
    if bird_conf < BIRD_CONF_MIN:
        return None
    head = det["heads"][0] if det["heads"] else None
    for e in det["eyes"]:
        conf = float(e["conf"])
        if head is not None:
            if conf < EYE_CONF_MIN:
                continue
            cx, cy = (e["x0"] + e["x1"]) / 2, (e["y0"] + e["y1"]) / 2
            if not (head["x0"] - HEAD_PAD <= cx <= head["x1"] + HEAD_PAD
                    and head["y0"] - HEAD_PAD <= cy <= head["y1"] + HEAD_PAD):
                continue
        elif conf < EYE_CONF_MIN_NO_HEAD:
            continue
        return e
    return None


def _eye_to_proxy(eye: dict, Lr: float, sx: float, sy: float, x0: int, y0: int):
    """Map an eye box (normalised to the working-crop long side) to proxy pixels."""
    cx = ((eye["x0"] + eye["x1"]) / 2 * Lr) * sx + x0
    cy = ((eye["y0"] + eye["y1"]) / 2 * Lr) * sy + y0
    side = max(eye["x1"] - eye["x0"], eye["y1"] - eye["y0"]) * Lr * (sx + sy) / 2
    return cx, cy, side


def _head_zoom_eye(proxy: np.ndarray, head: dict, Lr: float, sx: float, sy: float,
                   x0: int, y0: int, W: int, H: int):
    """Second detection pass on an enlarged head crop.

    When the first pass finds no reliable eye (or only a tiny one), the head box
    is cut from the full-resolution proxy, padded and enlarged to 640 px, and the
    detector is run again -- small / distant eyes become large enough to box.
    Returns (eye box in working-crop normalised coords, conf, (cx, cy, side) in
    proxy px) or None.
    """
    hx0 = head["x0"] * Lr * sx + x0
    hy0 = head["y0"] * Lr * sy + y0
    hx1 = head["x1"] * Lr * sx + x0
    hy1 = head["y1"] * Lr * sy + y0
    hw, hh = hx1 - hx0, hy1 - hy0
    if hw < 8 or hh < 8:
        return None
    zx0 = max(0, int(hx0 - 0.30 * hw))
    zy0 = max(0, int(hy0 - 0.30 * hh))
    zx1 = min(W, int(hx1 + 0.30 * hw) + 1)
    zy1 = min(H, int(hy1 + 0.30 * hh) + 1)
    zcrop = proxy[zy0:zy1, zx0:zx1]
    if zcrop.shape[0] < 12 or zcrop.shape[1] < 12:
        return None
    zr = _resize_long_side(zcrop, CANONICAL_LONG_SIDE, max_upscale=4.0)
    det2 = detector.detect(Image.fromarray(zr))
    Lz = float(max(zr.shape[:2]))
    zsx = zcrop.shape[1] / zr.shape[1]
    zsy = zcrop.shape[0] / zr.shape[0]
    head2 = det2["heads"][0] if det2["heads"] else None
    for e in det2["eyes"]:
        conf = float(e["conf"])
        if conf < ZOOM_EYE_CONF_MIN:
            continue
        cxz = (e["x0"] + e["x1"]) / 2
        cyz = (e["y0"] + e["y1"]) / 2
        if head2 is not None and not (
            head2["x0"] - HEAD_PAD <= cxz <= head2["x1"] + HEAD_PAD
            and head2["y0"] - HEAD_PAD <= cyz <= head2["y1"] + HEAD_PAD
        ):
            continue
        ecx = cxz * Lz * zsx + zx0
        ecy = cyz * Lz * zsy + zy0
        eside = max(e["x1"] - e["x0"], e["y1"] - e["y0"]) * Lz * (zsx + zsy) / 2
        box = {
            "x0": ((ecx - eside / 2) - x0) / sx / Lr,
            "y0": ((ecy - eside / 2) - y0) / sy / Lr,
            "x1": ((ecx + eside / 2) - x0) / sx / Lr,
            "y1": ((ecy + eside / 2) - y0) / sy / Lr,
            "conf": conf,
        }
        return box, conf, (ecx, ecy, eside)
    return None


def analyze_image(path: Path, workdir: Path, make_visuals: bool = True,
                  full_res: bool = False) -> Result:
    t0 = time.time()
    res = Result(path=str(path), name=path.name)
    try:
        info = bridge.analyze(path, workdir)
        mask_file = Path(info["_mask_path"])
        if not mask_file.exists():          # Vision found no foreground at all
            res.note = "No bird detected"
            res.elapsed = round(time.time() - t0, 3)
            return res
        proxy_file = Path(info["_proxy_path"])
        mask512 = np.fromfile(mask_file, dtype=np.uint8).reshape(
            int(info.get("mask_h", 512)), int(info.get("mask_w", 512))
        ).astype(bool)

        bird_mask, box = _select_bird(mask512, info.get("saliency", []))
        if not bird_mask.any():
            res.note = "No bird detected"
            res.elapsed = round(time.time() - t0, 3)
            return res

        res.bird_x, res.bird_y, res.bird_w, res.bird_h = [round(v, 5) for v in box]
        proxy = Image.open(proxy_file).convert("RGB")
        W, H = proxy.size

        # If Vision's own bird classifier is weak, ask CLIP whether there is a
        # bird at all. People, the moon, landscapes, leaves and branches are
        # skipped outright instead of being scored as blurry birds.
        res.bird_conf = round(float(info.get("bird_conf", 0.0)), 3)
        if res.bird_conf < 0.03:
            p_bird = birdcheck.probability(proxy)
            if p_bird is not None and p_bird < birdcheck.BIRD_MIN:
                res.grade = "No bird"
                res.note = "No bird detected (skipped: not a bird photo)"
                res.elapsed = round(time.time() - t0, 3)
                return res

        cov_full = np.array(
            Image.fromarray(bird_mask.astype(np.uint8) * 255).resize((W, H), Image.BILINEAR)
        ) > 64

        pad = 0.04
        x0 = max(0, int((box[0] - pad) * W)); x1 = min(W, int((box[0] + box[2] + pad) * W) + 1)
        y0 = max(0, int((box[1] - pad) * H)); y1 = min(H, int((box[1] + box[3] + pad) * H) + 1)
        crop = np.asarray(proxy)[y0:y1, x0:x1]
        cov = cov_full[y0:y1, x0:x1]
        if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
            res.note = "Bird region too small"
            res.elapsed = round(time.time() - t0, 3)
            return res

        crop_r = _resize_long_side(crop, CANONICAL_LONG_SIDE)
        if crop_r.shape[:2] != cov.shape:
            cov = np.array(
                Image.fromarray(cov.astype(np.uint8) * 255).resize(
                    (crop_r.shape[1], crop_r.shape[0]), Image.BILINEAR
                )
            ) > 64

        gray = crop_r.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)

        # Locate the bird eye with the detector, then only accept it when the box
        # is trustworthy: confident enough, consistent with the "bird head" box
        # (when the detector provides one), and the frame actually looks like a
        # bird. Otherwise we do not pretend to know where the eye is.
        det = detector.detect(Image.fromarray(crop_r))
        res.bird_conf = round(float(info.get("bird_conf", 0.0)), 3)
        chosen = _reliable_eye(det, res.bird_conf)
        Lr = float(max(crop_r.shape[:2]))
        sx = crop.shape[1] / crop_r.shape[1]
        sy = crop.shape[0] / crop_r.shape[0]
        eye_proxy = _eye_to_proxy(chosen, Lr, sx, sy, x0, y0) if chosen is not None else None
        if chosen is not None:
            res.eye_source = "model"
            res.eye_conf = round(float(chosen["conf"]), 3)
        # Second pass: the first pass found no reliable eye -> re-detect on an
        # enlarged head crop taken from the full-res proxy. (A reliable but small
        # first-pass eye is kept: canonical-scale measurement already handles it.)
        if chosen is None and det["heads"]:
            zoom = _head_zoom_eye(np.asarray(proxy), det["heads"][0], Lr, sx, sy, x0, y0, W, H)
            if zoom is not None:
                chosen, zconf, eye_proxy = zoom
                res.eye_source = "head-zoom"
                res.eye_conf = round(zconf, 3)
        cands = candidates_from_boxes([chosen], gray.shape) if chosen is not None else []
        sc = score_region(crop_r, cov, cands)
        if not sc.get("ok"):
            res.note = sc.get("reason", "scoring failed")
            res.elapsed = round(time.time() - t0, 3)
            return res

        peak = sc["peak"]
        res.eye_located = bool(sc["eye_located"])
        if res.bird_conf < 0.03:
            res.note = "Possible no bird in frame (please verify)"
        res.ratio_body = round(sc["ratio_body"], 3)
        res.peak_x = round((x0 + peak["x"] * (x1 - x0)) / W, 5)
        res.peak_y = round((y0 + peak["y"] * (y1 - y0)) / H, 5)

        # Working-scale score (the proven v6 behaviour) is the baseline.
        res.peak_hf = round(sc["peak_hf"], 5)
        working_side = (cands[0]["r"] / 0.55 * max(gray.shape[:2])) if cands else 0.0

        # Global comparison: sharpest spot on the bird vs. sharpest spot in the whole frame
        gray_all = np.asarray(proxy.convert("L"), dtype=np.float32)
        step = 48
        gmax = 0.0
        for yy in range(0, gray_all.shape[0] - step, step):
            for xx in range(0, gray_all.shape[1] - step, step):
                tt = gray_all[yy : yy + step, xx : xx + step]
                if tt.std() < 3:
                    continue
                gmax = max(gmax, tile_metrics(tt)["hf"])
        res.global_ratio = round(min(1.0, sc["peak_hf"] / gmax), 3) if gmax > 0 else 1.0

        w_score = combine(sc["peak_hf"], sc["ratio_body"], res.global_ratio, sc["eye_located"])
        w_grade = grade(w_score)
        if not res.eye_located and w_grade == "Sharp":
            w_grade = "Check"
        if cands and working_side < 20 and w_grade == "Sharp":
            w_grade = "Check"
        # A confirmed but tiny eye (< 20px at working scale) cannot be measured
        # reliably in either direction: cap at Check and also floor at Check so a
        # soft-looking tiny window never false-grades a keepable bird as Blurry.
        if cands and working_side < 20 and w_grade == "Blurry":
            w_grade = "Check"
            w_score = max(w_score, 32.0)
        if res.bird_conf < 0.15 and w_grade == "Sharp":
            w_grade = "Check"

        # Canonical eye-scale measurement (eye box rescaled to 36 px) is only
        # trusted when the eye is big enough in the full-res proxy that we are
        # downscaling / mildly upscaling, not inventing pixels. It is used to
        # PROMOTE a conservative working-scale verdict when it confirms a sharp
        # eye (small / distant birds the working window could not judge); it never
        # demotes a verdict, so proven results cannot regress.
        rank = {"Blurry": 0, "Check": 1, "Sharp": 2}
        canon = None
        if res.eye_located and eye_proxy is not None and eye_proxy[2] >= CANON_MIN_PROXY_SIDE:
            canon = eye_hf_canonical(np.asarray(proxy), *eye_proxy)
            if not canon.get("ok"):
                canon = None
            # Smooth-plumage rescue: a crisp eye on a featureless head is diluted
            # by the wide (0.6) window. A tight (0.3) window that is both strong
            # in absolute terms and much stronger than the wide window is the
            # signature of "sharp eye, smooth surround" -> trust the tight one.
            if canon is not None:
                tight = eye_hf_canonical(np.asarray(proxy), *eye_proxy, half_factor=TIGHT_HALF)
                if (tight.get("ok") and tight["hf"] >= TIGHT_MIN_HF
                        and tight["hf"] >= TIGHT_RATIO * canon["hf"]):
                    canon = tight
        promoted = False
        if canon is not None:
            c_score = combine(canon["hf"], sc["ratio_body"], res.global_ratio, True, k=K_CANON)
            c_grade = grade(c_score)
            if res.bird_conf < 0.15 and c_grade == "Sharp":
                c_grade = "Check"
            if rank[c_grade] > rank[w_grade]:
                w_score, w_grade = c_score, c_grade
                res.peak_hf = round(canon["hf"], 5)
                res.eye_px = round(canon["eye_px"], 1)
                promoted = True
        res.score = round(w_score, 1)
        res.grade = w_grade

        # Notes reflect the final verdict.
        if not res.eye_located:
            if res.bird_conf < 0.03:
                res.note = ("Possible no bird in frame (please verify); eye not reliably located, "
                            "scored at the sharpest spot on the body")
            else:
                res.note = "Eye not reliably located; scored at the sharpest spot on the body"
        elif res.grade == "Check" and cands and working_side < 20 and not promoted:
            res.note = (res.note + "; " if res.note else "") + "Eye is small in frame; sharpness estimate is for reference only"
        if res.bird_conf < 0.15 and res.grade == "Check":
            res.note = (res.note + "; " if res.note else "") + "Low bird-detection confidence; eye position needs manual check"
        # Keep score and verdict consistent: when the verdict was capped at
        # "Check" (eye unconfirmed / too small / low bird confidence), the
        # displayed score must stay below the "Sharp" boundary instead of
        # showing e.g. "Check 100". The raw measurements remain in the CSV
        # (peak_hf, ratio_body, global_ratio).
        if res.grade == "Check" and res.score >= 60:
            res.score = 59.9
        elif res.grade == "Blurry" and res.score >= 32:
            res.score = 31.9

        if make_visuals:
            # Display centre: prefer the top eye candidate so the marker does not fly to a corner on blurry shots
            vis = dict(peak)
            if cands:
                top = cands[0]
                rpx = max(6.0, top["r"] * max(crop_r.shape[:2]) * 1.8)
                dx = (peak["x"] - top["x"]) * crop_r.shape[1]
                dy = (peak["y"] - top["y"]) * crop_r.shape[0]
                if (dx * dx + dy * dy) ** 0.5 > rpx:
                    vis = {"x": top["x"], "y": top["y"]}
            res.crop = _save_crop(proxy_file, vis, (x0, y0, x1, y1), W, H, workdir, path.stem)
            res.thumb = _save_thumb(proxy_file, workdir, path.stem, vis, (x0, y0, x1, y1), W, H,
                                    draw_circle=res.eye_located)

    except Exception as exc:
        res.error = f"{type(exc).__name__}: {exc}"
    res.elapsed = round(time.time() - t0, 3)
    return res


def _save_crop(proxy_file: Path, peak: dict, box, W, H, workdir: Path, stem: str) -> str:
    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    size = max(cw, ch) * 0.42
    cx = x0 + peak["x"] * cw
    cy = y0 + peak["y"] * ch
    img = Image.open(proxy_file)
    rect = (max(0, int(cx - size / 2)), max(0, int(cy - size / 2)),
            min(W, int(cx + size / 2)), min(H, int(cy + size / 2)))
    out = workdir / f"crop_{stem[:32]}.jpg"
    img.crop(rect).resize((320, 320), Image.LANCZOS).save(out, quality=92)
    return str(out)


def _save_thumb(proxy_file: Path, workdir: Path, stem: str, peak: dict, box, W, H,
                draw_circle: bool = True) -> str:
    from PIL import ImageDraw

    x0, y0, x1, y1 = box
    img = Image.open(proxy_file).convert("RGB")
    d = ImageDraw.Draw(img)
    cx = x0 + peak["x"] * (x1 - x0)
    cy = y0 + peak["y"] * (y1 - y0)
    # Draw the marker only when the eye position is reliable and inside the bird;
    # otherwise the thumbnail stays clean so we never point at a wing or a back.
    if not draw_circle or not (x0 <= cx <= x1 and y0 <= cy <= y1):
        out = workdir / f"thumb_{stem[:32]}.jpg"
        img.thumbnail((520, 520), Image.LANCZOS)
        img.save(out, quality=88)
        return str(out)
    r = max(14, int(0.045 * max(img.size)))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 40, 40), width=max(3, r // 5))
    out = workdir / f"thumb_{stem[:32]}.jpg"
    img.thumbnail((520, 520), Image.LANCZOS)
    img.save(out, quality=88)
    return str(out)
