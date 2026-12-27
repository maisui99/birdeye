"""眼部定位 + 锐度评分。

定位思路（纯本地、无模型下载）：

鸟的眼睛在照片里有三个几乎恒定的特征——
  1. 它是鸟身上最暗的小块（瞳孔近乎纯黑）；
  2. 它是个近似圆形的紧凑暗斑，而喙、翅羽阴影是细长或大面积的；
  3. 它外面套着一圈更亮的组织（眼圈、眼睑、头部羽毛），瞳孔里还有一枚高光点。
所以用「暗核连通域 + 面积/圆度筛选 + 亮环 + 高光」把候选限制在头部，
再在这些候选周围的小范围里比较锐度：眼睛是头部细节最丰富的地方，
合焦时它的像素级高频能量明显高于周围；跑焦时整个头部一起变软。

如果找不到合格候选（例如逆光剪影、鸟太小），退化为「鸟身最锐块」，
并在报告里标注，交由人工复核。
"""

from __future__ import annotations

import numpy as np

# 评分用的工作尺度：把鸟的包围盒缩放到这个长边，让不同焦距/画幅可比
CANONICAL_LONG_SIDE = 640
MAX_UPSCALE = 1.25
BLUR_RADIUS = 2
MIN_TILE_STD = 0.012

# 眼部候选的尺寸范围（相对鸟身面积）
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
    """高频能量：像素级梯度能量减去模糊后的梯度能量，按亮度归一。"""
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


# ---------------------------------------------------------------- 眼部候选

def locate_eye_candidates(gray: np.ndarray, coverage: np.ndarray, top_k: int = 4,
                          roi: tuple[int, int, int, int] | None = None) -> list[dict]:
    """在鸟身上找「暗、圆、外面更亮」的小块，返回归一化坐标候选。

    roi=(x0,y0,x1,y1) 像素框：只在框内找（例如检测模型给出的鸟头框），
    避免把翅膀、树枝上的暗斑当成眼睛。
    """
    from scipy import ndimage as ndi

    if gray.max() > 1.5:          # 统一到 0~1，阈值才有意义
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
    # 眼睛一定被头部羽毛包住，离鸟的轮廓边缘有距离；
    # 爪子、喙尖、翅尖这些暗块则贴在轮廓上 —— 用距离变换把它们压下去。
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
            continue                      # 细长（喙、翅羽边缘）或稀疏 → 不是眼睛
        frac = area / bird_area
        if frac > EYE_AREA_MAX:
            continue                      # 太大（整片阴影）→ 不是眼睛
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
            continue                      # 没有亮环 → 多半是普通阴影

        # 眼睛的标志性特征：瞳孔内部有一枚高光点（比瞳孔亮得多）。
        # 喙、翅羽阴影是均匀的暗块，内部不会有这种亮点。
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
            score *= 0.35                  # 过大的暗块（喙、大片阴影）降权

        # 距轮廓太近的暗块（爪、喙尖、翅尖）不可能是眼睛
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
    """把检测模型给出的鸟眼框转成候选（与 locate_eye_candidates 同一格式）。

    eye_boxes 里的坐标是相对裁剪图长边的 0~1 值。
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
    """把每个候选周围的一小圈并成「眼部搜索区」（半径按候选自身大小定）。"""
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
    """由眼部候选算打分小窗口 (x0,y0,x1,y1)，像素坐标。

    约定 cand["r"] = 0.55 * 眼框边长 / 长边，反推边长后取 0.6*边长 为半窗
    （窗口略大于眼框本身，又不会被周围羽毛主导）。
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


# ---------------------------------------------------------------- 评分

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
        return {"ok": False, "reason": "区域太小"}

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
        return {"ok": False, "reason": "鸟身区域无有效纹理"}

    hf = np.array([t["hf"] for t in tiles])
    in_eye = np.array([t["in_eye"] for t in tiles])

    # 有眼部候选时：直接测「候选中心」的小窗口（窗口边长按眼框大小定）。
    # 不在半径内挑最锐的块——那会被旁边更锐的羽毛、噪点抢走，测到的就不是眼睛。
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
        # 没有可用候选：退化到全鸟最锐块，并在报告里标注「未定位到眼部」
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
        return "确定"
    if score >= 32:
        return "疑似"
    return "跑焦"


def combine(peak_hf: float, ratio_body: float, global_ratio: float,
            eye_located: bool = True) -> float:
    """合成 0-100 分（口径：眼框中心小窗的 hf）。

    在工作尺度（鸟身长边 640）下，眼框中心窗口的 hf：
      清晰的眼睛约 0.18~0.66，稍软 0.13~0.18，明显跑焦 <0.13。
    所以：
      s_abs = (peak_hf / 0.33) ** 0.85   → 0.18 约 60 分，0.33 及以上约 100 分
      眼睛比鸟身明显虚（ratio_body < 1，焦在别处）时打折；
      全图还有明显更锐的地方（global_ratio < 1）时轻微打折。
    """
    s_abs = min(1.0, max(0.0, peak_hf / 0.33))
    s = 100.0 * (s_abs ** 0.85)
    if ratio_body < 1.0:
        s *= max(0.55, 0.6 + 0.4 * ratio_body)
    s *= 0.88 + 0.12 * min(1.0, max(0.0, global_ratio))
    if not eye_located:
        s *= 0.9
    return float(min(100.0, max(0.0, s)))
