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

def locate_eye_candidates(gray: np.ndarray, coverage: np.ndarray, top_k: int = 4) -> list[dict]:
    """在鸟身上找「暗、圆、外面更亮」的小块，返回归一化坐标候选。"""
    from scipy import ndimage as ndi

    if gray.max() > 1.5:          # 统一到 0~1，阈值才有意义
        gray = gray / 255.0

    h, w = gray.shape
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

    # 在每个候选自己的小圈里取最锐块，再按「候选像不像眼睛」加权，
    # 避免被圈里恰好更锐的喙缘、羽毛抢走。
    best, best_val = None, -1.0
    if eye_cands:
        smax = max(c["score"] for c in eye_cands) or 1.0
        for c in eye_cands:
            cx, cy = c["x"] * w, c["y"] * h
            rad = max(8.0, c["r"] * max(h, w) * 1.6)
            for t in tiles:
                tx, ty = t["x"] * w, t["y"] * h
                if (tx - cx) ** 2 + (ty - cy) ** 2 <= rad * rad:
                    val = t["hf"] * (0.55 + 0.45 * c["score"] / smax)
                    if val > best_val:
                        best, best_val = t, val

    if best is None:
        if zone is not None and in_eye.any():
            idx = in_eye.nonzero()[0]
            best = tiles[int(idx[np.argmax(hf[idx])])]
        else:
            best = tiles[int(np.argmax(hf))]

    peak = best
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
        "eye_located": bool(zone is not None and in_eye.any()),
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
    """合成 0-100 分。

    绝对锐度是主项（乘性），另外两项只做修正：
      s_abs  眼部高频能量 / 0.45（0.45 是清晰眼睛在工作尺度下的典型值）
      s_rel  眼睛比鸟身锐多少（浅景深时明显，全画面一起虚化时接近 1）
      s_glo  鸟是否落在整个画面的对焦平面上
    """
    s_abs = min(1.0, max(0.0, peak_hf / 0.45))
    s_rel = min(1.0, max(0.0, (ratio_body - 1.0) / 6.0))
    s_glo = min(1.0, max(0.0, global_ratio))
    s = 100 * (s_abs ** 0.9) * (0.65 + 0.35 * s_rel) * (0.75 + 0.25 * s_glo)
    if not eye_located:
        s *= 0.9
    return float(min(100.0, max(0.0, s)))
