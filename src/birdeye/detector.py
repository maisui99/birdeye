"""用本地视觉模型定位鸟眼 / 鸟头（GroundingDINO，开放词表检测）。

模型只负责回答一个问题：「这只鸟的眼睛在哪」。
输入是已经裁到「鸟」的工作裁剪图（长边 640），输出 0~1 归一化坐标。
模型权重首次运行时从 HuggingFace 下载并缓存（约 700MB），之后完全离线可用。

如果依赖没装或模型不可用，detect() 返回空结果，调用方自动退回纯规则定位。
"""

from __future__ import annotations

from functools import lru_cache

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
PROMPT = "bird eye. bird head. bird beak."
BOX_THRESHOLD = 0.12
TEXT_THRESHOLD = 0.15

# 眼框的合理尺寸（相对裁剪图长边）：太小是噪点，太大就是整只鸟/整片区域
EYE_MIN = 0.008
EYE_MAX = 0.17
EYE_ASPECT_MAX = 3.0
HEAD_MAX = 0.60

_EDGE = 0.004          # 贴着裁剪图边缘的框基本都是退化框


@lru_cache(maxsize=1)
def _load():
    import os

    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    # 多进程并行时每个进程限一下线程数，避免互相抢核
    try:
        torch.set_num_threads(int(os.environ.get("BIRDEYE_TORCH_THREADS", "4")))
    except Exception:
        pass
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID)
    model.eval()
    return proc, model


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception:
        return False
    return True


def _valid_eye(b: list[float]) -> bool:
    x0, y0, x1, y1 = b
    if x0 <= _EDGE or y0 <= _EDGE or x1 >= 1 - _EDGE or y1 >= 1 - _EDGE:
        return False               # 退化框：整图或卡在边上
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return False
    if max(w, h) > EYE_MAX or min(w, h) < EYE_MIN:
        return False
    if max(w, h) / min(w, h) > EYE_ASPECT_MAX:
        return False
    return True


def _valid_head(b: list[float]) -> bool:
    x0, y0, x1, y1 = b
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        return False
    if max(w, h) > HEAD_MAX:
        return False               # 把整只鸟框成头，不用
    return True


def detect(pil_image) -> dict:
    """返回 {"eyes": [...], "heads": [...]}，按置信度降序，坐标为 0~1（相对长边）。

    每个元素：{"x0","y0","x1","y1","conf"}。
    """
    empty = {"eyes": [], "heads": []}
    try:
        import torch
    except Exception:
        return empty
    try:
        proc, model = _load()
    except Exception:
        return empty

    try:
        W, H = pil_image.size
        L = float(max(W, H))
        inputs = proc(images=pil_image, text=PROMPT, return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs)
        res = proc.post_process_grounded_object_detection(
            out, inputs.input_ids,
            threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
            target_sizes=[pil_image.size[::-1]],
        )[0]
    except Exception:
        return empty

    eyes, heads = [], []
    for score, box, label in zip(res["scores"], res["boxes"], res["labels"]):
        if label not in ("bird eye", "bird head"):
            continue               # 组合标签（bird eye bird head …）说明框住的是整只鸟
        b = [float(box[0]) / L, float(box[1]) / L, float(box[2]) / L, float(box[3]) / L]
        item = {"x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3], "conf": float(score)}
        if label == "bird eye" and _valid_eye(b):
            eyes.append(item)
        elif label == "bird head" and _valid_head(b):
            heads.append(item)

    eyes.sort(key=lambda d: -d["conf"])
    heads.sort(key=lambda d: -d["conf"])
    return {"eyes": eyes, "heads": heads}