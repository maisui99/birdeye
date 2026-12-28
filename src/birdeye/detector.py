"""Locate the bird eye / head with a local vision model (GroundingDINO, open-vocabulary detection).

The model answers one question: "where is this bird's eye?".
Input is the working bird crop (long side 640); output coordinates are normalised 0..1.
Model weights are downloaded from HuggingFace on first run (~700MB) and cached; fully offline afterwards.

If dependencies are missing or the model is unavailable, detect() returns empty
results and the caller automatically falls back to rule-based localisation.
"""

from __future__ import annotations

from functools import lru_cache

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
PROMPT = "bird eye. bird head. bird beak."
BOX_THRESHOLD = 0.12
TEXT_THRESHOLD = 0.15

# Plausible eye-box size (relative to crop long side): too small is noise, too large is the whole bird / a region
EYE_MIN = 0.008
EYE_MAX = 0.17
EYE_ASPECT_MAX = 3.0
HEAD_MAX = 0.60

_EDGE = 0.004          # boxes touching the crop border are almost always degenerate


@lru_cache(maxsize=1)
def _load():
    import os

    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    # Limit threads per process so parallel workers do not fight over cores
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
        return False               # degenerate box: whole image or stuck to an edge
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
        return False               # a whole bird boxed as a head -- ignore
    return True


def detect(pil_image) -> dict:
    """Return {"eyes": [...], "heads": [...]} sorted by confidence, coordinates 0..1 relative to the long side.

    Each item: {"x0","y0","x1","y1","conf"}.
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
            continue               # combined labels (bird eye bird head ...) mean the box covers the whole bird
        b = [float(box[0]) / L, float(box[1]) / L, float(box[2]) / L, float(box[3]) / L]
        item = {"x0": b[0], "y0": b[1], "x1": b[2], "y1": b[3], "conf": float(score)}
        if label == "bird eye" and _valid_eye(b):
            eyes.append(item)
        elif label == "bird head" and _valid_head(b):
            heads.append(item)

    eyes.sort(key=lambda d: -d["conf"])
    heads.sort(key=lambda d: -d["conf"])
    return {"eyes": eyes, "heads": heads}