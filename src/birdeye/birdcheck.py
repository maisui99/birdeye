"""Zero-shot "is there a bird" check with CLIP, used to skip non-bird frames.

Only consulted when Vision's own bird classification is weak (< 0.03): there the
whole-image classifier cannot tell tiny real birds from people, the moon,
landscapes, leaves or branches. CLIP separates those reliably.

Model weights (~340MB) are fetched on first use into ~/.cache/clip. If CLIP is
not installed or cannot be loaded, probability() returns None and the caller
keeps its previous behaviour.
"""

from __future__ import annotations

from functools import lru_cache

# Below this bird probability (with weak Vision bird confidence) the photo is
# treated as "not a bird" and skipped entirely.
BIRD_MIN = 0.40

_PROMPT_SETS = {
    "bird": [
        "a photo of a bird",
        "a photo of a wild bird",
        "a close-up photo of a bird",
        "a photo of a bird in nature",
        "a photo of a bird in flight",
    ],
    "person": ["a photo of a person", "a photo of people"],
    "moon": ["a photo of the moon", "a photo of the night sky with the moon"],
    "plant": [
        "a photo of leaves and branches",
        "a photo of a tree",
        "a photo of flowers",
        "a photo of plants, no bird",
    ],
    "landscape": [
        "a photo of a landscape",
        "a photo of a field or grass",
        "a photo of water scenery",
        "a photo of a building",
    ],
}


def available() -> bool:
    try:
        import clip  # noqa: F401
        import torch  # noqa: F401
    except Exception:
        return False
    return True


@lru_cache(maxsize=1)
def _load():
    import clip
    import torch

    model, preprocess = clip.load("ViT-B/32", device="cpu", jit=False)
    public = list(_PROMPT_SETS)
    counts = [len(_PROMPT_SETS[k]) for k in public]
    texts = [t for k in public for t in _PROMPT_SETS[k]]
    with torch.no_grad():
        tf = model.encode_text(clip.tokenize(texts))
        tf = tf / tf.norm(dim=-1, keepdim=True)
    return model, preprocess, counts, tf


def probability(pil_image) -> float | None:
    """Return P(bird) in 0..1 for the whole frame, or None if CLIP is unavailable."""
    try:
        import torch
        model, preprocess, counts, tf = _load()
        x = preprocess(pil_image.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            f = model.encode_image(x)
            f = f / f.norm(dim=-1, keepdim=True)
            sim = (f @ tf.T)[0]
        idx = 0
        per = []
        for n in counts:
            per.append(sim[idx : idx + n].max())
            idx += n
        probs = torch.softmax(torch.stack(per) * 100, dim=0)
        return float(probs[0])
    except Exception:
        return None
