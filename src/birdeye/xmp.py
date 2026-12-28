"""Write XMP sidecars (the original image is never modified).

Lightroom / Capture One / Finder can read these fields:
  xmp:Rating  star rating (5 / 3 / 1)
  xmp:Label   colour label (Green / Yellow / Red)
  dc:subject  keywords
"""

from __future__ import annotations

from pathlib import Path

LABEL = {"Sharp": "Green", "Check": "Yellow", "Blurry": "Red"}
RATING = {"Sharp": 5, "Check": 3, "Blurry": 1}
KEYWORD = {"Sharp": "bird eye in focus", "Check": "bird eye check", "Blurry": "bird eye out of focus"}


def build_xmp(grade: str, score: float) -> str:
    rating = RATING.get(grade, 0)
    label = LABEL.get(grade)
    kw = KEYWORD.get(grade)
    subjects = "".join(
        f"<rdf:li>{k}</rdf:li>" for k in ([kw, "birdeye auto"] if kw else ["birdeye auto"])
    )
    label_attr = f'\n   xmp:Label="{label}"' if label else ""
    return f"""<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="birdeye 1.0">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:birdeye="https://birdeye.local/ns/1.0/"
    xmp:Rating="{rating}"{label_attr}
    birdeye:Score="{score:.1f}">
   <dc:subject>
    <rdf:Bag>{subjects}</rdf:Bag>
   </dc:subject>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


def sidecar_path(image: Path) -> Path:
    """RAW uses a same-name .xmp; JPG XMP could be embedded, but we write a sidecar to keep the original untouched."""
    return image.with_suffix(image.suffix + ".xmp")


def write_sidecar(image: Path, grade: str, score: float, force: bool = False) -> Path | None:
    if grade not in RATING:
        return None
    out = sidecar_path(image)
    if out.exists() and not force:
        return out
    out.write_text(build_xmp(grade, score), encoding="utf-8")
    return out
