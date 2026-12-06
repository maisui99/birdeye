"""XMP sidecar 写入（不改动原图）。

Lightroom / Capture One / 访达 都能读到这些字段：
  xmp:Rating  星级（5 / 3 / 1）
  xmp:Label   颜色标签（Green / Yellow / Red）
  dc:subject  关键词
"""

from __future__ import annotations

from pathlib import Path

LABEL = {"确定": "Green", "疑似": "Yellow", "跑焦": "Red"}
RATING = {"确定": 5, "疑似": 3, "跑焦": 1}
KEYWORD = {"确定": "鸟眼合焦", "疑似": "鸟眼疑似", "跑焦": "鸟眼跑焦"}


def build_xmp(grade: str, score: float) -> str:
    rating = RATING.get(grade, 0)
    label = LABEL.get(grade)
    kw = KEYWORD.get(grade)
    subjects = "".join(
        f"<rdf:li>{k}</rdf:li>" for k in ([kw, "birdeye 自动判定"] if kw else ["birdeye 自动判定"])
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
    """RAW 用同名 .xmp；JPG 的 XMP 可直接内嵌，但为了不改动原图同样写 sidecar。"""
    return image.with_suffix(image.suffix + ".xmp")


def write_sidecar(image: Path, grade: str, score: float, force: bool = False) -> Path | None:
    if grade not in RATING:
        return None
    out = sidecar_path(image)
    if out.exists() and not force:
        return out
    out.write_text(build_xmp(grade, score), encoding="utf-8")
    return out
