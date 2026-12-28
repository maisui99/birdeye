"""HTML / CSV report."""

from __future__ import annotations

import csv
import html
from pathlib import Path

GRADE_ORDER = {"Sharp": 0, "Check": 1, "Blurry": 2, "No bird": 3}


def _asset(path: str, assets: Path, prefix: str) -> str:
    """Copy a thumbnail into the report folder and return a relative path (avoids a multi-MB base64 report)."""
    if not path:
        return ""
    src = Path(path)
    if not src.is_file():
        return ""
    assets.mkdir(parents=True, exist_ok=True)
    dst = assets / f"{prefix}{src.name}"
    data = src.read_bytes()
    # Overwrite even if a file with the same name exists: on rescans old crops would not match new scores
    if not dst.exists() or dst.read_bytes() != data:
        dst.write_bytes(data)
    return f"assets/{dst.name}"


def write_csv(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out.write_text("")
        return
    fields = list(rows[0].keys())
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_html(results, out: Path, title: str = "Bird-eye focus report") -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list] = {}
    for r in results:
        groups.setdefault(r.grade, []).append(r)

    counts = {g: len(v) for g, v in groups.items()}
    total = len(results)
    assets = out.parent / "assets"
    cards = []
    for g in ["Sharp", "Check", "Blurry", "No bird"]:
        items = sorted(groups.get(g, []), key=lambda r: (-r.score, -r.peak_hf))
        if not items:
            continue
        if g == "No bird":
            # Not a bird (or no bird found): list the skipped files instead of
            # showing empty cards.
            names = ", ".join(html.escape(r.name) for r in items)
            cards.append(f'<h2>No bird <span class="cnt">{len(items)} photos skipped</span></h2>')
            cards.append(f'<div class="skipped">{names}</div>')
            continue
        cards.append(f'<h2>{g} <span class="cnt">{len(items)} photos</span></h2>')
        cards.append('<div class="grid">')
        for r in items:
            note = f'<div class="note">{html.escape(r.note or r.error)}</div>' if (r.note or r.error) else ""
            cards.append(
                f"""<div class="card g{GRADE_ORDER.get(g, 3)}">
  <div class="imgs">
    <img class="thumb" src="{_asset(r.thumb, assets, 't_')}" loading="lazy">
    <img class="crop" src="{_asset(r.crop, assets, 'c_')}" loading="lazy">
  </div>
  <div class="meta">
    <div class="name" title="{html.escape(r.path)}">{html.escape(r.name)}</div>
    <div class="row"><span class="score">{r.score:.1f}</span><span class="bar"><i style="width:{r.score:.1f}%"></i></span></div>
    <div class="kv">Eye sharpness {r.peak_hf:.4f} · Eye/body {r.ratio_body:.2f}× · Frame {r.global_ratio:.2f} · Source {html.escape(r.eye_source or "none")}</div>
    {note}
  </div>
</div>"""
            )
        cards.append("</div>")

    summary = " · ".join(f"{g} {counts.get(g, 0)}" for g in ["Sharp", "Check", "Blurry"] if counts.get(g))
    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 28px 32px 60px; background: #0f1115; color: #e6e8ee;
       font: 14px/1.55 -apple-system, "PingFang SC", "Helvetica Neue", sans-serif; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }}
.sub {{ color: #8b93a7; margin-bottom: 26px; }}
h2 {{ font-size: 16px; margin: 34px 0 12px; padding-bottom: 8px; border-bottom: 1px solid #232833; }}
.cnt {{ color: #8b93a7; font-weight: 400; font-size: 13px; margin-left: 6px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 14px; }}
.card {{ background: #161a21; border: 1px solid #232833; border-radius: 12px; overflow: hidden; }}
.card.g0 {{ border-color: #2f6b45; }}
.card.g1 {{ border-color: #6b5b2f; }}
.card.g2 {{ border-color: #5d2f2f; }}
.imgs {{ display: flex; gap: 2px; background: #0b0d11; }}
.thumb, .crop {{ width: 50%; aspect-ratio: 1/1; object-fit: cover; display: block; }}
.meta {{ padding: 10px 12px 12px; }}
.name {{ font-size: 12px; color: #aab2c4; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.row {{ display: flex; align-items: center; gap: 8px; margin-top: 6px; }}
.score {{ font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; }}
.bar {{ flex: 1; height: 5px; background: #232833; border-radius: 3px; overflow: hidden; }}
.bar i {{ display: block; height: 100%; background: linear-gradient(90deg,#d97706,#22c55e); }}
.kv {{ font-size: 11.5px; color: #8b93a7; margin-top: 6px; }}
.note {{ font-size: 11.5px; color: #d9a441; margin-top: 4px; }}
.skipped {{ color: #8b93a7; font-size: 12px; line-height: 1.9; word-break: break-all; }}
</style></head>
<body>
<h1>{html.escape(title)}</h1>
<div class="sub">{total} photos · {summary} · Left: whole frame (red circle = confirmed eye position; none when not reliably located); right: zoomed crop</div>
{''.join(cards)}
</body></html>"""
    out.write_text(doc, encoding="utf-8")
