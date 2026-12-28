"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import __version__
from .pipeline import SUPPORTED, Result, analyze_image
from .report import write_csv, write_html
from .xmp import write_sidecar

WORKDIR_NAME = ".birdeye-cache"


def collect(paths: list[str], recursive: bool) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        path = Path(p).expanduser()
        if path.is_file():
            out.append(path)
        elif path.is_dir():
            it = path.rglob("*") if recursive else path.glob("*")
            for f in sorted(it):
                if f.is_file() and f.suffix.lower() in SUPPORTED and not f.name.startswith("."):
                    out.append(f)
    # de-duplicate while keeping order
    seen, uniq = set(), []
    for f in out:
        key = str(f.resolve())
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return uniq


def _work(args):
    path, workdir, visuals, full_res = args
    return analyze_image(Path(path), Path(workdir), make_visuals=visuals, full_res=full_res)


def cmd_scan(ns) -> int:
    files = collect(ns.inputs, ns.recursive)
    if not files:
        print("No processable images found (supports RAW / JPG / HEIC etc.).", file=sys.stderr)
        return 1

    out_dir = Path(ns.report_dir).expanduser() if ns.report_dir else Path.cwd() / "birdeye-report"
    cache = out_dir / WORKDIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{len(files)} images to process -> {out_dir}")
    results: list[Result] = []
    t0 = time.time()

    tasks = [(str(f), str(cache), not ns.no_visuals, ns.full_res) for f in files]
    # For small batches, process startup costs more than it saves
    workers = ns.workers if ns.workers > 0 else max(1, min(4, len(files) // 16))
    if workers > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_work, t): t[0] for t in tasks}
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                _progress(i, len(files), r)
    else:
        for i, t in enumerate(tasks, 1):
            r = _work(t)
            results.append(r)
            _progress(i, len(files), r)

    results.sort(key=lambda r: (r.grade != "Sharp", r.grade != "Check", -r.score))
    rows = [r.to_row() for r in results]
    write_csv(rows, out_dir / "report.csv")
    if not ns.no_visuals:
        write_html(results, out_dir / "report.html", title=f"Bird-eye focus report · {out_dir.name}")

    if ns.write_xmp:
        n = 0
        for r in results:
            if r.grade in ("Sharp", "Check", "Blurry") and not r.error:
                if write_sidecar(Path(r.path), r.grade, r.score, force=ns.force_xmp):
                    n += 1
        print(f"Wrote {n} XMP sidecar files")

    counts: dict[str, int] = {}
    for r in results:
        counts[r.grade] = counts.get(r.grade, 0) + 1
    print(
        "\nDone: "
        + " · ".join(f"{k} {v}" for k, v in counts.items())
        + f"\nElapsed {time.time() - t0:.1f}s"
    )
    if not ns.no_visuals:
        print(f"Report: {out_dir / 'report.html'}")
    print(f"Manifest: {out_dir / 'report.csv'}")

    if ns.json:
        print(json.dumps([r.to_row() for r in results], ensure_ascii=False, indent=1))
    return 0


def _progress(i: int, total: int, r: Result) -> None:
    if r.error:
        tail = f"ERROR {r.error}"
    elif r.grade == "No bird":
        tail = "No bird"
    else:
        tail = f"{r.score:5.1f}  {r.grade}"
    print(f"[{i}/{total}] {tail:<12} {r.name}")


def cmd_info(ns) -> int:
    from . import bridge, detector

    print(f"birdeye {__version__}")
    print(f"Bridge binary: {bridge.bridge_path()}")
    print("Dependencies: macOS 14+ (Vision foreground instance mask), Python 3.9+, numpy, Pillow, scipy, torch, transformers")
    ok = "installed" if detector.available() else "missing (falling back to rule-based localisation)"
    print(f"Eye detector: {detector.MODEL_ID} · {ok}")
    print("  Downloaded from HuggingFace and cached on first run (~1.3GB); offline afterwards")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="birdeye",
        description="Detect whether the bird's eye is in focus in RAW / JPG photos; outputs scores, grades and XMP tags.",
    )
    ap.add_argument("--version", action="version", version=f"birdeye {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="scan a folder and build a report")
    s.add_argument("inputs", nargs="+", help="image files or folders")
    s.add_argument("-r", "--recursive", action="store_true", help="recurse into subfolders")
    s.add_argument("-o", "--report-dir", help="output folder for the report (default ./birdeye-report)")
    s.add_argument("-j", "--workers", type=int, default=0, help="worker processes (default: auto by image count; 1 for small batches)")
    s.add_argument("--write-xmp", action="store_true", help="write XMP rating and keywords (off by default)")
    s.add_argument("--force-xmp", action="store_true", help="overwrite existing XMP files")
    s.add_argument("--full-res", action="store_true", help="re-check the candidate region at full resolution (slower, more accurate)")
    s.add_argument("--no-visuals", action="store_true", help="skip thumbnails; CSV only")
    s.add_argument("--json", action="store_true", help="also print JSON details")
    s.set_defaults(func=cmd_scan)

    i = sub.add_parser("info", help="show environment info")
    i.set_defaults(func=cmd_info)

    ns = ap.parse_args(argv)
    return ns.func(ns)


if __name__ == "__main__":
    raise SystemExit(main())
