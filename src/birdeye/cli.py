"""Command-line entry point.

Machine-friendly contract (for AI agents / scripts):
  * With ``--json`` (scan) or for ``one`` / ``schema`` / ``doctor`` / ``explain``,
    stdout carries ONLY JSON; human progress / logs go to stderr.
  * Stable exit codes: 0 ok, 2 partial errors, 3 all no-bird, 4 environment /
    model missing, 5 invalid input.
  * ``birdeye schema`` prints the JSON Schema of the result record so callers
    never have to guess fields.
"""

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
SCHEMA_VERSION = 1

EXIT_OK = 0
EXIT_PARTIAL = 2
EXIT_NO_BIRD = 3
EXIT_ENV = 4
EXIT_INPUT = 5


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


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


def _summary(results: list[Result], elapsed: float) -> dict:
    counts: dict[str, int] = {}
    for r in results:
        counts[r.grade] = counts.get(r.grade, 0) + 1
    return {
        "total": len(results),
        "counts": counts,
        "errors": sum(1 for r in results if r.error),
        "elapsed_s": round(elapsed, 1),
    }


def _exit_code(results: list[Result]) -> int:
    if not results:
        return EXIT_INPUT
    if any(r.error for r in results):
        return EXIT_PARTIAL
    if all(r.grade == "No bird" for r in results):
        return EXIT_NO_BIRD
    return EXIT_OK


def _filter_rows(rows: list[dict], grades: list[str] | None, limit: int | None) -> list[dict]:
    if grades:
        rows = [r for r in rows if r["grade"] in grades]
    if limit is not None and limit >= 0:
        rows = rows[:limit]
    return rows


def cmd_scan(ns) -> int:
    files = collect(ns.inputs, ns.recursive)
    if not files:
        _log("No processable images found (supports RAW / JPG / HEIC etc.).")
        return EXIT_INPUT

    out_dir = Path(ns.report_dir).expanduser() if ns.report_dir else Path.cwd() / "birdeye-report"
    cache = out_dir / WORKDIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    log = _log if ns.json else (lambda m: print(m))
    log(f"{len(files)} images to process -> {out_dir}")
    results: list[Result] = []
    t0 = time.time()

    tasks = [(str(f), str(cache), not ns.no_visuals, ns.full_res) for f in files]
    workers = ns.workers if ns.workers > 0 else max(1, min(4, len(files) // 16))
    if workers > 1 and len(files) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_work, t): t[0] for t in tasks}
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                _progress(i, len(files), r, log)
    else:
        for i, t in enumerate(tasks, 1):
            r = _work(t)
            results.append(r)
            _progress(i, len(files), r, log)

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
        log(f"Wrote {n} XMP sidecar files")

    elapsed = time.time() - t0
    summary = _summary(results, elapsed)
    code = _exit_code(results)

    if ns.json:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "version": __version__,
            "report_dir": str(out_dir),
            "summary": summary,
            "results": _filter_rows(rows, ns.grade, ns.limit),
        }
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print("\nDone: " + " · ".join(f"{k} {v}" for k, v in summary["counts"].items())
              + f"\nElapsed {elapsed:.1f}s")
        if not ns.no_visuals:
            print(f"Report: {out_dir / 'report.html'}")
        print(f"Manifest: {out_dir / 'report.csv'}")
    return code


def _progress(i: int, total: int, r: Result, log) -> None:
    if r.error:
        tail = f"ERROR {r.error}"
    elif r.grade == "No bird":
        tail = "No bird"
    else:
        tail = f"{r.score:5.1f}  {r.grade}"
    log(f"[{i}/{total}] {tail:<12} {r.name}")


def cmd_one(ns) -> int:
    files = collect(ns.inputs, False)
    if len(files) != 1:
        _log("one expects exactly one image file.")
        return EXIT_INPUT
    cache = Path(ns.cache).expanduser() if ns.cache else Path.cwd() / WORKDIR_NAME
    cache.mkdir(parents=True, exist_ok=True)
    r = analyze_image(files[0], cache, make_visuals=not ns.no_visuals)
    print(json.dumps({"schema_version": SCHEMA_VERSION, "version": __version__,
                      "result": r.to_row()}, ensure_ascii=False))
    return _exit_code([r])


def cmd_explain(ns) -> int:
    files = collect(ns.inputs, False)
    if len(files) != 1:
        _log("explain expects exactly one image file.")
        return EXIT_INPUT
    cache = Path(ns.cache).expanduser() if ns.cache else Path.cwd() / WORKDIR_NAME
    cache.mkdir(parents=True, exist_ok=True)
    r = analyze_image(files[0], cache, make_visuals=False)
    d = r.to_row()
    rationale = [
        f"grade={d['grade']} score={d['score']}",
        f"eye_located={d['eye_located']} source={d['eye_source'] or 'none'} conf={d['eye_conf']}",
        f"eye high-frequency energy={d['peak_hf']} (working/canonical scale)",
        f"eye/body sharpness ratio={d['ratio_body']} (>1 means eye sharper than body)",
        f"frame ratio={d['global_ratio']} (<1 means something else in frame is sharper)",
    ]
    if d["note"]:
        rationale.append("note: " + d["note"])
    if d["error"]:
        rationale.append("error: " + d["error"])
    print(json.dumps({"schema_version": SCHEMA_VERSION, "version": __version__,
                      "result": d, "rationale": rationale}, ensure_ascii=False))
    return _exit_code([r])


def cmd_schema(ns) -> int:
    props = {
        "path": {"type": "string"}, "name": {"type": "string"},
        "grade": {"type": "string", "enum": ["Sharp", "Check", "Blurry", "No bird"]},
        "score": {"type": "number", "minimum": 0, "maximum": 100},
        "peak_hf": {"type": "number"}, "ratio_body": {"type": "number"},
        "global_ratio": {"type": "number"}, "peak_x": {"type": "number"},
        "peak_y": {"type": "number"}, "bird_x": {"type": "number"},
        "bird_y": {"type": "number"}, "bird_w": {"type": "number"},
        "bird_h": {"type": "number"}, "eye_located": {"type": "boolean"},
        "eye_source": {"type": "string", "enum": ["model", "head-zoom", ""]},
        "eye_conf": {"type": "number"}, "eye_px": {"type": "number"},
        "bird_conf": {"type": "number"}, "note": {"type": "string"},
        "elapsed": {"type": "number"}, "error": {"type": "string"},
    }
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "birdeye result record",
        "type": "object",
        "properties": props,
        "required": ["path", "name", "grade", "score", "eye_located", "error"],
        "$defs": {
            "scan_payload": {
                "type": "object",
                "properties": {
                    "schema_version": {"type": "integer"},
                    "version": {"type": "string"},
                    "report_dir": {"type": "string"},
                    "summary": {"type": "object"},
                    "results": {"type": "array", "items": {"$ref": "#"}},
                },
            }
        },
        "x-exit-codes": {"0": "ok", "2": "partial errors", "3": "all no-bird",
                        "4": "environment/model missing", "5": "invalid input"},
        "x-grade-thresholds": {"Sharp": ">=60", "Check": "32-59.9", "Blurry": "<32"},
    }
    print(json.dumps(schema, ensure_ascii=False, indent=1))
    return EXIT_OK


def cmd_doctor(ns) -> int:
    import platform
    import shutil
    from . import bridge, detector

    checks = {}
    for mod in ("numpy", "PIL", "scipy", "torch", "transformers"):
        try:
            __import__(mod)
            checks[mod] = True
        except Exception:
            checks[mod] = False
    bp = bridge.bridge_path()
    bridge_ok = Path(bp).exists()
    det_ok = detector.available()
    free_gb = shutil.disk_usage(Path.home()).free / 1e9
    payload = {
        "version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "bridge": {"path": str(bp), "exists": bridge_ok},
        "detector": {"model": detector.MODEL_ID, "available": det_ok},
        "deps": checks,
        "disk_free_gb": round(free_gb, 1),
        "ok": bridge_ok and all(checks.values()),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=1))
    return EXIT_OK if payload["ok"] else EXIT_ENV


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
    s.add_argument("--write-xmp", action="store_true", help="write XMP rating and keywords (off by default; explicit consent)")
    s.add_argument("--force-xmp", action="store_true", help="overwrite existing XMP files")
    s.add_argument("--full-res", action="store_true", help="deprecated: canonical eye-scale measurement now runs automatically")
    s.add_argument("--no-visuals", action="store_true", help="skip thumbnails; CSV only")
    s.add_argument("--json", action="store_true", help="stdout = pure JSON {summary, results}; logs to stderr")
    s.add_argument("--grade", action="append", choices=["Sharp", "Check", "Blurry", "No bird"],
                   help="only include these grades in JSON results (repeatable)")
    s.add_argument("--limit", type=int, help="cap JSON results to first N (after sorting)")
    s.set_defaults(func=cmd_scan)

    o = sub.add_parser("one", help="analyse a single image; stdout = JSON result")
    o.add_argument("inputs", nargs=1, help="one image file")
    o.add_argument("--cache", help="cache dir (default ./.birdeye-cache)")
    o.add_argument("--no-visuals", action="store_true", help="skip thumbnails/crop")
    o.set_defaults(func=cmd_one)

    e = sub.add_parser("explain", help="single image JSON result + human-readable rationale")
    e.add_argument("inputs", nargs=1, help="one image file")
    e.add_argument("--cache", help="cache dir (default ./.birdeye-cache)")
    e.set_defaults(func=cmd_explain)

    sc = sub.add_parser("schema", help="print JSON Schema of the result record")
    sc.set_defaults(func=cmd_schema)

    d = sub.add_parser("doctor", help="JSON environment/self check; exit 4 if unusable")
    d.set_defaults(func=cmd_doctor)

    i = sub.add_parser("info", help="show environment info (human readable)")
    i.set_defaults(func=cmd_info)

    ns = ap.parse_args(argv)
    return ns.func(ns)


if __name__ == "__main__":
    raise SystemExit(main())