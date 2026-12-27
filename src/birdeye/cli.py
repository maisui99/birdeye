"""命令行入口。"""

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
    # 去重，保持顺序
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
        print("没有找到可处理的图片（支持 RAW / JPG / HEIC 等）。", file=sys.stderr)
        return 1

    out_dir = Path(ns.report_dir).expanduser() if ns.report_dir else Path.cwd() / "birdeye-report"
    cache = out_dir / WORKDIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"待处理 {len(files)} 张 → {out_dir}")
    results: list[Result] = []
    t0 = time.time()

    tasks = [(str(f), str(cache), not ns.no_visuals, ns.full_res) for f in files]
    # 小批量时多进程的启动开销比省下的时间还多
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

    results.sort(key=lambda r: (r.grade != "确定", r.grade != "疑似", -r.score))
    rows = [r.to_row() for r in results]
    write_csv(rows, out_dir / "report.csv")
    if not ns.no_visuals:
        write_html(results, out_dir / "report.html", title=f"鸟眼合焦报告 · {out_dir.name}")

    if ns.write_xmp:
        n = 0
        for r in results:
            if r.grade in ("确定", "疑似", "跑焦") and not r.error:
                if write_sidecar(Path(r.path), r.grade, r.score, force=ns.force_xmp):
                    n += 1
        print(f"已写入 {n} 个 XMP 标签文件")

    counts: dict[str, int] = {}
    for r in results:
        counts[r.grade] = counts.get(r.grade, 0) + 1
    print(
        "\n完成："
        + " · ".join(f"{k} {v}" for k, v in counts.items())
        + f"\n用时 {time.time() - t0:.1f}s"
    )
    if not ns.no_visuals:
        print(f"报告：{out_dir / 'report.html'}")
    print(f"清单：{out_dir / 'report.csv'}")

    if ns.json:
        print(json.dumps([r.to_row() for r in results], ensure_ascii=False, indent=1))
    return 0


def _progress(i: int, total: int, r: Result) -> None:
    if r.error:
        tail = f"错误 {r.error}"
    elif r.grade == "未检测到鸟":
        tail = "未检测到鸟"
    else:
        tail = f"{r.score:5.1f}  {r.grade}"
    print(f"[{i}/{total}] {tail:<12} {r.name}")


def cmd_info(ns) -> int:
    from . import bridge, detector

    print(f"birdeye {__version__}")
    print(f"桥接程序：{bridge.bridge_path()}")
    print("依赖：macOS 14+（Vision 前景实例掩码）、Python 3.9+、numpy、Pillow、scipy、torch、transformers")
    ok = "已安装" if detector.available() else "未安装（退回纯规则定位）"
    print(f"眼部定位模型：{detector.MODEL_ID} · {ok}")
    print("  首次运行会自动从 HuggingFace 下载并缓存（约 1.3GB），之后离线可用")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="birdeye",
        description="自动识别 RAW / JPG 中鸟眼是否合焦，输出评分、分级与 XMP 标签。",
    )
    ap.add_argument("--version", action="version", version=f"birdeye {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="扫描文件夹并生成报告")
    s.add_argument("inputs", nargs="+", help="图片或文件夹")
    s.add_argument("-r", "--recursive", action="store_true", help="递归子文件夹")
    s.add_argument("-o", "--report-dir", help="报告输出目录（默认 ./birdeye-report）")
    s.add_argument("-j", "--workers", type=int, default=0, help="并发进程数（默认按图片数量自动，小批量=1）")
    s.add_argument("--write-xmp", action="store_true", help="写入 XMP 评级与关键词（默认不写）")
    s.add_argument("--force-xmp", action="store_true", help="覆盖已存在的 XMP")
    s.add_argument("--full-res", action="store_true", help="对候选区域再做一次全分辨率核验（慢，更准）")
    s.add_argument("--no-visuals", action="store_true", help="不生成缩略图，只要 CSV")
    s.add_argument("--json", action="store_true", help="同时输出 JSON 明细")
    s.set_defaults(func=cmd_scan)

    i = sub.add_parser("info", help="查看环境")
    i.set_defaults(func=cmd_info)

    ns = ap.parse_args(argv)
    return ns.func(ns)


if __name__ == "__main__":
    raise SystemExit(main())
