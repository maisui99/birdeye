"""Communication with the macOS native bridge binary (bin/visionbridge)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

BRIDGE = Path(__file__).resolve().parents[2] / "bin" / "visionbridge"


def bridge_path() -> Path:
    env = os.environ.get("BIRDEYE_BRIDGE")
    if env and Path(env).exists():
        return Path(env)
    if BRIDGE.exists():
        return BRIDGE
    alt = shutil.which("visionbridge")
    if alt:
        return Path(alt)
    raise RuntimeError(
        "Cannot find visionbridge. Run install.sh first (it compiles it with swiftc), "
        "or set BIRDEYE_BRIDGE to the executable path."
    )


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(bridge_path()), *args],
        capture_output=True,
        text=True,
        timeout=180,
    )


def analyze(image: Path, workdir: Path, max_px: int = 2048) -> dict:
    """Generate proxy + mask and return normalised coordinates (top-left origin)."""
    workdir.mkdir(parents=True, exist_ok=True)
    stem = image.stem[:40] or "img"
    json_path = workdir / f"{stem}.json"
    mask_path = workdir / f"{stem}.mask.bin"
    proxy_path = workdir / f"{stem}.proxy.jpg"

    proc = _run([
        "analyze", str(image), str(json_path), str(mask_path), str(proxy_path), str(max_px)
    ])
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"visionbridge exited with code {proc.returncode}")

    info = json.loads(json_path.read_text())
    info["_mask_path"] = str(mask_path)
    info["_proxy_path"] = str(proxy_path)
    return info


def crop(image: Path, rect: tuple[float, float, float, float], out: Path, max_px: int = 1024) -> dict:
    x, y, w, h = rect
    proc = _run(["crop", str(image), str(out), f"{x:.6f}", f"{y:.6f}", f"{w:.6f}", f"{h:.6f}", str(max_px)])
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "visionbridge crop failed")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}
