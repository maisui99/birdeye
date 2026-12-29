---
name: birdeye
description: Offline macOS CLI that culls bird photographs (RAW/JPG) by whether the bird's EYE is in focus, grading each Sharp / Check / Blurry / No bird. Use when the user wants to filter or rank birding/wildlife photos by eye sharpness, find the keepers in a bird photo burst, detect out-of-focus bird eyes, or batch-triage RAW/JPG bird shots. Triggers include bird eye focus, eye-sharpness culling, bird photo selection, 鸟眼合焦, 筛鸟片, 选鸟片. Runs fully locally (Apple Vision + GroundingDINO); no cloud API.
compatibility: macOS 14+ on Apple Silicon; Python 3.9+; first run downloads ~1.3GB of models (GroundingDINO-tiny), fully offline afterwards. Requires the bundled Swift visionbridge binary (built by install.sh).
---

# birdeye — bird-eye focus culling

Cull bird photos by **eye** focus, not whole-image sharpness. A bird can sit in a
tack-sharp scene yet have a soft eye (missed focus); birdeye measures the eye
specifically and grades conservatively.

## When to use

- "Which of these bird shots have the eye in focus?" / "pick the keepers from this burst"
- "Filter my RAW/JPG bird photos by eye sharpness" / 筛鸟片 / 鸟眼合焦 / 选片
- Batch-triage a folder of wildlife photos into keep / review / discard.

Do NOT use for: species identification, general image quality, non-bird subjects.

## Setup (once per machine)

```bash
./install.sh                 # venv + deps + build Swift visionbridge + download models
./bin/birdeye doctor         # JSON env check; exit 0 = ready, 4 = not ready
```

`doctor` verifies the visionbridge binary, Python deps, model availability and disk.
If `ok:false`, run `./install.sh` (or rebuild the bridge) before scanning.

## Machine interface (prefer these over parsing HTML)

```bash
# folder -> one pure-JSON document on stdout (logs/progress on stderr)
./bin/birdeye scan <dir> -o <report_dir> --json

# single image -> JSON
./bin/birdeye one <file>

# single image -> JSON + human-readable rationale lines
./bin/birdeye explain <file>

# JSON Schema of the result record + exit codes + grade thresholds
./bin/birdeye schema
```

Useful flags: `--grade Sharp --grade Check` (filter), `--limit N` (cap JSON results),
`-j N` (workers), `--no-visuals` (skip overlay/crop images, faster), `--no-xmp`.
With `--json`, stdout is exactly one JSON document:
`{schema_version, version, report_dir, summary{total,counts,errors,elapsed_s}, results[]}`.

### Exit codes

| code | meaning |
|---|---|
| 0 | ok |
| 2 | partial (some files failed) |
| 3 | no bird detected in any input |
| 4 | environment not ready (run install.sh / doctor) |
| 5 | bad input (no image files) |

### Grades (score 0-100)

- **Sharp** ≥ 60 — eye crisply in focus, keep.
- **Check** 32-59.9 — eye not confirmed / too small to measure / soft; review manually.
- **Blurry** < 32 — eye measurably out of focus, discard.
- **No bird** — no bird detected; skip.

Conservative by design: uncertain eyes are capped at **Check**, never guessed Sharp
or Blurry. See `references/grading.md` for how to read borderline cases.

## Output artifacts

`scan -o <dir>` writes `report.html` (visual gallery), `report.csv`, `assets/`
(eye overlays + crops) and `.birdeye-cache/` (proxies/masks for fast rescans).
For agents, consume `--json` / `report.csv`, not the HTML.

## References

- `references/schema.md` — full result-record fields + JSON examples.
- `references/grading.md` — scoring model, rescue rules, and known limits
  (smooth plumage, tiny eyes <20px) so grades are interpreted correctly.