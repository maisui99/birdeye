# birdeye · automatic bird-eye focus culling

Batch-check RAW / JPG bird photos on macOS for "is the bird's eye in focus", and output a score,
a three-level verdict, plus XMP ratings and keywords that Lightroom / Capture One / Finder can read.
**All inference runs locally; photos are never uploaded.** (The eye-detector model is downloaded once
on first run; afterwards it works fully offline.)

---

## Use as an Agent Skill (skills.sh)

birdeye ships a spec-compliant [`SKILL.md`](SKILL.md) (open [Agent Skills](https://agentskills.io)
format), so any compatible agent (Claude Code, Cursor, Windsurf, …) can install and drive it:

```bash
npx skills add maisui99/birdeye            # install into the current project
npx skills add maisui99/birdeye -g         # or user-wide
npx skills add maisui99/birdeye --list     # inspect before installing
```

Once installed it appears on the [skills.sh](https://www.skills.sh) leaderboard (ranked by
install telemetry). The skill teaches agents the machine interface below instead of scraping HTML.

### Machine interface (for agents / scripts)

```bash
birdeye scan <dir> -o <report> --json   # one pure-JSON doc on stdout; logs on stderr
birdeye one <file>                     # single-image JSON
birdeye explain <file>                 # JSON + rationale lines
birdeye schema                         # JSON Schema + exit codes + grade thresholds
birdeye doctor                         # env readiness JSON (exit 0 ready / 4 not ready)
```

Exit codes: `0` ok · `2` partial failures · `3` no bird · `4` env not ready · `5` bad input.
See [`references/schema.md`](references/schema.md) and [`references/grading.md`](references/grading.md).

---

## 1. Install

```bash
cd birdeye
bash install.sh            # creates a venv, installs deps (incl. torch / transformers), compiles the macOS bridge
./bin/birdeye info         # verify
```

Requirements: macOS 14+ (uses Vision's foreground instance mask), Command Line Tools (`xcode-select --install`).
`install.sh` tries to link `birdeye` into `/usr/local/bin`; skip that with `bash install.sh --no-link`
and call `./bin/birdeye` directly.

On first run the eye detector `IDEA-Research/grounding-dino-tiny` is downloaded from HuggingFace
(~1.3GB, cached under `~/.cache/huggingface`) and the optional CLIP model used by the non-bird filter
(`ViT-B/32`, ~340MB, installed by `install.sh` via `pip install clip`, cached under `~/.cache/clip`);
fully offline afterwards. If CLIP is not installed the filter is skipped and everything still works.

## 2. Usage

```bash
# Scan a folder (writes nothing into the photo folder; only a report)
birdeye scan ~/Pictures/birds -r -o ~/birds-culling

# Also write XMP tags: 5 stars = Sharp, 3 = Check, 1 = Blurry, with Green / Yellow / Red labels
birdeye scan ~/Pictures/birds -r -o ~/birds-culling --write-xmp

# Large batches (thousands of photos): use worker processes; ~1.5-2 s per photo (CPU)
birdeye scan ~/Pictures/2026 -r -o ~/2026-culling -j 2 --write-xmp
```

Options:

| Option | Description |
|---|---|
| `-r` | Recurse into subfolders |
| `-o DIR` | Report output folder (default `./birdeye-report`) |
| `-j N` | Worker processes; default auto by image count (on 16GB machines keep it <=2, the model uses memory) |
| `--write-xmp` | Write XMP sidecars (`<original name>.xmp`); the original file is never modified |
| `--force-xmp` | Overwrite existing XMP files |
| `--full-res` | Re-check the candidate region at full resolution (slower, more accurate) |
| `--no-visuals` | CSV only, no thumbnails |
| `--json` | Also print JSON details |

Set `BIRDEYE_TORCH_THREADS` to limit torch threads per process (default 4).

## 3. Output

- `report.html`: grouped by Sharp / Check / Blurry. On the left the whole frame (red circle = confirmed eye
  position; no circle when the eye could not be reliably located), on the right the zoomed crop — at a glance
  you can tell whether the circle is on an eye and whether it is sharp. Photos that are not birds at all
  (people, the moon, landscapes, leaves…) are **skipped**: no score, no card, no images — just their file
  names under a "No bird" heading at the bottom (and a `No bird` row in the CSV).
- `report.csv`: filename, verdict, score, eye high-frequency energy, eye/body ratio, frame ratio, eye status
  (`eye_located`, `eye_source` = `model` / `head-zoom` / empty, `eye_conf`, `eye_px`), bird confidence, notes, etc.
- `*.xmp`: same-name sidecar next to the original (`IMG_0001.CR3.xmp`); filter by rating or colour label in Lightroom.

### Sample report

A trimmed sample is included in the repo: [`docs/sample-report/report.html`](docs/sample-report/report.html)
(23 photos from a real 558-photo scan, covering Sharp / Check / Blurry and the various notes).
Download and open it in a browser; [`docs/sample-report/report.csv`](docs/sample-report/report.csv) is the
matching manifest (local paths removed).

## 4. How it works

1. **Skip non-bird frames**: a whole-frame bird classifier (macOS Vision) is the first pass. When its bird
   confidence is weak (< 0.03), the frame is checked with zero-shot CLIP against bird / person / moon /
   plant / landscape prompts; if P(bird) < 0.40 the photo is not a bird and is skipped outright
   (`No bird`, note `skipped: not a bird photo`) instead of being scored as a blurry bird. The CLIP check
   is only used in the low-confidence zone, so sharp real birds that CLIP alone misjudges are not lost.
2. **Find the bird**: macOS Vision's foreground instance mask gives the bird outline; when the mask merges
   flowers, twigs and the bird into one instance, the attention saliency box picks the "most bird-like" part,
   and we crop the bird body to a working crop (long side normalised to 640).
3. **Find the eye**: the local vision model GroundingDINO (open vocabulary) looks for `bird eye` / `bird head`
   directly on the bird crop. Degenerate eye boxes (too small, too large, too flat, touching the crop edge)
   are filtered out. A box is only accepted as the eye when it passes the reliability gate:
   eye-box confidence >= 0.30 (>= 0.40 when the detector gave no head box), the eye centre lies inside the
   detector's "bird head" box when one exists, and the frame classifier has at least 0.10 confidence that
   there is a bird. **Head-zoom second pass:** when the first pass finds no reliable eye but did find a head
   box, the head region is cut from the full-resolution proxy, padded and enlarged to 640 px, and the
   detector runs again (eye confidence >= 0.35) — small / distant eyes become large enough to box.
   If nothing passes, the photo is marked as "eye not reliably located": no marker is drawn,
   the sharpest spot on the body is scored instead, and the result is capped at "Check". This keeps circles
   off wings, backs and twigs on photos where the eye is hidden, too small or out of frame.
4. **Measure sharpness**: centred on the eye-box centre, a small window with half-size `0.6 × eye-box side`
   (8-24px) is scored with `high-frequency energy = pixel-level gradient energy − gradient energy after blur`
   (normalised by luminance). Measured at working scale: a sharp eye is ~0.18-0.66, slightly soft 0.13-0.18,
   clearly out of focus <0.13. The window is fixed — we never "pick the sharpest tile" around the eye, so
   sharper nearby feathers or noise cannot steal the measurement.
   **Canonical eye-scale rescue:** when the eye is confirmed and at least 20 px in the full-res proxy, a
   second measurement rescales a local patch so the eye box is exactly 36 px, making close-up and distant
   birds comparable (sharp ~0.18-0.42, soft ~0.07-0.15, out of focus <0.09 at that scale). This canonical
   verdict is used only to *promote* a conservative working-scale result (e.g. a small-eyed bird capped at
   Check) when it confirms a sharp eye; it never demotes a result, so proven grades cannot regress. Eyes
   smaller than 20 px in the proxy stay on the working-scale measurement capped at Check, because heavy
   upscaling would invent pixels rather than measure real detail.
   **Smooth-plumage rescue:** on pale / featureless heads the wide eye window is diluted by smooth feathers
   and under-reads a crisp eye (false "Blurry"). A tighter window (0.3x eye side) that is both strong in
   absolute terms (hf >= 0.20) and much stronger than the wide window (>= 1.8x) is the signature of
   "sharp eye, smooth surround"; only then is the tight measurement trusted, again promote-only. Genuinely
   out-of-focus eyes stay below 0.20 even in the tight window, so they are never rescued.
5. **Score**: `(eye high-frequency energy / 0.33) ^ 0.85 × 100`, plus two adjustments: discount when the eye is
   clearly softer than the body (focus is elsewhere), and slightly when something else in the frame is sharper.
   - **Sharp** (>=60): eye is crisp, keep it
   - **Check** (32-60): soft or position unverified, take a look
   - **Blurry** (<32): eye is clearly out of focus

   The score always agrees with the verdict: when the eye cannot be confirmed and the result is capped at
   Check, the score is capped at 59.9 too (no "Check 100"), while `peak_hf`, `ratio_body` and `global_ratio`
   in the CSV keep the raw body measurements.

Measured on the same sharp original with synthetic Gaussian blur (at working scale):

| Sample | Score | Verdict |
|---|---|---|
| Original (sharp) | 90-100 | Sharp |
| Blur 2px | 20-45 | Check / Blurry |
| Blur 4px or more | <15 | Blurry |

## 5. Known limits

- **Tiny birds in frame** (eye-box side < 20px in the full-res proxy): heavy upscaling would measure
  interpolation, not real detail, so these stay on the working-scale measurement capped at "Check" with a
  note; the zoomed crop should be checked by hand. Slightly larger small eyes (>= 20px proxy) are measured
  at canonical scale and can be promoted to Sharp when genuinely in focus.
- **Flying birds, backlit silhouettes, overall-dark black-headed birds**: the detector often gives no eye box
  or lands on a wing/back outline; the reliability gate rejects it, the photo is marked "eye not reliably
  located" (no circle, scored at the sharpest spot on the body) and capped at "Check". Among photos where the
  gate accepts the box, a small share (~10%) can still point at a feather instead of the eye — check those
  marked "Low bird-detection confidence" or "Eye is small in frame" first.
- **Head tucked into feathers, or a bird facing away**: no visible eye; the result only reflects body sharpness.
- **Multiple birds**: only the most salient bird is evaluated (merged masks are evaluated as one).
- **RAW decoding** uses macOS ImageIO (the same decoder as Preview): the embedded full-size preview is tried
  first, and full RAW decode is only a fallback when the preview is too small — a 33MB CR3 takes ~3 s.
  CR2 / NEF / ARW have not been verified one by one; decoding failures are reported per photo without
  breaking the batch.

## 6. Tuning

Thresholds and normalisation live in `src/birdeye/focus.py`:

```python
def grade(score):          # grade boundaries
    if score >= 60: return "Sharp"
    if score >= 32: return "Check"
    return "Blurry"

s_abs = min(1.0, max(0.0, peak_hf / 0.33))   # 0.33 = typical eye-window hf of a sharp eye
```

If "Sharp" results still look a bit soft, lower `0.33` (e.g. 0.28) to make scoring stricter overall;
raise it for the opposite. The detector thresholds are in `src/birdeye/detector.py`
(`BOX_THRESHOLD` / `TEXT_THRESHOLD`); the eye reliability gate constants (`EYE_CONF_MIN`,
`EYE_CONF_MIN_NO_HEAD`, `HEAD_PAD`, `BIRD_CONF_MIN`), the head-zoom bar (`ZOOM_EYE_CONF_MIN`) and the
canonical-scale constant (`K_CANON`) and the smooth-plumage rescue bars (`TIGHT_HALF`, `TIGHT_MIN_HF`,
`TIGHT_RATIO`) are at the top of `src/birdeye/pipeline.py`; the canonical eye size and
trust threshold (`EYE_CANON_SIDE`, `CANON_MIN_PROXY_SIDE`) are in `src/birdeye/focus.py`.
Just re-run after changing them, no rebuild needed.

## 7. Layout

```
birdeye/
├── install.sh                 installer
├── bin/birdeye                command-line entry
├── bin/visionbridge           macOS native bridge (build artifact)
├── swift/VisionBridge.swift   bridge source: decode / mask / saliency / classification
├── docs/sample-report/        sample HTML report + manifest + images
└── src/birdeye/
    ├── cli.py                 command line
    ├── bridge.py              invokes visionbridge
    ├── birdcheck.py           CLIP zero-shot bird check (skip non-bird frames)
    ├── detector.py            GroundingDINO eye/head detection
    ├── focus.py               eye candidates, eye-window sharpness scoring
    ├── pipeline.py            per-image pipeline
    ├── report.py              HTML / CSV
    └── xmp.py                 XMP sidecars
```