# birdeye · automatic bird-eye focus culling

Batch-check RAW / JPG bird photos on macOS for "is the bird's eye in focus", and output a score,
a three-level verdict, plus XMP ratings and keywords that Lightroom / Capture One / Finder can read.
**All inference runs locally; photos are never uploaded.** (The eye-detector model is downloaded once
on first run; afterwards it works fully offline.)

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
(~1.3GB, cached under `~/.cache/huggingface`); fully offline afterwards.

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

- `report.html`: grouped by Sharp / Check / Blurry. On the left the whole frame (red circle = detected eye position),
  on the right the zoomed eye crop — at a glance you can tell whether the circle is on an eye and whether it is sharp.
- `report.csv`: filename, verdict, score, eye high-frequency energy, eye/body ratio, frame ratio, eye source
  (`eye_source`: `model` = located by the detector, `rule` = heuristic fallback), notes, etc.
- `*.xmp`: same-name sidecar next to the original (`IMG_0001.CR3.xmp`); filter by rating or colour label in Lightroom.

### Sample report

A trimmed sample is included in the repo: [`docs/sample-report/report.html`](docs/sample-report/report.html)
(23 photos from a real 558-photo scan, covering Sharp / Check / Blurry and the various notes).
Download and open it in a browser; [`docs/sample-report/report.csv`](docs/sample-report/report.csv) is the
matching manifest (local paths removed).

## 4. How it works

1. **Find the bird**: macOS Vision's foreground instance mask gives the bird outline; when the mask merges
   flowers, twigs and the bird into one instance, the attention saliency box picks the "most bird-like" part,
   and we crop the bird body to a working crop (long side normalised to 640).
2. **Find the eye**: the local vision model GroundingDINO (open vocabulary) looks for `bird eye` / `bird head`
   directly on the bird crop. Degenerate eye boxes (too small, too large, too flat, touching the crop edge)
   are filtered out; the highest-confidence eye box centre becomes the scoring point.
   Only when the model gives no eye box do we fall back to pure rules (dark-core connected components +
   bright ring + catchlight), restricted to the model's "bird head" box. Rule-based results are capped at
   "Check" and flagged for manual review.
3. **Measure sharpness**: centred on the eye-box centre, a small window with half-size `0.6 × eye-box side`
   (8-24px) is scored with `high-frequency energy = pixel-level gradient energy − gradient energy after blur`
   (normalised by luminance). Measured at working scale: a sharp eye is ~0.18-0.66, slightly soft 0.13-0.18,
   clearly out of focus <0.13. The window is fixed — we never "pick the sharpest tile" around the eye, so
   sharper nearby feathers or noise cannot steal the measurement.
4. **Score**: `(eye high-frequency energy / 0.33) ^ 0.85 × 100`, plus two adjustments: discount when the eye is
   clearly softer than the body (focus is elsewhere), and slightly when something else in the frame is sharper.
   - **Sharp** (>=60): eye is crisp, keep it
   - **Check** (32-60): soft or position unverified, take a look
   - **Blurry** (<32): eye is clearly out of focus

Measured on the same sharp original with synthetic Gaussian blur (at working scale):

| Sample | Score | Verdict |
|---|---|---|
| Original (sharp) | 90-100 | Sharp |
| Blur 2px | 20-45 | Check / Blurry |
| Blur 4px or more | <15 | Blurry |

## 5. Known limits

- **Tiny birds in frame** (eye-box side < 20px at working scale, only a few pixels per eye): the sharpness
  number is unreliable; such photos are capped at "Check" with a note, and the zoomed crop should be checked by hand.
- **Flying birds, backlit silhouettes, overall-dark black-headed birds**: the detector often gives no eye box
  or lands on the head outline; we fall back to rules (restricted to the head box) with a "please verify" note,
  capped at "Check"; with no candidate at all the note says the eye was not located. Occasionally a wing or
  feather is still mistaken for an eye (< ~10%).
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
(`BOX_THRESHOLD` / `TEXT_THRESHOLD`); just re-run after changing them, no rebuild needed.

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
    ├── detector.py            GroundingDINO eye/head detection
    ├── focus.py               eye candidates, eye-window sharpness scoring
    ├── pipeline.py            per-image pipeline
    ├── report.py              HTML / CSV
    └── xmp.py                 XMP sidecars
```