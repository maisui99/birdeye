# Reading birdeye grades correctly

## Scoring model

Score is built from the **eye's** high-frequency energy (Laplacian + gradient +
local contrast) at a canonical eye scale, relative to the body and to the sharpest
region in frame. A crisp eye on a soft body scores high; a crisp background with a
soft eye scores low. Whole-image sharpness is deliberately NOT the signal.

## Promote-only rescues (never demote)

Three rules can only RAISE a grade upward, never lower it, so a confirmed-sharp eye
is never punished:

1. **head-zoom** — when the full-frame eye detector misses, re-detect inside the
   head crop; a confident hit counts as a located eye.
2. **canonical eye scale** — re-measure hf at a fixed 36px eye side (upscale ≤5×,
   eye ≥20px in proxy) so small-but-sharp eyes aren't under-scored.
3. **smooth-plumage tight window** — pale/untextured birds (e.g. Daurian Starling)
   dilute the wide eye window with flat feathers. If a tight window (0.3×) reaches
   hf ≥0.20 AND ≥1.8× the wide window, trust the tight window (the eye rim/iris is
   genuinely sharp). Genuinely defocused eyes stay <0.20 in both windows, so this
   cannot rescue a true Blurry.

## Known limits (interpret Check accordingly)

- **Tiny eyes (<20px in the 1600px proxy)**: heavy upscaling under-measures; these
  are capped at Check even if the eye looks fine. Treat Check-with-small-eye_px as
  "review at full resolution", not "bad".
- **Occluded / back-facing / eye not visible**: eye unconfirmed → Check. Not a
  focus failure; the eye simply can't be measured.
- **Check is the honest bucket**: it means "not provably sharp, not provably soft".
  Do not auto-discard Check; surface for human review.
- **Blurry** means the eye was located AND measurably out of focus — safe to discard.
- **No bird** means no bird detected — skip, not a quality judgement.

## Practical triage

- Keep: Sharp.
- Review: Check (prioritise larger eye_px / higher score first).
- Discard: Blurry.
- Ignore: No bird.