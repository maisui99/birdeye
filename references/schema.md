# birdeye machine contract

## scan --json (stdout, one document)

```json
{
  "schema_version": 1,
  "version": "1.5.0",
  "report_dir": "/abs/path/report",
  "summary": {"total": 566, "counts": {"Sharp": 158, "Check": 332, "Blurry": 20, "No bird": 56}, "errors": 0, "elapsed_s": 900.1},
  "results": [ /* result records, best score first */ ]
}
```

Logs and progress go to **stderr**; stdout stays parseable. `--grade`/`--limit`
filter/slice `results` only (summary still describes the full run).

`report.csv` is plain UTF-8 **without BOM** (safe for naive csv/pandas parsers).

## Result record fields

| field | type | meaning |
|---|---|---|
| path / name | string | absolute path / filename |
| grade | string | Sharp / Check / Blurry / No bird |
| score | number | 0-100 eye-focus score |
| peak_hf | number | eye high-frequency energy at working/canonical scale (higher = crisper) |
| ratio_body | number | eye hf / body hf; >1 eye sharper than body |
| global_ratio | number | eye hf / sharpest-region hf; <1 something else in frame is sharper |
| peak_x / peak_y | number | eye centre in original pixels |
| bird_x/y/w/h | number | bird bbox in original pixels |
| eye_located | bool | eye position confirmed (model or head-zoom) |
| eye_source | string | "model" / "head-zoom" / "" (none) |
| eye_conf | number | eye detector confidence 0-1 |
| eye_px | number | eye box side, original pixels |
| bird_conf | number | bird detector confidence |
| note | string | human note (e.g. eye not confirmed / too small) |
| elapsed | number | seconds for this file |
| error | string | non-empty if this file failed |

## one / explain

`one <file>` -> `{schema_version, version, result}`.
`explain <file>` -> same plus `rationale: [string]` (grade, eye source/conf, hf, ratios).

## Exit codes

0 ok · 2 partial failures · 3 no bird anywhere · 4 env not ready · 5 bad input.

## Grade thresholds

Sharp ≥ 60 · Check 32-59.9 · Blurry < 32 · No bird = no detection.