# BungeoVision Sample

A small, synthetic-only computer vision demo that separates measurements from
inferences. It estimates a frame-wide RGB shift using a control area, reports
remaining local changes inside a specified region, and abstains when its
assumptions fail.

## Run locally

Python 3.10+; no dependency installation, account, API key, or GPU. The command
accepts a fixture name, not an image file or URL. It runs locally and does not
make network requests. Use a clean directory for generated outputs.

```sh
python3 vision_sample.py combined --svg > report.json
python3 -m unittest -v
```

Open the generated `comparison.svg` locally to compare the reference and
candidate side by side. The dashed box marks the analysis region. Existing
SVGs are not overwritten. The shell redirection shown above can overwrite
`report.json`; use a fresh filename or omit redirection to print to stdout. Use `python3 vision_sample.py --help` to list options.

## How it works

1. **Generate:** Each fixture produces two registered 24 × 24 synthetic grids
   of RGB patches. The occlusion fixture supplies a known invalid-pixel mask;
   it does not demonstrate automatic occlusion detection. The local event
   occupies fixed coordinates `[8,8,16,16)`, independent of the chosen ROI.
2. **Measure:** Frame-wide channel means and brightness (an arithmetic mean
   of encoded RGB, not perceptual luminance) use the 8-bit intensity scale.
   Dark and bright counts use brightness ≤32 and ≥224. Endpoint count measures
   any channel at 0 or 255; these endpoints are conservatively treated as
   ambiguous rather than proved clipping.
3. **Check:** The fixture has designated calibration strips at rows `[0,4)`
   and `[20,24)`. Exclude any pixels inside the user-selected ROI and require at
   least 16 remaining controls on **each** image half (at least 32 total). Check for known invalid pixels, endpoints,
   and nonuniform control. A nonuniform event in a control strip triggers
   abstention; the strips are fixture design, not automatically selected.
4. **Compare:** Estimate each global channel offset using the median control
   difference. Subtract the offsets; abstain if any control residual exceeds
   2 in any channel. Mark ROI changes when the largest absolute residual
   exceeds 3. These are illustrative thresholds, not calibrated accuracy.
5. **Report:** JSON identifies units, conditions, and status. On abstention,
   it retains raw observations but suppresses inferences and gives reasons.
   ROI and change bounds use zero-based, top-left pixel coordinates:
   `[x0,y0,x1,y1)` (the right and bottom coordinates are exclusive).

Example: `combined` returns `status: "ok"`, an estimated RGB offset of
`[12,12,12]`, and 64 changed ROI pixels bounded by `[8,8,16,16]`. Changing the
ROI is supported: `python3 vision_sample.py local --roi 4 4 10 10` measures
only 4 changed pixels inside the selected part of the event. A nonoverlapping
ROI reports no local change there, not no change anywhere in the frame.

| Fixture | Expected outcome with default ROI |
| --- | --- |
| identical | Zero shift and zero changed pixels |
| global | +12 per channel, no local residual above threshold |
| local | Zero shift and 64 changed pixels |
| combined | +12 per channel and 64 changed pixels |
| clipped | Abstains on a channel endpoint |
| occluded | Abstains on a known invalid-pixel mask |
| bad-control | Abstains on a nonuniform control |

## Scope and reuse

This demo does not register images, model exposure nonlinearity or gamma,
infer causes, estimate confidence probabilities, analyze video time series,
or ingest real images. Balanced controls help detect the half-frame bias
fixture but do not prove that controls are unchanged. If both strips undergo
the same local change, it can masquerade as a global shift and bias ROI
residuals without triggering abstention. A low control residual is not
evidence of cause or calibrated confidence.

`vision_sample.py` contains the generator, deterministic comparison functions,
SVG renderer, and CLI. The tests cover the case matrix, input bounds,
reproducibility, fixed output handling, and a CLI run with socket creation
disabled. All visual assets are generated at runtime. No third-party code,
models, or assets are bundled. No separate software license is included
in this candidate.
