# V3 Tesla T4 evidence — 2026-10-30

Original user-supplied `radar-stream-validation-v3-evidence.zip`, copied byte for
byte from Downloads. Execution: 2026-10-30 13:04:14–13:04:53 UTC
(22:04:14–22:04:53 KST), Tesla T4, CUDA 13.0.88.

- [Original evidence ZIP](radar-stream-validation-v3-evidence.zip)
- [ZIP SHA-256](radar-stream-validation-v3-evidence.zip.sha256)
- [Verification record](validation.json)
- [Reproducible checker](verify.py)
- [Figure inventory](visualizations/index.json) and [provenance](visualizations/provenance.json)

Verification passed: archive CRC, all 38 payload checksums, all 61 source-file
hashes, source-tree identity, all 28 overlay files against the importing checkout,
and the visualization script and v2 notebook identities. Independent direct-window
recomputation agrees on every training sum and flag across 6,305 saved cells
(4,505 valid CUTs), with zero candidates and zero mismatches. Supplied logs record
8/8 passing CTest suites, including `cuda_direct` and `cuda_pipeline`.

All six figure sets contain PNG, SVG, plotted data and metadata. The checker
resolves all 12 figure source links to their archived evidence, checks their
hashes, and compares scene-map, mask, candidate, geometry and test-outcome data
against the independently verified input and logs. The copies below are extracted
without modification; rerunning the checker also verifies those copies.

| Figure | PNG | SVG | Plotted data |
|---|---|---|---|
| CFAR window | [PNG](visualizations/01-cfar-window.png) | [SVG](visualizations/01-cfar-window.svg) | [JSON](visualizations/01-cfar-window.data.json) |
| Pipeline | [PNG](visualizations/02-pipeline.png) | [SVG](visualizations/02-pipeline.svg) | [JSON](visualizations/02-pipeline.data.json) |
| Test outcomes | [PNG](visualizations/03-test-outcomes.png) | [SVG](visualizations/03-test-outcomes.svg) | [JSON](visualizations/03-test-outcomes.data.json) |
| Input, sums, thresholds and detections | [PNG](visualizations/04-smoke-maps.png) | [SVG](visualizations/04-smoke-maps.svg) | [JSON](visualizations/04-smoke-maps.data.json) |
| Input distribution, row profile and candidate order | [PNG](visualizations/04-smoke-profiles.png) | [SVG](visualizations/04-smoke-profiles.svg) | [JSON](visualizations/04-smoke-profiles.data.json) |
| Valid region and independent sum agreement | [PNG](visualizations/04-smoke-sum-agreement.png) | [SVG](visualizations/04-smoke-sum-agreement.svg) | [JSON](visualizations/04-smoke-sum-agreement.data.json) |

![Saved CPU smoke input, local sums, thresholds, margins, detections and oracle comparison](visualizations/04-smoke-maps.png)

This is a successful **default correctness and visualization run**. Functional
E1/E2, functional CUDA replay, pilot and confirmation outputs are absent;
`performance_valid=false`. It supplies no Pfa/Pd estimates, GPU timing, capacity,
or performance-hypothesis verdict. GPU tests were inspected from supplied logs,
not rerun locally. The ZIP records executable hashes but does not include the
executables. The six figures describe conceptual geometry, recorded test outcomes
and CPU smoke data; the attached T4 metadata does not make the CPU maps GPU maps.
No HTML report is present or generated during import.

Repeat verification from the repository root:

```bash
python3 results/validation-v3-t4-20261030/verify.py
```

Check the original archive digest from this directory:

```bash
sha256sum -c radar-stream-validation-v3-evidence.zip.sha256
```
