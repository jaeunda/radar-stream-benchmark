# V2 functional evidence, 2026-10-30

The CPU run completed 2,800 independent 256² frames: E1 has 200 frames for each
of four training widths × two Pfa values; E2 has 200 frames at each of six SNRs.
Inputs retain continuous float64 power and quantized little-endian uint16 bytes.
Integer detections came from the C++ direct reference, with continuous detections
computed independently using floating integral sums. No GPU performance was measured.

All eight continuous and quantized Pfa estimates satisfy the preregistered ±15%
engineering tolerance. This is distinct from whether the theoretical probability
falls inside the empirical frame-bootstrap 95% interval. At Pfa=10⁻⁴, t=1 and
t=16, both continuous and quantized intervals lie below the theoretical value.
Those observations are retained; seeds, coefficients and sample counts were not
changed to make the intervals include theory.

At the main g=2,t=4,Pfa=10⁻⁴ operating point, quantized Pfa is approximately
9.73×10⁻⁵, with a frame-bootstrap interval of [9.14×10⁻⁵,1.032×10⁻⁴].
The exact rates and intervals are in the machine-readable analysis.

| SNR (dB) | Quantized exact-bin Pd | Detections / independent frames |
|---:|---:|---:|
| 0 | 0.00 | 0 / 200 |
| 5 | 0.05 | 10 / 200 |
| 10 | 0.59 | 118 / 200 |
| 15 | 1.00 | 200 / 200 |
| 20 | 1.00 | 200 / 200 |
| 25 | 1.00 | 200 / 200 |

Continuous exact-bin Pd matches quantized Pd at these sampled points. No input
cells clipped in this run. This does not prove that clipping is impossible or
that population Pd equals exactly zero/one. The analysis reports Wilson intervals
alongside the frame bootstrap, whose empirical intervals collapse at 0/200 and
200/200.

Raw evidence (about 1.8 GiB) is not published. The local `results/v2-functional-20261030/` holds
`frames.csv`, `summary.json`, `analysis.json`, `manifest.json`, all input bytes,
and `provenance/` with the matching executable and source. Input hashes are stored
per frame. Figures and a ten-page HTML evidence presentation are generated in
`results/v2-report-20261030-r2/`. GPU pages explicitly retain pending findings.

Given that raw evidence, analysis and figures were regenerated as follows.
`tools/report_v2.py` is available only in Git history:

```bash
python3 tools/analyze_functional.py results/v2-functional-20261030 \
  --out results/v2-functional-20261030/analysis.json
python3 tools/report_v2.py --functional results/v2-functional-20261030 \
  --out results/a-new-report-directory
```

V2 remains incomplete until actual GPU correctness, E3–E7, same-model three-session
confirmation and final performance interpretation have been completed. The new
source compiles and links with CUDA 13.0.88 for SM75, but compilation is not device
validation.
