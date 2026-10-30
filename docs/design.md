# Detection experiment

The experiment asks whether GPU reuse, compact output, and overlap increase sustainable
input load while preserving every detection. Input maps are row-major little-endian
`uint16`, with range along rows and Doppler along columns. Axes use bins.

[![CA-CFAR window: 144 training cells surround 24 guard cells and one cell under test.](assets/diagrams/cfar_window.png)](assets/diagrams/cfar_window.svg)

## Exact output contract

For guard radius g and training width t, r = g + t and
N = (2r + 1)² − (2g + 1)². The training sum excludes the inner guard square and CUT.
Only r ≤ y < H − r and r ≤ x < W − r are valid; all other flags are zero.
Candidates are ascending row-major `uint32` indices.

The main operating point is H = W = 256, g = 2, t = 4, N = 144, and Pfa = 10⁻⁴.
The host computes c = expm1(−log(Pfa)/N), then A = floor(2³²c + 0.5).
All paths use the stored A and the strict integer comparison:

```text
(uint64(cut) << 32) > A * uint64(training_sum)
```

Equality is a nondetection. Shapes are at most 1024 × 1024, g is 0–2, and t is 1–16.
Configuration validation rejects empty valid regions and any possible uint64 product
overflow. Training sums fit uint32; full-map summed-area values require uint64.

Independent Gaussian real and imaginary components give power (n1² + n2²)/2.
Quantization is clip(floor(128P + 0.5), 0, 65535). Every input bank records clipping,
generation details, and its byte hash. A seed alone does not establish cross-platform
identity. Continuous-noise Pfa validation and quantized Pfa validation are separate.

## Comparisons

Global Direct reads each training window. Shared Tile cooperatively loads the halo
before a block-wide barrier; threads outside the valid CUT region still participate.
SAT64 includes row scan, transpose, second scan, and query. Its preparation is charged
to each frame. Shared and SAT paths are implemented in `src/cuda/pipeline.cu`; the recorded v3 T4 correctness suites pass, while performance comparisons remain unmeasured.

Full Flag returns all flags and constructs a host list. Compact uses stable scan and
scatter, and includes count transfer, host count observation, and the variable-length
list transfer. Both finish only when the same list is available on the host.

B0 uses Direct 16 × 16, full flags, pinned buffers, one stream, and batch = 1.
B1 changes block shape, B2 local-sum algorithm, B3 output path, and B4 stream count.
Selections are made in pilot runs and remain fixed during confirmation. A stage can
retain its predecessor when no candidate improves the measured result.

## Evidence gates

The current CPU oracle and optional CUDA Direct test establish exact sums, boundaries,
flags, and ordered indices. Before timing future paths, extend the checks to SAT
coordinates, stable compaction, recursive scans, and asynchronous slot lifetimes.
GPU stream reuse must agree with serial results over at least 1,000 frames.
Correctness failure invalidates that configuration's performance comparison.
