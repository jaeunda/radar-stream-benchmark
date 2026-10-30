# Radar Stream Benchmark

**How many radar power-map streams can a GPU process before detection results miss their deadline?**

This experiment compares CUDA memory reuse, candidate compaction, and frame overlap for
2D CA-CFAR detection. Every configuration must return the same ordered candidate list.
The input is a prepared linear power map; the output is a candidate list available on the host.

[![Detection pipeline: three local-sum algorithms produce identical flags; two return paths produce the same ordered host list.](docs/assets/diagrams/pipeline.png)](docs/assets/diagrams/pipeline.svg)

The **v4 Tesla T4 experiment** measures **676 input streams versus 304 for the baseline
(2.224×)** with identical detection outputs. Local optimizations alone reduce capacity;
overlapping frames recovers and increases it. Read the [v4 results report](docs/analysis/v4-t4-20261030.md)
and browse the [original evidence](results/validation-v4-t4-20261030/README.md).
The saved run is a pilot; the three-session confirmation requirement remains open.

## Hypothesis

At 256 × 256 bins and 20 Hz per input stream, the optimized pipeline will support at
least **1.5×** the baseline stream count under a **10 ms** deadline, with identical detections.
A passing load requires completed-frame p95 latency ≤ 10 ms and a deadline miss rate
≤ 1%, including dropped and failed frames. These are experimental budgets.

| Question | Experiment | Primary evidence |
|---|---|---|
| Does block shape improve direct reads? | H1: equal 256-thread blocks | GPU detection time |
| When does local-sum reuse repay its cost? | H2: Direct / Shared / SAT64 | Total preparation and detection time |
| When does a shorter output repay compaction? | H3: controlled flag density | Time until the host list is ready |
| Does overlapping frames increase capacity? | H4: one / two streams | Capacity, latency, deadline misses |

See the [calculation contract](docs/design.md), [hypotheses](docs/preregistration.md),
and [measurement protocol](docs/measurement.md).

## Reproduce the reference experiment

Requirements: CMake ≥ 3.24, Ninja, a C++17 compiler, and Python ≥ 3.10. The CPU checks
have no third-party Python or C++ dependency.

```bash
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
python3 tools/smoke.py --out results/cpu-smoke-001
```

Use a new output directory for each run. The smoke checks every training sum and flag
against an independent Python summed-area implementation and records input, binary,
configuration, and output hashes. It produces no performance measurements.

For a CUDA toolkit and a compatible GPU:

```bash
cmake --preset cuda-release
cmake --build --preset cuda-release
ctest --preset cuda-release
```

CUDA configuration fails if the toolkit is unavailable. The Direct test compares sums,
flags, and ordered lists with the CPU reference. Its synchronous allocation and copy
wrapper is a correctness harness; it is not the pinned, preallocated B0 timing pipeline.

### Run in Google Colab

Download the [notebook](notebooks/radar_stream_benchmark.ipynb), upload that single
file to [Google Colab](https://colab.research.google.com/), connect a runtime, and
choose **Runtime → Run all**. No local repository, input dataset, credentials, or
Drive mount is needed. The notebook embeds a verified source snapshot at commit
`330322d523353daf598de4af8b3f8ffd773e5b43`, verifies its checksum and commit, prepares
build tools, compiles, runs tests, and validates a generated scene. Repository access
is unnecessary; internet is only needed to install missing build tools.

`CUDA_MODE="auto"` uses CPU validation without a GPU and adds CUDA Direct checks
when a GPU and toolkit are available. Request a GPU through **Runtime → Change
runtime type**. `CUDA_MODE="cuda"` requires CUDA; compilation or correctness failures
stop the run. `CUDA_MODE="cpu"` explicitly selects CPU checks. This historical v1 notebook runs correctness only. Use the [v2 notebook](notebooks/radar_stream_validation_v2.ipynb)
for the current implementation and optional functional/pilot experiments.

For inline figures at each available stage, use the [v3 notebook](notebooks/radar_stream_validation_v3.ipynb).
It preserves v2's experiment source and settings, displays results in notebook cells,
and includes PNG/SVG figures and plotted data in the final evidence ZIP, without
generating a report. See [v3 visualization coverage](docs/visualization-v3.md).

Each execution creates an isolated workspace and offers a ZIP download containing
source, exact input/configuration, outputs, environment, build/test logs, and hashes.
Save the ZIP before ending the runtime. The embedded snapshot includes committed files
only. The notebook pins experiment source separately from the notebook revision, so later repository changes cannot silently change the
experiment. See the [reproduction protocol](docs/reproduction.md) for the evidence
layout, local execution, and limitations.

### Close the experiment (v4)

The [v4 notebook](notebooks/radar_stream_validation_v4.ipynb) runs the whole design from
one file: pilot, reviewed freeze, three independent confirmation sessions on the same GPU
model, verdicts, audit, figures and final evidence. Run all once per runtime; a ledger in
Google Drive picks the next stage. See the [v4 guide](docs/validation-v4.md). V1–v3
notebooks carry their own source and their evidence is unchanged.

## V4 results: from correct detections to higher capacity

**Tesla T4 · 256 × 256 power maps · 20 Hz per input stream · 10 ms deadline.**
A passing load must also keep misses, drops and failures within 1% of all scheduled frames.
The [v4 report](docs/analysis/v4-t4-20261030.md) follows the complete chain of comparisons.

### 1. Preserve the detection contract

![V4 correctness: zero mismatches by case and implementation, with positive candidate coverage](results/validation-v4-t4-20261030/figures/s02-correctness.png)

All **3,700 correctness rows** have zero sum, flag and ordered-list mismatches.
This establishes implementation agreement before comparing performance.

### 2. Find where reuse pays for itself

![V4 local-sum cost at 256 squared and 512 squared across outer radii](results/validation-v4-t4-20261030/figures/fig06_local_sum.png)

At 512² and radius 18, SAT64 reduces full preparation-plus-detection time by **62.38%**
in the paired comparison. Small radii favor Direct or Shared: reuse has an application boundary.
The report also covers block shape and candidate-return density.

### 3. Check the whole pipeline

![V4 capacity by optimization stage: 304, 301, 295, 255, then 676 streams](results/validation-v4-t4-20261030/figures/fig10_ablation.png)

B0→B1→B2→B3 capacity falls **304→301→295→255** despite local timing gains.
B4 adds four streams and reaches **676**. Faster isolated operations do not guarantee higher capacity.

![V4 one-stream and two-stream GPU timelines with transfer, detection and return stages](results/validation-v4-t4-20261030/figures/fig08_overlap.png)

With the algorithm and output path fixed, two streams support **648 versus 255 (2.541×)**.
The timelines show concurrency; their overlap fraction is a different metric from capacity or latency.

### 4. Locate the real-time boundary

![V4 completed-frame p95 and all-scheduled miss rate versus input stream count](results/validation-v4-t4-20261030/figures/fig09_capacity.png)

At 676 streams, B4's three repeats have p95 **0.6524–0.7002 ms** and miss rates
**0.7182–0.9283%**. At 677, one repeat exceeds the miss limit at **1.1337%**.
The all-scheduled miss criterion sets this observed boundary even while completed-frame p95 stays below 10 ms.

H1–H4 meet their session-level criteria, and the measured B4/B0 ratio exceeds the numerical
1.5× target. The main hypothesis still requires three independent same-model confirmation sessions.
The scope is synthetic prepared power maps; sensor capture, FFT, tracking and control are outside the measured boundary.

### Evidence and earlier validation

- [V4 original figures, tables and verification](results/validation-v4-t4-20261030/README.md): 35 PNG, 35 SVG and 10 supplied PDF files, preserved without regeneration.
- [V4 English analysis](docs/analysis/v4-t4-20261030.md): conditions, paired statistics, regressions and hypothesis verdicts.
- [V3 T4 validation](docs/analysis/v3-t4-20261030.md): correctness and visualization evidence preceding the performance run.
- [Earlier Colab analysis](docs/analysis/colab-20261030.md) and [experiment records](docs/results.md).
