# Radar Stream Benchmark

**How many radar power-map streams can a GPU process before detection results miss their deadline?**

This experiment compares CUDA memory reuse, candidate compaction, and frame overlap for
2D CA-CFAR detection. Every configuration must return the same ordered candidate list.
The input is a prepared linear power map; the output is a candidate list available on the host.

[![Detection pipeline: three local-sum algorithms produce identical flags; two return paths produce the same ordered host list.](docs/assets/diagrams/pipeline.png)](docs/assets/diagrams/pipeline.svg)

V2 adds Direct/Shared Tile/SAT64, stable candidate compaction, preallocated pinned
stream slots, replay and experiment runners. CPU checks pass and all CUDA targets compile/link with CUDA 13.0.88; the new
paths passed the recorded T4 CTest suites in the [v3 analysis](docs/analysis/v3-t4-20261030.md). Full v2 completion also requires
the remaining experiments and three same-model GPU sessions. See [v2 status](docs/validation-v2.md).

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

## Results

The [2026-10-30 Tesla T4 pilot](docs/analysis/cuda-pilot-20261030.md) measures a capacity increase from **304 to 676 streams (2.224×)**. H1–H4 meet their pilot criteria; three independent confirmation sessions remain outstanding. [Original figures and evidence](results/cuda-20261030/README.md) are attached. Intermediate stages reduce capacity, so the report distinguishes local timing improvements from sustained throughput.
[Analysis of the saved 2026-10-30 Colab run](docs/analysis/colab-20261030.md) confirms
zero CPU scene mismatches and identifies missing positive coverage in the original
CUDA tests. [V2 implementation and experiments](docs/validation-v2.md) repairs that gap and
provides a [separate standalone notebook](notebooks/radar_stream_validation_v2.ipynb).
The [v3 T4 analysis](docs/analysis/v3-t4-20261030.md) records 8/8 CTest passes, independently verifies the CPU smoke output, and includes all six figure sets with a comparison against the initial design. Functional CUDA replay and GPU performance experiments remain outstanding.
[Experiment records](docs/results.md) distinguish correctness evidence from performance
results. Figures will be generated from measured files, accompanied by source hashes,
sample counts, units, and GPU/session identifiers.

The scope is synthetic power maps and a fixed CA-CFAR contract. Physical sensor capture,
FFT, tracking, and vehicle control are outside the measured boundary.
