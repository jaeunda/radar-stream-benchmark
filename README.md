# radar-stream-benchmark

**How many radar streams can one GPU process before detections miss their deadline?** A CUDA C++ benchmark for
2D CA-CFAR detection: prepared radar power maps go in, ordered candidate lists come back to the host. It measures
which GPU optimizations raise the number of real-time streams while every detection stays identical.

[![CI](https://github.com/jaeunda/radar-stream-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/jaeunda/radar-stream-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![C++](https://img.shields.io/badge/C%2B%2B-17-00599C)
![CUDA](https://img.shields.io/badge/CUDA-C%2B%2B%20kernels-76B900)
![Status](https://img.shields.io/badge/v4-pilot%20measured-yellow)
[![Open the v4 notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jaeunda/radar-stream-benchmark/blob/main/notebooks/radar_stream_validation_v4.ipynb)

<p align="center"><img src="docs/assets/diagrams/pipeline.png" width="100%" alt="Pipeline: a power map goes through one of three local-sum methods to identical flags, then one of two return paths to the ordered host list"></p>

## Why

CA-CFAR marks a radar cell as a candidate when it is stronger than the average of its neighbours. The same test
runs on every cell, so it maps naturally to a GPU. But a faster kernel is not the same as a system that keeps up
with more input: transfers, waiting for results, and queueing also take time.

This project therefore measures **capacity**, the largest number of 20 Hz streams that still meets the deadline.
Latency runs from a frame's scheduled arrival until its candidate list is usable on the host, and dropped frames
count as misses.

<p align="center"><img src="docs/assets/diagrams/measurement_boundary.png" width="85%" alt="Measured boundary: scheduled arrival, waiting queue, host dispatch, GPU and transfers, host list ready; a load passes at p95 ≤ 10 ms and miss rate ≤ 1%"></p>

The exact detection rule is in the [calculation contract](docs/design.md), and the timing rules are in the
[measurement protocol](docs/measurement.md).

## Latest result — v4 on a Tesla T4

<p align="center"><a href="docs/analysis/v4-t4-20261030.md"><img src="docs/assets/results/v4-t4-hero.svg" width="100%" alt="V4 Tesla T4: measured radar detections and 2.224× stream capacity, from 304 to 676 streams"></a></p>

With 256 × 256 maps, the optimized pipeline sustains **676 streams against 304 for the baseline (2.224×)**. All 3,700
correctness rows match the reference. This is **one pilot session**: the planned confirmation in three sessions has
not been run, so the main hypothesis is still pending.

### Faster steps did not add up to more streams

<p align="center">
  <img src="results/validation-v4-t4-20261030/figures/fig10_ablation.png" width="54%" alt="Recorded capacity by configuration: B0 304, B1 301, B2 295, B3 255, B4 676 streams">
  <img src="results/validation-v4-t4-20261030/figures/fig09_capacity.png" width="42%" alt="Completed-frame p95 and miss rate against input streams for B0 and B4, with the 10 ms and 1% limits">
</p>

| Configuration | Added change | Streams | Effect measured on its own |
|---|---|---:|---|
| B0 | Baseline: direct sums, full flag return | 304 | — |
| B1 | 32 × 8 thread block instead of 16 × 16 | 301 | 19.78% less detection time |
| B2 | Shared-memory tile for the local sum | 295 | About 3% less detection time than direct sums |
| B3 | Candidate list compacted on the GPU | 255* | 16.38% less time to the host list, at 0.1% density |
| **B4** | **Four CUDA streams, so frames overlap** | **676** | Frames overlap for 50.3% of GPU busy time |

- **Overlap made the difference.** B1–B3 shortened or preserved the time per frame but did not raise recorded capacity.
- **Dropped frames set the limit, not latency.** Across all 154 capacity trials, every miss was a frame dropped from
  the full queue, and p95 never exceeded 1.56 ms.
- **\* B3's 255 is uncertain.** It rests on one failed repeat, and no load between 257 and 511 was tested. The 304 and
  676 results do not depend on it.

### The best method depends on the workload

<p align="center">
  <img src="results/validation-v4-t4-20261030/figures/fig06_local_sum.png" width="49%" alt="Detection time against window radius for direct, shared and summed-area-table methods, on 256² and 512² maps">
  <img src="results/validation-v4-t4-20261030/figures/fig07_compaction.png" width="49%" alt="Time to the host list and returned bytes against candidate density, for full flags and GPU compaction">
</p>

- **Left:** a summed-area table (SAT64) has a nearly fixed cost. On 512² maps it takes 62.38% less time than direct
  sums at radius 18, but about 5× as long at radius 3.
- **Right:** at 0.1% density, compaction cuts returned data from 65,536 to 268 bytes, while the time saved is far smaller.

Confidence intervals, all figures, and the remaining work are in the **[full v4 report](docs/analysis/v4-t4-20261030.md)**.
A [Korean summary (PDF)](docs/analysis/v4-t4-20261030-report-ko.pdf) is also available.

## Versions

| Version | Question | Status | Document |
|---|---|---|---|
| V1 | Does the CPU reference reproduce, and what do the tests miss? | Done | [Colab analysis](docs/analysis/colab-20261030.md) |
| V2 | Do the expanded tests cover real detections? | Done | [Functional analysis](docs/analysis/v2-functional-20261030.md) |
| V3 | Do the CUDA paths pass on a real T4? | Done | [Validation report](docs/analysis/v3-t4-20261030.md) |
| **V4** | Which optimizations raise real-time capacity? | Pilot done, confirmation pending | [Results](docs/analysis/v4-t4-20261030.md) · [Hypotheses](docs/preregistration.md) |

## Repository layout

```text
src/, include/rsb/   CPU reference, CUDA kernels, pipeline and scheduled replay
tests/, configs/     correctness and contract checks, experiment profiles
tools/, python/      campaign orchestration, statistics, audits and figures
notebooks/           standalone v1–v4 notebooks; v4 is current
docs/                design, protocol, reports and earlier versions
results/             published evidence for each run
```

See the [repository map](docs/repository.md) for maintenance rules and the [evidence index](results/README.md) for
published data.

## Quick start

**GPU experiment (Colab).** Open the [v4 notebook](notebooks/radar_stream_validation_v4.ipynb), select a **T4 GPU**
runtime, and follow the [execution guide](docs/validation-v4.md).

**CPU reference checks.** Needs CMake ≥ 3.24, Ninja, a C++17 compiler and Python ≥ 3.10; no GPU is required:

```bash
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

Local CUDA builds and evidence collection are described in the [reproduction guide](docs/reproduction.md).

## Scope and license

The inputs are synthetic, prepared power maps. Sensor capture, FFT, tracking and vehicle control are outside the
measured boundary.

Code and documentation are released under the [MIT License](LICENSE). Dependencies are listed in
[THIRD_PARTY.md](THIRD_PARTY.md).
