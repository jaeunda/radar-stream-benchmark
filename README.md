# Radar Stream Benchmark

**How many radar streams can a GPU process before detections miss their deadline?**

A CUDA C++ benchmark for 2D CA-CFAR detection: prepared radar power maps go in,
ordered candidate lists come back to the host. It compares memory reuse, candidate
compaction and overlapping frames while preserving identical detection outputs.

## Main result — 2.224× stream capacity on Tesla T4

The **v4 experiment supports 676 streams versus 304 for the baseline**, using
256 × 256 maps at 20 Hz per stream. Both configurations must meet a **10 ms p95
latency limit** and **≤1% misses across all scheduled frames**, including drops and failures.

[![V4 Tesla T4: measured radar detections and 2.224× stream capacity, from 304 to 676 streams](docs/assets/results/v4-t4-hero.svg)](docs/analysis/v4-t4-20261030.md)

Local timing improvements alone did not increase capacity; the final four-stream
configuration did. All 3,700 correctness rows had zero sum, flag or ordered-list mismatches.
These are pilot measurements; the three-session confirmation remains open.

**[Read the v4 report →](docs/analysis/v4-t4-20261030.md)** ·
[Original figures and evidence](results/validation-v4-t4-20261030/README.md)

## Run it

Start with the **[v4 Colab notebook](notebooks/radar_stream_validation_v4.ipynb)**
and [execution guide](docs/validation-v4.md), or run the local CPU reference checks:

```bash
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

Requires CMake ≥3.24, Ninja, a C++17 compiler and Python ≥3.10.
For CUDA builds and evidence collection, see the [reproduction guide](docs/reproduction.md).

## Reports and design

| Version | Focus | Details |
|---|---|---|
| V4 | GPU performance, optimization tradeoffs and real-time capacity | [Results report](docs/analysis/v4-t4-20261030.md) · [Korean summary (PDF)](docs/analysis/v4-t4-20261030-report-ko.pdf) |
| V3 | T4 correctness and visualization validation | [Validation report](docs/analysis/v3-t4-20261030.md) |
| V2 | Expanded CUDA paths and positive correctness coverage | [Implementation and validation](docs/validation-v2.md) |
| V1 | Initial reference checks and test-coverage findings | [Colab analysis](docs/analysis/colab-20261030.md) |

[Calculation contract](docs/design.md) · [Hypotheses](docs/preregistration.md) ·
[Measurement protocol](docs/measurement.md) · [Repository map](docs/repository.md)

The measured boundary uses synthetic prepared power maps; sensor capture, FFT,
tracking and vehicle control are outside its scope.
