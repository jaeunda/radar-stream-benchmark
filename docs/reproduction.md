# Reproduction guide

| Goal | Needs | Start with |
|---|---|---|
| Check the detection contract | CPU | [CPU reference checks](#cpu-reference-checks) |
| Exercise the experiment workflow | CPU | [Fixture rehearsal](#fixture-rehearsal) |
| Measure performance | NVIDIA GPU | [GPU measurement](#gpu-measurement) |
| Recheck published evidence | CPU, full Git history | [Published evidence](#published-evidence) |

All builds need CMake ≥ 3.24, Ninja, a C++17 compiler and Python ≥ 3.10. No dataset or
credentials are needed: every input is synthetic and generated locally.

## CPU reference checks

```bash
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
python3 tools/smoke.py --out results/my-smoke
```

The last command writes one noise scene and compares the C++ result with an independent
Python summed-area implementation. These checks establish correctness, not speed.

## Fixture rehearsal

The fixture backend simulates the device on the CPU, so the campaign can run end to end
without a GPU. Its service times are constants and never count as measurements.

```bash
python3 -m venv .venv
.venv/bin/pip install -r python/requirements.txt
cmake --preset fixture-release
cmake --build --preset fixture-release
ctest --preset fixture-release
.venv/bin/python tools/rehearse.py
```

## GPU measurement

The [v4 notebook](../notebooks/radar_stream_validation_v4.ipynb) runs the complete campaign
in Colab and carries its own source. The [v4 execution guide](validation-v4.md) lists the
steps, expected duration and confirmation procedure.

For a local GPU, build with an installed CUDA toolkit and pass the device suites first:

```bash
cmake --preset cuda-release
cmake --build --preset cuda-release
ctest --preset cuda-release
```

The published measurements used a Tesla T4 with CUDA 13.0.88. Other GPU models produce
separate results and must not be pooled with them.

## Published evidence

The v2 and v3 bundles include checkers that recompute the saved scene and verify hashes.
They read files from earlier commits, so use a full clone rather than a shallow one.

```bash
python3 results/validation-v2-t4-20261030/verify.py
python3 results/validation-v3-t4-20261030/verify.py
```

The [v4 evidence](../results/validation-v4-t4-20261030/README.md) publishes summaries, paired
rounds and figures. Its large input banks and per-frame cohorts are not in the repository,
so the published subset cannot rerun the full cohort audit.

Earlier workflows are described in the [history index](history/README.md).
