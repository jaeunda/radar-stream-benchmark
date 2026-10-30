# V2 implementation and experiment status

Historical record. V4 replaced the runners named here (`tools/experiments.py`,
`tools/report_v2.py` and others) and the [v4 guide](validation-v4.md) is current. They
remain in Git history; the v2 notebook embeds its own copies and still runs.
`tools/functional.py`, `tools/analyze_functional.py` and `tools/summarize_trials.py` stay
because `tools/visualize_v3.py` imports them.

V2 retains the original full design scope: Direct/Shared/SAT64, two candidate
return paths, Stream 1/2, E1–E7, frozen B0–B4 comparisons, capacity boundaries,
three independent sessions on the same GPU model, raw evidence, plots and a
10-slide presentation. **Experiment preparation and collected evidence are separate
statuses. The implementation and execution workflow are prepared for the user to
run in their GPU environment. Device checks and measurements happen during that
run; their absence locally does not mean the preparation task is incomplete.**

## First run to bring back

Upload only `notebooks/radar_stream_validation_v2.ipynb` to the GPU environment.
In its settings cell use:

```python
CUDA_MODE = "cuda"
RUN_FUNCTIONAL = True
RUN_PILOT = True
CONFIRM_PLAN = None
RUN_REPORT = True
SESSION_ID = "v2-pilot-01"
DOWNLOAD_RESULTS = True
```

Run all cells and save `radar-stream-validation-v2-evidence.zip`. Bring back this
ZIP for the next analysis. It contains E0 validation, E1/E2 functional inputs and
statistics, E3–E5 raw rounds, E6/E7 pilot replay/capacity records, selected B0–B4,
`pilot/confirm-plan.json`, plots, sources, environment and checksums. The full pilot
can take several hours and produces a large ZIP (functional inputs alone are
about 1.8 GiB before compression). Keep the runtime connected through export.

`v2_setup_complete` records preparation readiness. The legacy `v2_complete`
field refers to the entire measured study, including future confirmation and
analysis; it is not the setup-completion flag.

The default switches run correctness only. That ZIP is useful for initial GPU
validation but does not contain the performance pilot. Confirmation is a later
step: after reviewing the pilot ZIP, reuse its frozen plan on the same GPU model
in independent sessions. One pilot ZIP is enough to return for the next review;
three sessions do not need to be collected before bringing it back.

If a cell fails, save the executed notebook with its outputs and the printed
workspace's `artifacts/notebook.log`, plus any existing `artifacts/pilot/` results.
A failed run deliberately does not produce a passed evidence ZIP.

## Implemented paths

- Direct supports configurable block shape. Shared uses cooperative uint32 halo
  loading, a barrier before border exit, and padding 0/1.
- SAT64 uses padded Blelloch row scans, tiled transpose, a second row scan and
  transposed rectangle queries. The measured detection interval includes all steps.
- Full Flag performs CPU ordered-list assembly. Compact widens flags to uint32,
  runs a hierarchical Blelloch exclusive scan, scatters in stable order, copies count, waits for Host
  observation and then copies exactly count indices. No silent candidate cap.
- Each Pipeline owns pinned Host buffers, device storage, scan scratch, events
  and a non-default stream. Storage is allocated before measurement. Submission
  is rejected until the previous result is consumed. Diagnostic sum/flag copies
  are excluded from performance mode.
- The C++ replay producer uses immutable scheduled arrivals at 20Hz per stream,
  a separate eight-frame queue and oldest-waiting drop policy. Frame logs include
  scheduled/enqueued/dequeued/Host-ready times, slots, status and deadline misses.
  It drains each cohort and records watchdog failures after one second.

`test_pipeline` checks all algorithms, returns, three block shapes and padding
against independent CPU sums, flags and ordered lists, including maximum SAT
values, partial tiles and two simultaneously owned slots. Four adjacent invalid
bright CUT fixtures supplement the existing nine constructed cases.

## Reproduce

```bash
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
python3 tools/make_validation_v2_notebook.py
python3 tools/run_notebook.py --notebook notebooks/radar_stream_validation_v2.ipynb --cuda-mode cpu
```

GPU machine:

```bash
cmake --preset cuda-release
cmake --build --preset cuda-release
ctest --preset cuda-release
python3 tools/experiments.py --plan configs/v2-pilot.json \
  --binary build/cuda/radar_experiment --out results/my-pilot --session my-session
```

The standalone v2 notebook restores the immutable v1 base and overlays the public
files explicitly allowlisted by its generator. It regenerates its own notebook,
checks overlay contents against the source, and exports the complete source
inventory, checksums, CTest logs, and separate executable hashes. CI executes both
v1 and v2 notebooks, compiles the CUDA targets without a device and tests reporting
with plotting dependencies. Existing v1 evidence remains a historical result.

Set `CUDA_MODE="cuda"` in Colab to require a GPU. Optional `RUN_FUNCTIONAL=True`
runs E1/E2; `RUN_PILOT=True` runs E3/E4, padding and actual-scene candidate-return
comparisons, pilot selection and capacity sweeps. Full pilot execution can take hours.
Set `CONFIRM_PLAN` to the exported `confirm-plan.json` to reuse the frozen choices
in each independent confirmation session. The defaults run correctness only. Such a ZIP retains
`performance_valid=false`; experiment subdirectories carry their own manifests.
An experiment failure blocks the successful notebook export.

## Functional experiments

```bash
python3 tools/functional.py --binary build/cpu/radar_bench --out results/functional
```

E1 uses independent 200-frame noise cohorts for four training widths and two Pfa
values. E2 uses 200 independent complex-noise frames for each SNR 0,5,…,25dB.
Continuous floating integral sums are separate from the C++ integer direct
implementation. Raw continuous float64 and quantized uint16 inputs, per-frame
rates, disagreements, exact-bin Pd, clipping and input hashes are retained.
Confidence intervals resample independent frames, not neighboring CUTs. This is
CPU functional evidence and says nothing about CUDA speed. When functional
experiments run with CUDA selected, the notebook also compares every saved frame
on all three algorithms and both return paths. Existing CPU functional evidence
can be checked without regenerating its inputs:

```bash
python3 tools/validate_functional_cuda.py --functional results/functional \
  --binary build/cuda/radar_experiment --out results/functional-cuda
```

## Remaining gates and limitations

This workspace has no visible NVIDIA GPU. A temporary NVIDIA CUDA 13.0.88
toolchain compiled and linked all CUDA targets for architecture 75 successfully.
The device probe failed with `CUDA driver version is insufficient for CUDA runtime
version`; device execution has not passed. CI also compiles CUDA without a device. A GPU build and passing `cuda_direct` and
`cuda_pipeline` suites are mandatory before interpreting timings.

The experiment runner randomizes configuration order per round, cycles immutable
banks, prevalidates each configuration and stores separate raw round/trial files.
E5 includes artificial densities 0, 0.0001, 0.001, 0.01, 0.05, 0.25 and 1 with random
and clustered layouts. Flags outside the valid region remain zero; requested
densities above the available CUT count saturate and report the actual density. Output-only measurements exclude initial flag upload and
retain count observation plus variable-length D2H and Host list construction.

Pilot selection compares the same three shape choices for each algorithm, then
chooses a return path. Capacity trials compare B0–B4 and Stream 1/2, execute a dummy
consumer issuer audit at each load, repeat coarse points, refine the observed
pass/fail interval and repeat adjacent boundaries. The pilot exports a frozen
confirmation plan. Confirmation preserves selections and requires 30 paired
rounds, 60-second cohorts and three boundary repeats. Pilot calibration chooses calls per configuration for a 15ms measured interval
and freezes those counts. Confirmation rejects intervals shorter than 10ms.
Host E2E samples stop before event-duration metadata is queried.
Each frame retains Host packing, submission and count-observation timestamps.

`tools/summarize_trials.py` recomputes completed-frame p95/p99, all-scheduled-frame
miss rates, per-sensor fairness and replay issuance delay. Capacity summaries
require repeated trials and distinguish an unconfirmed adjacent boundary from an
observed upper-load lower bound. No capacity ratio may be inferred from two
censored upper-load passes.

After collecting evidence, install `python/requirements.txt` and run:

```bash
python3 tools/report_v2.py --functional results/functional \
  --sessions results/session1 results/session2 results/session3 --out results/report
```

This generates figures with source-hash metadata, paired-round confidence
intervals, per-session verdicts and a ten-page HTML evidence presentation. Omit
`--sessions` to produce functional figures while keeping GPU findings explicitly
pending. Three unique confirmation sessions must have the same model and frozen
plan. Frame-bootstrap Pd intervals collapse at all-zero/all-one observations;
those intervals are empirical resampling results, not proof of population Pd=0/1.

**Still required:** validate the compiled CUDA implementation on an actual
GPU; execute and inspect the full pilot and confirmation workflows; obtain three
same-model sessions; review their performance plots, bottleneck diagnosis and
presentation. The performance orchestration and report paths have not been tested
against real CUDA evidence here. Separate timeline runs record H2D, detection and return intervals on a shared GPU
event clock. Their plots keep the Host steady clock in a separate panel. Kernel
registers, shared memory, occupancy estimates and per-slot memory are recorded;
these are resource counts, not measured DRAM traffic or bank-conflict evidence. Local CPU success cannot close these gates.
