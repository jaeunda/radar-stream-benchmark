# V4: closing the experiment from one notebook

V4 provides the execution workflow for the initial design. The [saved Tesla T4 pilot](analysis/v4-t4-20261030.md) now supplies GPU performance evidence; the three-session confirmation remains open. This page explains how to run the workflow.

## Run it

1. Upload `notebooks/radar_stream_validation_v4.ipynb` to Colab and select a GPU runtime.
2. **Run all.** Allow Google Drive access. This runs tests, E0, smoke, the E1–E8 pilot and
   the rule-based selection, then prints a freeze candidate and its hash.
3. Review `pilot-review.json`, or bring the pilot ZIP for analysis. Paste the hash into
   `APPROVE_FREEZE`.
4. **Disconnect and delete the runtime**, reconnect to a GPU, **Run all**. Repeat until
   `confirm-3` finishes. Each pass runs the next session and closes automatically at the end.
5. Keep `radar-stream-final-evidence.zip`.

Expect about 1–1.5 hours for the pilot and 2–3 hours for each confirmation session.
If a runtime dies, Run all again. Finished suites are reused from Drive; the partial suite
is discarded and repeated. If another GPU model is assigned, the notebook stops rather than
pooling it. Reconnect until the frozen model appears.

## What v4 adds to v3

| Gap | V4 |
|---|---|
| Three sessions could not be linked | Durable ledger chooses the next stage; each session must use a runtime no other session used |
| One process per round made a confirmation session exceed a Colab runtime | One preallocated process per suite; a paired round takes seconds, with shuffled order |
| Every load ran on every stage | Stage-wise search: coarse ascent, bisection, three repeats at the boundary; identical stages are aliases, not reruns |
| Timeline fixed at M=4, where frames cannot overlap | Timelines near capacity and under burst, with a measured overlap fraction |
| Watchdog left a slot owned and aborted the run | Slots settle after the watchdog; the trial records failed frames |
| Stream 4, burst and batch absent | Implemented, including partial batches and the 1 ms collection limit |
| SAT stage split, count round-trip share and ns per valid CUT absent | Recorded |
| H2 had one combined verdict | Ratio trend and large-radius gain are judged separately |
| Near-target and step-background scenes absent | Added, with training and guard cases apart |
| SAT32-mod absent | Measured beside SAT64, including 1024² wraparound in E0 |
| No per-case E0 table | `correctness.csv` covers every case, path, shape, padding and batch; a failing input is kept |
| Few figures for a full run | Figures beside every suite: inputs, E0 matrix, Host supply, Pfa by radius, quantization, target scenes, background step, condition maps, device agreement, block detail, local-sum grid, path ratios, SAT stages, padding, return grid, Compact stages, selection matrix, capacity curves, load response, boundary detail, timelines, burst, batch, GPU telemetry, verdicts |
| Final figures, requirement audit and deck absent | fig01–fig10, `requirements-audit.json`, ten-slide deck, `closure.json` |

V4 is the current implementation in the normal source layout. The v1–v3 notebooks carry
their own source and still run unchanged; the `verify.py` checkers of v2 and v3 read
overlay files from the commit that recorded them. The v2 Python runners were replaced and
remain in Git history. The notebook embeds the experiment files as a checksummed archive,
so a run needs no repository access. Its identity is the source tree hash, not a commit.

## Where the work happens

| Language | Responsibility | Files |
|---|---|---|
| CUDA C++ | Detection, scan, compaction, streams, events | `src/cuda/` |
| C++ | Input generation, CPU reference, functional counts, E0, paired timing, scheduled replay, cohort summaries, capacity search | `src/`, `include/rsb/` |
| Python | Stage ledger, pilot selection and freeze, bootstrap statistics, audit, figures, deck, notebook | `tools/` |

C++ runs through `radar_bench env|generate|validate|function|bench|replay|replay-check|capacity`.
Python also rechecks C++ independently: NumPy recomputes retained functional frames, and
the audit recomputes each replay summary and capacity status from raw cohorts.

## Gates

- CTest with device suites, then E0, must pass in every runtime before any measurement.
- Each timed configuration is gated on every bank frame before timing and rechecked after.
- Exit codes 2, 3, 4 and 5 stop the notebook; stdout is never parsed for success.
- The pilot writes a candidate only. Confirmation needs the pasted hash, the same source
  tree, the same GPU model and identical bank bytes.
- Pilot rules are fixed in `tools/selection.py` and cannot change after confirmation starts.

## Closure

`closure.json` reports `closed` only when all three sessions finished on one GPU model in
distinct runtimes, the audits pass, and no required row of `requirements-audit.json` is
`incomplete`. Whether the 1.5× target is met does not affect closure. Rows use
`implemented`, `checked`, `measured`, `incomplete` or `optional_not_performed`.

Optional items not performed: CUB comparison, CARRADA, Nsight traces, pageable Host
buffers, FP32 SAT error. The design allows each to be omitted, and the ledger names them.
The code is MIT licensed; see `LICENSE`.

## Design deviations

- B0–B4 are `capacity` runs and a trace is `replay --mode timeline`, not separate commands.
- Functional runs keep eight frames per condition plus every frame's FNV-1a hash, seed and counts.
  All 200 frames per condition still run on every path. This keeps state to hundreds of MiB
  rather than gigabytes.
- E1/E2 and E8 run in the pilot and `confirm-1`, not in all three sessions: they do not
  depend on session timing variation.
- Colab machines have few CPU cores, so the Host replay may limit capacity. Trials record
  this as `host_replay_limited` and it must be reported as a system limit.

## Verify without a GPU

```bash
cmake --preset fixture-release
cmake --build --preset fixture-release
ctest --preset fixture-release
python3 tools/make_validation_v4_notebook.py
python3 tools/rehearse.py
```

`rehearse.py` executes the notebook's cells through a full campaign on a CPU fixture. The
fixture's service times are constants, its closure can only report `rehearsal`, and its
state refuses to mix with a CUDA campaign. It proves the flow, not the GPU code. The
CUDA backend compiles in CI; actual device correctness and timings are recorded in the [T4 pilot report](analysis/v4-t4-20261030.md). Local fixture results are never GPU performance evidence.
