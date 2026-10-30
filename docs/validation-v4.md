# V4: closing the experiment from one notebook

V4 is the complete execution setup for the initial design. It holds no results. Every
performance number comes from a person running it on a GPU.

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
| Final figures, requirement audit and deck absent | fig01–fig10, `requirements-audit.json`, ten-slide deck, `closure.json` |

V4 is a separate tree because the v2 test suite pins source bytes. Editing those files
would invalidate saved v2/v3 evidence. The notebook embeds `v4/` as a checksummed archive,
so a run needs no repository access. Its identity is the source tree hash, not a commit.

## Gates

- CTest with device suites, then E0, must pass in every runtime before any measurement.
- Each timed configuration is gated on every bank frame before timing and rechecked after.
- Exit codes 2, 3, 4 and 5 stop the notebook; stdout is never parsed for success.
- The pilot writes a candidate only. Confirmation needs the pasted hash, the same source
  tree, the same GPU model and identical bank bytes.
- Pilot rules are fixed in `v4/tools/selection.py` and cannot change after confirmation starts.

## Closure

`closure.json` reports `closed` only when all three sessions finished on one GPU model in
distinct runtimes, the audits pass, and no required row of `requirements-audit.json` is
`incomplete`. Whether the 1.5× target is met does not affect closure. Rows use
`implemented`, `checked`, `measured`, `incomplete`, `optional_not_performed` or
`owner_decision`.

Optional items not performed: CUB comparison, CARRADA, Nsight traces, pageable Host
buffers, FP32 SAT error. The design allows each to be omitted, and the ledger names them.
The repository still has no `LICENSE`; that choice belongs to the owner.

## Design deviations

- The original CLI sketch is served by `radar_experiment` modes and `v4/tools/`.
- Functional runs keep eight frames per condition plus every frame's hash, seed and counts.
  All 200 frames per condition still run on every path. This keeps state to hundreds of MiB
  rather than gigabytes.
- E1/E2 and E8 run in the pilot and `confirm-1`, not in all three sessions: they do not
  depend on session timing variation.
- Colab machines have few CPU cores, so the Host replay may limit capacity. Trials record
  this as `host_replay_limited` and it must be reported as a system limit.

## Verify without a GPU

```bash
cmake -S v4 -B build/v4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DRSB_FIXTURE_BACKEND=ON
cmake --build build/v4 && ctest --test-dir build/v4
python3 v4/tools/make_notebook.py
python3 v4/tools/rehearse.py
```

`rehearse.py` executes the notebook's cells through a full campaign on a CPU fixture. The
fixture's service times are constants, its closure can only report `rehearsal`, and its
state refuses to mix with a CUDA campaign. It proves the flow, not the GPU code. The
CUDA backend compiles in CI but has not run on a device in this repository.
