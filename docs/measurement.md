# Measurement protocol

Latency starts at scheduled arrival and ends when the ordered host list is usable.
Prepared immutable power maps are the input boundary. Host packing, queue residence,
count observation, and CPU list construction are included. Initial data generation
and post-run file writing are excluded.

[![Latency spans scheduled arrival, queue residence, packing, GPU processing and transfers, through host list availability.](assets/diagrams/measurement_boundary.png)](assets/diagrams/measurement_boundary.svg)

For M streams, T = 50 ms and arrival a(m,j) = t0 + jT + mT/M. A simultaneous-arrival
burst is a separate experiment. The queue holds eight waiting frames and drops the
oldest unsubmitted frame when full; active GPU slots are never overwritten.

Every scheduled frame ends as completed, dropped, or failed. Deadline miss rate is
(late completions + drops + failures) / scheduled frames. Completed-frame p95 and p99
exclude drops, so always report the miss rate alongside them. Record per-stream
outcomes, queue lengths, and producer issue delay; a p99 issue delay over 1 ms exposes
a host-supply limitation.

Use a monotonic host clock for scheduled-to-ready latency and CUDA Events for GPU
stages. Their absolute origins cannot be mixed. Overlapping stage durations do not
sum to end-to-end latency. Diagnostic traces are separate from minimally instrumented
capacity trials.

## Repetition and capacity

Use at least three warm-up calls and 30 paired rounds with randomized or alternating
comparison order. Bootstrap paired rounds, not internal repeated kernel calls. Report
median and 95% intervals without unexplained outlier removal. Pfa/Pd bootstrap units
are independent frames, not correlated CUTs.

Each capacity trial follows a three-second warm-up, then a fresh empty queue and a
60-second scheduled cohort. Drain the cohort; a drain exceeding one second is a
watchdog failure. Repeat the passing boundary and next integer load three times;
all three repeats must pass. Inspect the first and last 20 seconds for growing backlog.

A load passes when completed-frame p95 ≤ 10 ms and total miss rate ≤ 1%. M* is the
largest tested passing load. Coarse pilot loads are 1, 2, 4, 8, 16, 32, 64, 128,
256, 512, 1024; refine the boundary and check local monotonicity. If every load passes,
report M* ≥ ceiling. Two censored capacities do not define an exact capacity ratio.

Repeat confirmation in three sessions of the same GPU model. Keep other GPU models
separate. Sustainable capacity refers to this 60-second observation interval.

## Traceability

A performance run must preserve configuration and input bytes/hashes, source identity
including dirty changes, binary hash, compiler flags, GPU/runtime/driver properties,
seeds, correctness evidence, and per-frame/per-round raw records. Unknown metadata
is null, never zero. Smoke outputs are correctness records and cannot support timing
or capacity claims.
