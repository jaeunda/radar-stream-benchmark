# Hypotheses and fixed comparisons

Status: initial protocol; confirmation is not frozen. All thresholds below are design
choices, not measured outcomes. V4 writes a frozen confirmation plan only after the pilot,
and confirmation starts only when a person approves that plan's hash.

[![H1 through H4 connect block shape, sum reuse, compaction, and overlap to the main stream capacity hypothesis.](assets/diagrams/hypothesis_chain.png)](assets/diagrams/hypothesis_chain.svg)

| ID | Prediction | Primary point | Criterion |
|---|---|---|---|
| H-main | Optimized capacity exceeds B0 | 256², 20 Hz, 10 ms, staggered arrival | M* ratio ≥ 1.5 in three sessions of the same GPU model |
| H1 | 32 × 8 improves on 16 × 16 | Direct, 256², r = 6 | Time reduction ≥ 10%; paired 95% interval above zero |
| H2 trend | SAT64/Direct ratio falls as radius grows | 512², ratios at r = 3 and 18 | Paired interval of the ratio change below zero |
| H2 gain | SAT64 is faster at large radius | 512², r = 18 | Total SAT64 time reduction ≥ 10%; paired interval above zero |
| H3 | Sparse GPU compaction repays its overhead | 256², 0.1% whole-map density | Host-list return time reduction ≥ 10%; paired interval above zero |
| H4 | Two streams increase capacity | Same algorithm and output, batch = 1 | M*(2)/M*(1) ≥ 1.1 |

H1 also explores 8 × 32 at the same 256 threads. H2 sweeps 128², 256², 512²,
and 1024² with r = 3, 6, 10, 18, holding g = 2. Direct and Shared use the same
block shape within a comparison. Crossovers are observed, never assumed.

H3 requests densities 0, 0.01, 0.1, 1, 5, 25, and 100 percent. Border flags stay zero;
100 percent means all valid CUTs, with actual whole-map density reported. Artificial
flags isolate the return stage and do not change radar Pfa to favor compaction.

Function checks use 200 independent noise frames per Pfa/radius condition and 200
frames per SNR at 0, 5, 10, 15, 20, 25 dB. Report continuous and quantized Pfa,
frame-bootstrap intervals, exact-bin Pd, and clipping separately. The engineering
Pfa tolerance is [0.85, 1.15] times the design value.

Pilot and confirmation use separate seeds and directories. Freeze algorithm choices,
coefficient, bank hashes, primary comparisons, repetitions, and load ceiling before
confirmation. Record every pilot revision with its rationale and config hash. Do not
revise conditions after seeing confirmation outcomes.

An H-main ratio from 1.2 to below 1.5 is partial support. Missing experiments are
incomplete; failed correctness is invalid. Neither is evidence against a hypothesis.
