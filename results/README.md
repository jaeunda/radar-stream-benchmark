# Result evidence

## Attached validation evidence

- [V4 CUDA performance pilot, Tesla T4, 2026-10-30](validation-v4-t4-20261030/README.md): original visual artifacts, measured timings, capacity and session-level verdicts; confirmation remains open.

- [V3 Tesla T4, 2026-10-30](validation-v3-t4-20261030/README.md): original ZIP,
  six PNG/SVG figure sets with plotted data, source metadata and a reproducible
  verification record. Correctness and visualization validation; no performance measurements.
- [V2 Tesla T4, 2026-10-30](validation-v2-t4-20261030/README.md): original ZIP,
  checksum, reproducible validity checker and passed validity record. Correctness
  validation only; no result analysis or performance claims.

Use one new directory per run. Raw working outputs are local by default. Publish
selected, reviewed evidence together with its configuration and provenance when a
research result is ready; write its interpretation in `docs/results.md`.

The current smoke runner emits `scene.bin`, `config.json`, `reference.csv`,
`candidates.json`, and `manifest.json`. Its `performance_valid` field is false.
A failed check returns nonzero and does not produce a passed manifest.

A v4 campaign adds paired rounds, stage intervals, per-frame cohorts, capacity boundaries,
statistical summaries, figures and `closure.json`. A single pilot dataset is now attached; the three-session confirmation campaign remains open.
