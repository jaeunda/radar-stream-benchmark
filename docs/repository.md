# Repository map and maintenance

The current implementation is v4. Versioned reports and notebook snapshots retain
the history of earlier experiments; they are not alternative current source trees.

| Location | Responsibility | Maintenance rule |
|---|---|---|
| `src/`, `include/rsb/` | CPU reference, CUDA kernels, pipeline and scheduled replay | Change implementation here; validate the relevant backend |
| `src/fixture/` | CPU simulation of the experiment backend | Orchestration checks only, never measured GPU results |
| `configs/` | Calculation contracts and experiment profiles | Keep pilot and frozen confirmation settings distinct |
| `tests/` | Reference, replay, backend, analysis and notebook contracts | Run via CTest; v3 visualization has a separate Python check |
| `tools/` | Campaign orchestration, analysis, audits and artifact generators | Current v4 modules are listed in the notebook generator's `INCLUDE` manifest |
| `notebooks/` | Portable execution snapshots | v1–v3 are historical; regenerate v4 after changing embedded experiment files |
| `docs/` | Current design, protocol and execution guides | Describe v4 only |
| `docs/history/` | v1–v3 workflows and status records | Preserve; do not update to current behavior |
| `docs/analysis/` | Versioned interpretation of recorded evidence | State the run's scope and keep figures beside their interpretation |
| `docs/assets/diagrams/` | Generated conceptual diagrams | Rebuild with `tools/make_diagrams.py` |
| `docs/assets/results/` | README presentation of measured results | Rebuild the hero with `python3 tools/make_readme_hero.py` |
| `results/validation-v*/` | Selected published evidence | Preserve original bytes; link interpretation from the adjacent README |
| `data/`, `build/` | Local inputs and build output | Generated content is ignored |

## Source and evidence boundaries

Raw working outputs under `results/` are ignored by default. Selected published
files are already tracked; use `git add -u` for their updates. Do not force-add an
entire result directory: local copies can include large input banks and cohorts
that were deliberately excluded from publication. The [evidence index](../results/README.md)
links each bundle and states its coverage. Archive checksum inventories can list
files outside the published subset.

The README hero embeds the original scene SVG and reads capacity values from the
v4 summary. It is a derived presentation asset, not a new measurement. Its generator
changes only presentation text and layout; the original scene retains its scientific
colors and legend.

Legacy `functional.py`, `analyze_functional.py` and `summarize_trials.py` remain
because `visualize_v3.py` imports them. Removing them as apparently obsolete files
would break the preserved v3 visualization checks.

## Validation and regeneration

```bash
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
cmake --preset fixture-release
cmake --build --preset fixture-release
ctest --preset fixture-release
```

Install `python/requirements.txt` in an isolated environment for plotting and full
campaign rehearsal. Run `python tools/rehearse.py` to exercise the complete v4
fixture campaign, including freeze approval, interrupted-session recovery and closure.
Run `tests/test_visualization_v3.py` with Matplotlib for the legacy plotting contracts.
CI defines these checks in `.github/workflows/ci.yml`.

When an embedded experiment file changes, run
`python3 tools/make_validation_v4_notebook.py` before CTest: the contracts test checks
that the saved notebook matches its generator. The embedded archive is compared by content,
so a different zlib build does not cause a mismatch. Documentation-only and README-hero
changes do not require regenerating the notebook. Preserve v1–v3 snapshots.

CUDA compilation and host-only tests can run without a GPU using an explicit
architecture, as shown in CI. CUDA device tests and fresh performance measurements
require a compatible GPU; CPU fixture passes do not substitute for them.
