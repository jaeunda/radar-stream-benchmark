# V3: inline figures on the unchanged v2 experiments

See the [public v3 analysis](../analysis/v3-t4-20261030.md) for all six inspected figures, result interpretation, and comparison with the initial design.

The [2026-10-30 Tesla T4 evidence](../../results/validation-v3-t4-20261030/README.md)
verifies a default v3 run: 8/8 recorded CTest passes and all six figure sets,
including their plotted data and source hashes. It contains no optional functional
or performance experiment outputs.

Upload only `notebooks/radar_stream_validation_v3.ipynb` to Colab and run all cells.
The embedded v2 source, CPU/CUDA gates, experiment arguments, seeds, input sizes,
sample counts, pilot selection and confirmation workflow are unchanged. V2 itself
is not modified. V3 adds visualization cells and removes the report-generation call.
Plotting and illustrative CPU replays happen outside all measured intervals.

The default experiment switches remain `RUN_FUNCTIONAL=False`, `RUN_PILOT=False`,
`CONFIRM_PLAN=None`. Even with these defaults, v3 displays CFAR geometry, the pipeline,
CTest outcomes, the actual smoke power map, training sums, thresholds, decision
margins, detections, candidate order, row profiles, valid borders and oracle differences.
A noise frame with no candidates is shown as an empty observed detection result.

Set `RUN_FUNCTIONAL=True` for the same v2 E1/E2 experiments (2,800 independent
frames). Additional cells display Pfa/Pd with frame-bootstrap intervals and Wilson
intervals for Pd, per-frame candidate/clipping/disagreement distributions, and maps
for the first retained frame of **every** condition, including all six SNRs. These
maps replay the saved input using the same CPU executable and verify input hashes
and candidate counts. Continuous/quantized differences and clipping masks are
shown separately. Full raw inputs are retained; sample maps are illustrations,
not additional independent frames. With CUDA selected, the existing all-frame,
all-path CUDA validation runs and its mismatch counts are plotted. V2 does not
retain GPU per-cell maps, so v3 does not label CPU maps as GPU output.

Set `RUN_PILOT=True`, or supply the usual `CONFIRM_PLAN`, for the same v2 GPU
experiments. V3 plots every measured suite, size, algorithm, block shape, padding,
return path and density/layout configuration, including integration and actual-scene
return experiments. The figures retain raw round distributions for each available
timing, byte count, density and candidate count. Recorded resource files produce
register/shared-memory/occupancy/allocation comparisons. Resources describe the
recorded kernel, not measured GPU utilization or every internal SAT kernel.

Each replay produces latency distributions/CDFs, queue depth, completion/drop/failure
counts, per-sensor deadline misses, issuance delay and queue residence. Separate
diagnostic timeline runs show the first 80 completed frames, with GPU event and
Host steady clocks on separate panels. Ordinary replay files do not have measured
GPU timeline events and are never used to invent them. Capacity plots show every
repeat's p95, miss rate, throughput, drops, queue depth and issuance delay. No
untested load is interpolated into a capacity finding. The first retained bank
frame for each size is shown with its recorded target truth. Unrun stages display
an explicit message; missing measurements are never plotted as zeros.

At the final download, `radar-stream-validation-v3-evidence.zip` contains the v2
raw evidence plus `visualizations/`:

- PNG and SVG exports of every displayed figure.
- `.data.json` plotted values and `.meta.json` source hashes/scope per figure.
- `index.json`, the exact `visualize_v3.py`, dependency versions and provenance.
- CPU CSVs used for the retained functional sample maps.

The outer `checksums.json` covers these files along with the original evidence.
There is no HTML report, slide deck or presentation. For a complete experimental
record, keep the whole ZIP. Figure counts and storage/runtime grow with the enabled
experiments; E1/E2 alone add 59 figures. No extra GPU measurements are requested.

Regenerate v3 from the saved v2 notebook and visualization source:

```bash
python3 tools/make_validation_v3_notebook.py
```

The generator checks its insertion anchors and embeds a hash-verified visualization
module outside the restored v2 source directory. This preserves the v2 source
identity and frozen confirmation source checks. The final source archive remains
the original v2 experiment source; the visualization source is exported separately.

Local verification:

```bash
python3 tests/test_visualization_v3.py
python3 tools/run_notebook.py \
  --notebook notebooks/radar_stream_validation_v3.ipynb --cuda-mode cpu
```

Plot tests require NumPy and Matplotlib. Without them the notebook contract test
still runs and plotting tests are skipped. The standalone notebook installs missing
plotting dependencies. Actual CUDA device behavior requires a GPU run, as in v2.
