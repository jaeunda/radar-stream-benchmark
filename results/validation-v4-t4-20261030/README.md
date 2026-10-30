# V4 Tesla T4 — CUDA performance and capacity evidence, 2026-10-30

[English analysis](../../docs/analysis/v4-t4-20261030.md). One pilot runtime; confirmation remains open.

All 35 figure sets are preserved byte-for-byte in PNG and SVG, together with the 10 supplied PDFs, with original metadata. Summary tables, paired-round CSVs, correctness rows and capacity trial summaries accompany them. Large banks and per-frame cohorts are retained locally in the original supplied evidence.zip (582 MiB), not committed. See verification.json for archive SHA-256 and publication checks. Original checksums.json inventories the complete archive, including files outside this published subset.

## Read the result

![Capacity through the five optimization stages](figures/fig10_ablation.png)

B0–B3 support 304, 301, 295 and 255 streams; B4 supports 676. See the English analysis for timing boundaries and hypothesis criteria.

![Latency and misses against their separate limits](figures/fig09_capacity.png)

The upper panel measures completed-frame p95; the lower panel includes all scheduled work in the miss-rate denominator.

## Original figure index

| Figure | Preview | Vector | PDF | Caption |
|---|---|---|---|---|
| fig01_scene | [PNG](figures/fig01_scene.png) | [SVG](figures/fig01_scene.svg) | [PDF](figures/fig01_scene.pdf) | One retained scene; dashed box is the valid CUT region. |
| fig02_pfa | [PNG](figures/fig02_pfa.png) | [SVG](figures/fig02_pfa.svg) | [PDF](figures/fig02_pfa.pdf) | Measured against design Pfa for each radius. |
| fig03_pd | [PNG](figures/fig03_pd.png) | [SVG](figures/fig03_pd.svg) | [PDF](figures/fig03_pd.pdf) | Pd by SNR with near-target and step-background cases. |
| fig04_baseline_stages | [PNG](figures/fig04_baseline_stages.png) | [SVG](figures/fig04_baseline_stages.svg) | [PDF](figures/fig04_baseline_stages.pdf) | Event-clock stages of B0; Host wait is not included. |
| fig05_blocks | [PNG](figures/fig05_blocks.png) | [SVG](figures/fig05_blocks.svg) | [PDF](figures/fig05_blocks.pdf) | Direct detection time by equal-thread block shape. |
| fig06_local_sum | [PNG](figures/fig06_local_sum.png) | [SVG](figures/fig06_local_sum.svg) | [PDF](figures/fig06_local_sum.pdf) | Observed points only; crossing intervals are read between tested radii. |
| fig07_compaction | [PNG](figures/fig07_compaction.png) | [SVG](figures/fig07_compaction.svg) | [PDF](figures/fig07_compaction.pdf) | Includes count round trip and CPU list construction. |
| fig08_overlap | [PNG](figures/fig08_overlap.png) | [SVG](figures/fig08_overlap.svg) | [PDF](figures/fig08_overlap.pdf) | Measured intervals; Host waits are not on this clock. |
| fig09_capacity | [PNG](figures/fig09_capacity.png) | [SVG](figures/fig09_capacity.svg) | [PDF](figures/fig09_capacity.pdf) | Latency and miss rate for each tested load. |
| fig10_ablation | [PNG](figures/fig10_ablation.png) | [SVG](figures/fig10_ablation.svg) | [PDF](figures/fig10_ablation.pdf) | B0–B4 capacity per session. |
| s01-input-banks | [PNG](figures/s01-input-banks.png) | [SVG](figures/s01-input-banks.svg) | — | Input banks in dB with target truth. |
| s02-correctness | [PNG](figures/s02-correctness.png) | [SVG](figures/s02-correctness.svg) | — | E0 mismatches and positive coverage. |
| s03-host-supply | [PNG](figures/s03-host-supply.png) | [SVG](figures/s03-host-supply.svg) | — | Host replay capability apart from the GPU. |
| s04-pfa-by-radius | [PNG](figures/s04-pfa-by-radius.png) | [SVG](figures/s04-pfa-by-radius.svg) | — | Pfa ratio by radius, continuous and quantized. |
| s05-quantization | [PNG](figures/s05-quantization.png) | [SVG](figures/s05-quantization.svg) | — | Quantization effect and clipping. |
| s06-target-scenes | [PNG](figures/s06-target-scenes.png) | [SVG](figures/s06-target-scenes.svg) | — | Detection by target in composite scenes. |
| s07-background-step | [PNG](figures/s07-background-step.png) | [SVG](figures/s07-background-step.svg) | — | CA-CFAR assumption violation near a background edge. |
| s08-condition-maps | [PNG](figures/s08-condition-maps.png) | [SVG](figures/s08-condition-maps.svg) | — | Every functional condition. |
| s09-device-agreement | [PNG](figures/s09-device-agreement.png) | [SVG](figures/s09-device-agreement.svg) | — | All device paths on all functional frames. |
| s10-block-detail | [PNG](figures/s10-block-detail.png) | [SVG](figures/s10-block-detail.svg) | — | Round distributions and kernel resources. |
| s11-local-sum-grid | [PNG](figures/s11-local-sum-grid.png) | [SVG](figures/s11-local-sum-grid.svg) | — | Frame time and time per valid CUT. |
| s12-path-ratios | [PNG](figures/s12-path-ratios.png) | [SVG](figures/s12-path-ratios.svg) | — | Relative path cost across the design space. |
| s13-sat-and-padding | [PNG](figures/s13-sat-and-padding.png) | [SVG](figures/s13-sat-and-padding.svg) | — | SAT stages, SAT32-mod and padding. |
| s14-return-grid | [PNG](figures/s14-return-grid.png) | [SVG](figures/s14-return-grid.svg) | — | Return time by density, size and layout. |
| s15-compact-stages | [PNG](figures/s15-compact-stages.png) | [SVG](figures/s15-compact-stages.svg) | — | Where Compact spends its time. |
| s16-selection-matrix | [PNG](figures/s16-selection-matrix.png) | [SVG](figures/s16-selection-matrix.svg) | — | Every candidate configuration in the operating point. |
| s17-capacity-curves | [PNG](figures/s17-capacity-curves.png) | [SVG](figures/s17-capacity-curves.svg) | — | Latency and misses for each stage. |
| s18-load-response | [PNG](figures/s18-load-response.png) | [SVG](figures/s18-load-response.svg) | — | Throughput, queue, drops and fairness. |
| s19-boundary-B4 | [PNG](figures/s19-boundary-B4.png) | [SVG](figures/s19-boundary-B4.svg) | — | Inside the boundary: CDF, backlog over time, queue. |
| s20-timelines | [PNG](figures/s20-timelines.png) | [SVG](figures/s20-timelines.svg) | — | Measured overlap with 1, 2 and 4 streams. |
| s21-burst | [PNG](figures/s21-burst.png) | [SVG](figures/s21-burst.svg) | — | Simultaneous arrivals. |
| s22-batch | [PNG](figures/s22-batch.png) | [SVG](figures/s22-batch.svg) | — | Batch latency, wait and fill. |
| s23-gpu-telemetry | [PNG](figures/s23-gpu-telemetry.png) | [SVG](figures/s23-gpu-telemetry.svg) | — | GPU state across the session. |
| s24-verdicts | [PNG](figures/s24-verdicts.png) | [SVG](figures/s24-verdicts.svg) | — | Every hypothesis against its criterion. |
| s25-capacity-by-session | [PNG](figures/s25-capacity-by-session.png) | [SVG](figures/s25-capacity-by-session.svg) | — | Capacity agreement between sessions. |
