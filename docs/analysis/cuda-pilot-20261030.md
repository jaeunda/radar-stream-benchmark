# CUDA pilot: local improvements do not guarantee stream capacity

**Tesla T4 · 30 October 2026 · one pilot runtime, not completed confirmation.**

The experiment asks whether a CUDA CA-CFAR pipeline can preserve the ordered host candidate list while increasing the number of 256 × 256, 20 Hz input streams under a 10 ms deadline. The pilot reaches 676 streams versus 304 for B0 (676/304 = **2.224×**), exceeding the numerical 1.5× target. The preregistered requirement for three independent same-model confirmation sessions remains unmet; the main hypothesis is therefore **pending confirmation**.

## 1. Establish correctness before timing

The preserved correctness CSV contains 3,700 rows and zero sum, flag, or ordered-list mismatches, independently summed during publication. Integer implementation agreement does not imply equality between continuous and quantized detector behavior or real sensor validity. The pilot uses 40 functional frames per condition, versus 200 in the planned confirmation design.

## 2. Improve the local operations

| Comparison | Pilot observation | Interpretation |
|---|---|---|
| H1, Direct 256² r=6, 32×8 versus 16×16 | 19.78% paired reduction; 95% CI 16.26–24.46% | Pilot criterion met |
| H2, SAT64 versus Direct, 512² r=18 | 62.38%; CI 62.11–63.11% | Includes SAT preparation; not a Shared-only claim |
| H2 radius trend | Paired ratio 5.035 at r=3, 0.376 at r=18 | Small-radius overhead reverses the benefit |
| H3, 256², requested density 0.1% | Host-list time reduction 16.38%; CI 2.50–27.66% | Sparse return criterion met; uncertainty remains wide |

These are five paired rounds within one runtime. Reported paired reductions come from `summary/session_verdicts.json`; they are not ratios of separately aggregated medians. Figure heatmaps use aggregate time ratios and can consequently differ (for example 4.98 versus 5.035). Percentile spreads on timing plots are not automatically confidence intervals. GPU Event detection, transfer intervals, host-list readiness, and replay latency measure different boundaries.

## 3. Test whether local gains survive integration

Capacity decreases through B0=304, B1=301, B2=295 and B3=255. B1 changes block shape, B2 adds Shared, and B3 adds compaction. These regressions are retained: faster isolated work does not establish improved sustained capacity. B4 adds four streams and reaches 676. This observation does not isolate a hardware-level cause for the earlier regressions.

## 4. Overlap restores capacity, within the tested arrival model

With Shared, 32×8 and compact held fixed, S1=255, S2=648 and S4=676. The two-stream ratio is 648/255=2.541×. Timeline overlap supports actual concurrency but its busy-time fraction is not an E2E speedup. B4 aliases S4, and S1 aliases B3; these are not independent replications.

Passing requires completed-frame p95 ≤10 ms and deadline misses ≤1% of **all scheduled frames**, including drops and failures. Boundaries are recorded as closed, maximum tested pass values. Pilot runs use 3 s warmup, 10 s measurement and three boundary repeats. Burst arrivals and batching are separate auxiliary experiments; the staggered capacity must not be generalized to them.

At B4 M=676, the three repeats have p95 0.6524–0.7002 ms and miss rates 0.7182–0.9283%. At M=677, one repeat fails at 1.1337% misses despite p95 0.7611 ms. B0 similarly has one failing repeat at M=305 (1.1328% misses). Thus the observed boundary is constrained by the all-scheduled miss criterion, not by completed-frame p95 approaching 10 ms. These ranges were recomputed from the original trial summary records, not from pooled frames.

## 5. Conclusion and remaining evidence

H1–H4 meet their session-level pilot criteria. The numerical main target is met in this session, but the campaign is not closed. Freeze and approve the confirmation plan, then collect three independent same-model sessions with the planned 30 rounds, 60 s load runs and 200 functional frames. Synthetic prepared power maps exclude sensor acquisition, FFT, tracking and control.

## Evidence and provenance

[Published evidence](../../results/cuda-20261030/README.md) retains all supplied original figures (35 PNG, 35 SVG and 10 PDF files) without regeneration. The full supplied ZIP remains local; its SHA-256 and independent publication checks are recorded in `verification.json`. Published tables and microbenchmark rows accompany the figures. Large input banks and per-frame cohorts remain in the supplied ZIP, so the published subset alone cannot rerun the full cohort audit. The archive's `audit.json` is an original run artifact, not a claim that this publication independently reran every audit.

![fig01_scene](../../results/cuda-20261030/figures/fig01_scene.png)

![s02-correctness](../../results/cuda-20261030/figures/s02-correctness.png)

![fig05_blocks](../../results/cuda-20261030/figures/fig05_blocks.png)

![fig06_local_sum](../../results/cuda-20261030/figures/fig06_local_sum.png)

![s12-path-ratios](../../results/cuda-20261030/figures/s12-path-ratios.png)

![fig07_compaction](../../results/cuda-20261030/figures/fig07_compaction.png)

![fig08_overlap](../../results/cuda-20261030/figures/fig08_overlap.png)

![fig10_ablation](../../results/cuda-20261030/figures/fig10_ablation.png)

![fig09_capacity](../../results/cuda-20261030/figures/fig09_capacity.png)

![s24-verdicts](../../results/cuda-20261030/figures/s24-verdicts.png)
