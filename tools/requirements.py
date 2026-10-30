"""Item-by-item ledger of the initial design: implemented / checked / measured / incomplete.

`fact` names evidence computed at closure; a row without a fact is a static repository
property. Optional items the design allows to be skipped are stated as such.
"""
R=[
('R01','§1.2','C++/CUDA CA-CFAR module and experiment tools','implemented','src/, tools/',None),
('R02','§3.1','uint16 row-major input, 128²–1024², non-square checks','checked','correctness.csv','correctness'),
('R03','§3.1','Valid-only border, strict comparison, ordered uint32 list','checked','correctness.csv','correctness'),
('R04','§3.3','Continuous and quantized Pfa separated','measured','function/pfa.csv','functional'),
('R05','§3.4','Q=32 fixed coefficient computed on Host, overflow range check','checked','src/synthetic.cpp, Config::validate',None),
('R06','§3.5','Single target SNR 0–25 dB with clipping counts','measured','function/pd.csv, frames.csv','functional'),
('R07','§3.5','Multiple and near targets, training versus guard cases','measured','function/pd.csv','functional'),
('R08','§3.5','Inhomogeneous background violation case','measured','function/hetero.csv','functional'),
('R09','§3.5','Structure checks: zero, constant, maximum, impulse, border','checked','correctness.csv','correctness'),
('R10','§3.5','Performance bank of four isolated targets, bytes frozen','measured','frozen/banks','frozen_banks'),
('R11','§4.1','Global Direct with block (16,16) baseline','measured','h1/, h2/','micro'),
('R12','§4.2','Shared Tile halo, barrier before border exit, pad 0/1','measured','h2/ padding jobs','micro'),
('R13','§4.3','SAT64 including row scan, transpose, second scan and query','measured','h2/ E4 and E4_stages','micro'),
('R14','§4.4','SAT32-mod with the 1024² wraparound path (optional)','measured','h2/ E8_sat32, correctness.csv','micro'),
('R15','§5.1','Full Flag + CPU and Compact return the same list','measured','h3/, correctness.csv','micro'),
('R16','§5.1','Scan implemented directly; CUB comparison (optional)','optional_not_performed','Design §5.1 makes CUB an optional comparator',None),
('R17','§5.2','Count round trip inside the measured interval','measured','h3/rounds.csv count_wait_ms','micro'),
('R18','§5.3','Slot lifecycle, ownership and per-stream buffers','checked','tests/test_pipeline.cpp','backend_tests'),
('R19','§5.4','Batch k=1,2,4,8, partial batch, 1 ms maximum wait','measured','aux/batch trials','aux'),
('R20','§6.1 H1','Equal-thread block shapes, Δ≥10% with paired CI','measured','h1/, summary/','verdicts'),
('R21','§6.1 H2','SAT/Direct ratio trend and large-radius gain judged separately','measured','h2/, summary/','verdicts'),
('R22','§6.1 H3','Density sweep, 0.1% primary point, random and clustered','measured','h3/, summary/','verdicts'),
('R23','§6.1 H4','Streams 1/2 (and 4) on one fixed path, capacity ratio','measured','capacity/S*, summary/','verdicts'),
('R24','§6.1 H-main','B0→B4 capacity ratio ≥1.5, same GPU model, three sessions','measured','hypothesis_verdicts.csv','three_sessions'),
('R25','§6.2 E3','256² and 512², three shapes, resources table','measured','h1/rounds.csv.resources.csv','micro'),
('R26','§6.2 E4','Four sizes × four radii × three paths, ns per valid CUT','measured','summary/timing_summary.csv','micro'),
('R27','§6.2 E5','Sizes × densities × return paths, bytes, count share','measured','summary/timing_summary.csv','micro'),
('R28','§6.2 E5','Actual scene candidate density versus artificial flags','measured','h3/ E5_actual_scene','micro'),
('R29','§6.2 E6','Per-stream replay: p95, misses, queue, issuance, M*','measured','capacity/, capacity_summary.csv','capacity'),
('R30','§6.2 E6','Measured timeline at loads where overlap is possible','measured','timeline/','timeline'),
('R31','§6.2 E7','B0–B4 cumulative comparison','measured','capacity/stages.json','capacity'),
('R32','§6.2 E8','Simultaneous-arrival burst test','measured','aux/burst trials','aux'),
('R33','§6.2 E8','CARRADA real-data check (optional)','optional_not_performed','Design §13.3: retain synthetic core, state external validity unverified',None),
('R34','§6.3','Pilot selection frozen; decreases shown, no reselection','measured','frozen/confirm-plan.json','frozen'),
('R35','§6.4','Correctness table including batch and stream reuse','checked','correctness.csv, tests','correctness'),
('R36','§6.4','Drop accounting under overload','checked','tests/test_replay.cpp, trial denominators','denominators'),
('R37','§6.5','Frame-bootstrap intervals, ±15% tolerance reported apart','measured','function/pfa.csv','functional'),
('R38','§6.6','Warm-up, 30 paired rounds, shuffled order, ≥10 ms interval','measured','*/rounds.csv','micro'),
('R39','§7.1','Producer on steady clock, staggered phases, immutable bank','checked','include/rsb/replay.hpp',None),
('R40','§7.2','Eight-frame queue, oldest-waiting drop, slot space S×k','checked','tests/test_replay.cpp',None),
('R41','§7.2','Replay-only supply check, p99 issuance ≤1 ms flagged','measured','replay/','replay_check'),
('R42','§7.3','Per-frame log fields and miss definition','measured','capacity/*.csv.gz','capacity'),
('R43','§7.4','M=1 and M=4 operating points, 3 s warm-up, 60 s cohort','measured','capacity/','capacity'),
('R44','§7.4','Boundary pass and next load repeated three times','measured','capacity/*/trials.json','capacity'),
('R45','§7.4','Censored capacity stays a lower bound','checked','tools/trials.py, tools/stats.py',None),
('R46','§7.5','Event-clock diagnostics separated from capacity runs','measured','timeline/','timeline'),
('R47','§7.5','Nsight Systems trace (optional)','optional_not_performed','Design §13.3: Event intervals and static analysis instead',None),
('R48','§8.1','CPU-only build without the CUDA toolkit','checked','.github/workflows/ci.yml',None),
('R49','§8.2','LICENSE file','implemented','LICENSE (MIT)',None),
('R50','§8.2','THIRD_PARTY record','implemented','THIRD_PARTY.md',None),
('R51','§8.3','Release -O3, no fast-math, resource report in build log','implemented','CMakeLists.txt, build log',None),
('R52','§8.4','Exit codes 0/2/3/4/5 gate the notebook','checked','src/experiment.cpp, tools/runner.py',None),
('R53','§8.4','radar_bench subcommands env, generate, validate, function, bench, replay-check, capacity','implemented','src/main.cpp, src/experiment.cpp; B0–B4 are capacity runs, trace is replay --mode timeline',None),
('R54','§9.1','Manifest: identity, GPU limits, inputs, detection, arrival','measured','manifest.json, environment/','manifest'),
('R55','§9.2','Frame log preallocated; oversize cohort rejected','checked','include/rsb/replay.hpp',None),
('R56','§9.3','Result directory layout with summary/, figures/, audit.json','measured','final bundle','audit'),
('R57','§9.4','smoke, pilot, confirm profiles separated','measured','smoke/, pilot/, confirm-*/','three_sessions'),
('R58','§10','Notebook cells C00–C28 with no automatic pilot promotion','checked','notebooks/radar_stream_validation_v4.ipynb',None),
('R59','§11','Ten slides from measured values, with unmeasured marked','measured','final/radar-stream-final-deck.pptx','deck'),
('R60','§12','fig01–fig10 in PNG/SVG/PDF with .meta.json','measured','final/figures/','figures'),
('R61','§5.3','Memory-kind auxiliary comparison (pageable Host buffers)','optional_not_performed','Design §6.3 auxiliary; pinned buffers are used throughout',None),
('R62','§13.2','FP32 SAT numerical error (optional)','optional_not_performed','Design §13.2 lists it as auxiliary',None),
]


def ledger(facts):
    rows=[]
    for rid,section,requirement,kind,where,fact in R:
        status=kind if fact is None or facts.get(fact) else 'incomplete'
        rows.append(dict(id=rid,section=section,requirement=requirement,status=status,evidence=where,fact=fact))
    return rows
