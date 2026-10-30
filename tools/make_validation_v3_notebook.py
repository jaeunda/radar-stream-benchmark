"""Add inline visualizations to the saved v2 notebook without regenerating v2."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    base = ROOT/'notebooks/radar_stream_validation_v2.ipynb'
    notebook = copy.deepcopy(json.loads(base.read_text()))
    cells = {c['id']: c for c in notebook['cells']}
    def edit(name, old, new):
        text = ''.join(cells[name]['source'])
        if old not in text: raise ValueError(f'Missing v2 anchor: {name}')
        cells[name]['source'] = text.replace(old, new).splitlines(True)
    def cell(name, source, kind='code'):
        result = dict(cell_type=kind, id=name, metadata={}, source=source.splitlines(True))
        if kind=='code': result.update(execution_count=None, outputs=[])
        return result
    def after(anchor, additions):
        index = notebook['cells'].index(cells[anchor])+1
        notebook['cells'][index:index] = additions
    edit('introduction', '# Radar Stream Benchmark: implementation and experiments v2',
         '# Radar Stream Benchmark: v3 inline visualizations on v2')
    edit('introduction', 'The hypothesis is a ≥ 1.5× stream-capacity improvement at 20 Hz per stream under a 10 ms deadline with identical detections. **This notebook currently reproduces correctness checks only.** Shared Tile, SAT64, compaction, replay, and performance suites remain planned. No capacity or speedup is measured here.',
         'V3 retains the v2 source overlay, correctness gates, experiment commands and default experiment switches. '
         'It adds inline figures after each available stage and exports PNG, SVG, plotted data and provenance in the final ZIP. '
         'No HTML report or presentation is generated. Optional functional and CUDA experiments produce additional figures when enabled; skipped experiments are explicitly identified. '
         'Plotting runs outside the timed experiments. GPU correctness, functional statistics and measured GPU performance remain distinct evidence.')
    edit('settings', 'RUN_REPORT = True  # Generate available measured figures and evidence presentation.',
         'RUN_REPORT = False  # V3 exports inline figures instead of a report; retained for v2 compatibility.')
    edit('settings-guide', '## 1. Reproduction settings',
         '## 1. Reproduction settings\n\nV3 always visualizes the available correctness evidence. '
         'Enable `RUN_FUNCTIONAL` for all E1/E2 figures and retained sample maps; enable `RUN_PILOT` or set `CONFIRM_PLAN` for GPU experiment figures. '
         'V2 defaults and sample counts are preserved. Every figure and its plotted data are included under `visualizations/` in the final ZIP. '
         'There is no report generation. NumPy and Matplotlib are installed only when missing.\n')
    helper = (ROOT/'tools/visualize_v3.py').read_text()
    digest = hashlib.sha256(helper.encode()).hexdigest()
    bootstrap = f'''# Visualization code is kept outside SOURCE so v2 source identity stays unchanged.
VISUALIZATION_SOURCE = {helper!r}
VISUALIZATION_SHA256 = {digest!r}
V2_NOTEBOOK_SHA256 = {hashlib.sha256(base.read_bytes()).hexdigest()!r}
'''+'''
if hashlib.sha256(VISUALIZATION_SOURCE.encode()).hexdigest() != VISUALIZATION_SHA256:
    raise RuntimeError("Visualization source checksum mismatch")
missing = [package for name, package in (("numpy", "numpy>=1.26,<3"), ("matplotlib", "matplotlib>=3.8,<4")) if importlib.util.find_spec(name) is None]
if missing:
    run(sys.executable, "-m", "pip", "install", *missing)
try:
    from IPython.display import display, Markdown
except ImportError:
    display, Markdown = print, str
VISUALIZATIONS = ARTIFACTS / "visualizations"
VISUALIZATIONS.mkdir()
visualizer_path = WORKDIR / "visualize_v3.py"
visualizer_path.write_text(VISUALIZATION_SOURCE)
shutil.copy2(visualizer_path, VISUALIZATIONS / "visualize_v3.py")
# v2 analysis imports are read-only; the visualization module is never placed in SOURCE.
sys.path.insert(0, str(SOURCE / "tools"))
spec = importlib.util.spec_from_file_location("radar_visualize_v3", visualizer_path)
visualizer_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(visualizer_module)
VIZ = visualizer_module.Visualizer(VISUALIZATIONS, {**ENVIRONMENT, "session_id": SESSION_ID})
(VISUALIZATIONS / "provenance.json").write_text(json.dumps({
    "v2_notebook_sha256": V2_NOTEBOOK_SHA256, "visualization_source_sha256": VISUALIZATION_SHA256,
    "numpy": visualizer_module.np.__version__, "matplotlib": __import__("matplotlib").__version__,
    "source_tree_sha256": SOURCE_TREE_SHA256,
    "selection": "All aggregate conditions; first retained frame per functional condition; first 80 completed frames per timeline. Raw evidence is retained in full."
}, indent=2)+"\\n")
display(Markdown("### CFAR geometry and pipeline"))
VIZ.concepts(SOURCE / "configs/smoke.json")
'''
    after('validation-v2-overlay', [cell('v3-visualization-setup', bootstrap)])
    after('build', [cell('v3-build-figures', 'display(Markdown("### Recorded build and correctness gates"))\nVIZ.build(ARTIFACTS / "ctest.log")\n')])
    after('validation', [cell('v3-scene-figures', 'display(Markdown("### Retained smoke input, local sums, thresholds and detections"))\nVIZ.scene(SCENE)\n')])
    experiments = ''.join(cells['v2-experiments']['source'])
    start = experiments.index('if RUN_FUNCTIONAL:')
    cuda_start = experiments.index('    if USE_CUDA:', start)
    pilot_start = experiments.index('if RUN_PILOT or CONFIRM_PLAN:', cuda_start)
    report_start = experiments.index('if RUN_REPORT and', pilot_start)
    end = experiments.index('ENVIRONMENT["v2_setup_complete"]', report_start)
    functional = experiments[:cuda_start]
    cuda = 'if RUN_FUNCTIONAL and USE_CUDA:\n'+'\n'.join(line[4:] for line in experiments[cuda_start:pilot_start].splitlines()[1:])+'\n'
    pilot = experiments[pilot_start:report_start]
    additions = [
        cell('v3-functional-experiment', functional),
        cell('v3-functional-figures', '''if RUN_FUNCTIONAL:
    display(Markdown("### Independent-frame Pfa/Pd, quantization and all condition sample maps"))
    VIZ.functional(ARTIFACTS / "functional", BUILD / "radar_bench")
else:
    display(Markdown("E1/E2 not run (`RUN_FUNCTIONAL=False`); no functional measurements to plot."))
'''),
        cell('v3-functional-cuda-experiment', cuda),
        cell('v3-functional-cuda-figures', '''if RUN_FUNCTIONAL and USE_CUDA:
    display(Markdown("### CPU / CUDA agreement across all functional paths"))
    VIZ.cuda_validation(ARTIFACTS / "functional-cuda")
else:
    display(Markdown("Functional CUDA validation not run; no per-frame GPU comparison data available."))
'''),
        cell('v3-gpu-experiments', pilot),
        cell('v3-gpu-figures', '''if RUN_PILOT or CONFIRM_PLAN:
    display(Markdown("### GPU rounds, output density, replay, timelines and capacity trials"))
    VIZ.session(ARTIFACTS / ("confirm" if CONFIRM_PLAN else "pilot"))
else:
    display(Markdown("GPU performance experiments not run; no timing or capacity measurements to plot."))
'''),
        cell('v3-finalize', experiments[end:]+'''ENVIRONMENT["visualization_revision"] = "v3"
ENVIRONMENT["visualization_source_sha256"] = VISUALIZATION_SHA256
(ARTIFACTS / "environment.json").write_text(json.dumps(ENVIRONMENT, indent=2) + "\\n")
print(f"{len(VIZ.index)} figures ready for download: PNG + SVG + data + metadata in visualizations/")
''')]
    pos=notebook['cells'].index(cells['v2-experiments'])
    notebook['cells'][pos:pos+1]=additions
    edit('export', 'radar-stream-validation-v2-evidence.zip', 'radar-stream-validation-v3-evidence.zip')
    edit('interpretation', '## Interpretation and reproduction limits',
         '## Interpretation and reproduction limits\n\nThe ZIP includes `visualizations/index.json`, PNG/SVG figures, `.data.json` plotted values, '
         '`.meta.json` source hashes, and the exact visualization script. Keep the complete ZIP for raw evidence. '
         'Functional maps replay one retained frame per condition through the same CPU executable after the experiment; '
         'they are not GPU per-cell maps. Timelines explicitly label their subset and separate Host/GPU clocks. '
         'Zero candidates and zero mismatches are shown as observed, and skipped experiments have no invented figures.\n')
    return notebook


def main():
    path=ROOT/'notebooks/radar_stream_validation_v3.ipynb'
    path.write_text(json.dumps(build(),ensure_ascii=False,indent=2)+'\n')
    print(path)


if __name__=='__main__': main()
