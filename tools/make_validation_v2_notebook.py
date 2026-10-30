"""Package the public v2 implementation on the immutable v1 source.

No commits, Git ref changes, private files, or input data enter the overlay.
The separate v1 notebook and its evidence remain unchanged.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH_FILES = tuple(sorted({
    'notebooks/radar_stream_benchmark.ipynb',
    'include/rsb/types.hpp', 'src/reference.cpp', 'CMakeLists.txt', 'tests/test_reference.cpp', 'tests/test_cuda.cpp',
    'tests/detection_cases.hpp', 'tests/test_pipeline.cpp', 'tests/test_replay.cpp',
    'tests/test_reporting.py', 'tests/test_orchestration.py', 'tests/test_contracts.py', 'include/rsb/pipeline.hpp', 'include/rsb/replay.hpp',
    'src/return_bench.cpp', 'src/cuda/pipeline.cu', 'src/experiment.cpp', 'tools/functional.py',
    'tools/experiments.py', 'tools/make_validation_v2_notebook.py',
    'configs/v2-pilot.json', 'docs/validation-v2.md',
    'tools/validate_functional_cuda.py', 'tools/analyze_functional.py', 'tools/report_v2.py', 'tools/pilot_selection.py', 'tools/summarize_trials.py', 'tests/test_experiments.py',
}))


def main():
    notebook = json.loads((ROOT/'notebooks/radar_stream_benchmark.ipynb').read_text())
    cells = {c['id']: c for c in notebook['cells']}

    def replace(cell_id, old, new):
        text = ''.join(cells[cell_id]['source'])
        if old not in text:
            raise ValueError(f'Missing anchor in {cell_id}')
        cells[cell_id]['source'] = text.replace(old,new).splitlines(True)

    replace('introduction', '# Radar Stream Benchmark: reproducible reference experiment',
            '# Radar Stream Benchmark: implementation and experiments v2\n\n'
            'This revision adds constructed positive, threshold, border, and ordered-list tests. '
            'The source is the pinned v1 commit **plus explicitly hashed v2 file replacements**. '
            'Correctness is the first gate; full v2 completion also requires the design experiments and three GPU sessions.')
    patches = {name: (ROOT/name).read_text() for name in PATCH_FILES}
    hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name,text in patches.items()}
    overlay = 'PATCH_FILES = '+repr(patches)+'\nPATCH_HASHES = '+repr(hashes)+'\n'
    overlay += '''
for name, content in PATCH_FILES.items():
    if hashlib.sha256(content.encode()).hexdigest() != PATCH_HASHES[name]:
        raise RuntimeError(f"Validation overlay checksum mismatch: {name}")
    path = SOURCE / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
run(sys.executable, SOURCE / "tools/make_validation_v2_notebook.py", cwd=SOURCE)
SOURCE_FILES = sorted({"notebooks/radar_stream_validation_v2.ipynb"} | set(run("git", "ls-files", cwd=SOURCE).splitlines()) | set(PATCH_FILES))
SOURCE_HASHES = {name: sha(SOURCE / name) for name in SOURCE_FILES}
SOURCE_TREE_SHA256 = hashlib.sha256(json.dumps(SOURCE_HASHES, sort_keys=True).encode()).hexdigest()
ENVIRONMENT.update({"validation_revision": "v2", "source_identity_kind": "base_commit_plus_overlay",
                    "source_patch_sha256": PATCH_HASHES, "source_tree_sha256": SOURCE_TREE_SHA256})
(ARTIFACTS / "source-files.sha256.json").write_text(json.dumps(SOURCE_HASHES, indent=2)+"\\n")
(ARTIFACTS / "validation-overlay.json").write_text(json.dumps(
    {"base_commit": SOURCE_COMMIT, "files": PATCH_HASHES, "source_tree_sha256": SOURCE_TREE_SHA256}, indent=2)+"\\n")
print("Validation v2 source tree SHA-256:", SOURCE_TREE_SHA256)
'''
    notebook['cells'].insert(notebook['cells'].index(cells['source'])+1,
                             {'cell_type':'code','execution_count':None,'id':'validation-v2-overlay',
                              'metadata':{},'outputs':[],'source':overlay.splitlines(True)})
    replace('validation', 'if ENVIRONMENT["source_dirty"] or manifest["git_commit"] != SOURCE_COMMIT:',
            'if (not ENVIRONMENT["source_dirty"] or manifest["git_commit"] != SOURCE_COMMIT\n'
            '        or any(sha(SOURCE / name) != value for name, value in SOURCE_HASHES.items())):')
    replace('validation', '"binary_sha256": sha(BUILD / "radar_bench"),',
            '"binary_sha256": {name: sha(BUILD / name) for name in '
            '["radar_bench", "test_reference", "test_replay"] + '
            '(["test_cuda", "test_pipeline", "radar_experiment", "radar_return"] if USE_CUDA else [])},')
    replace('settings', 'DOWNLOAD_RESULTS = True',
            'RUN_FUNCTIONAL = False  # E1/E2: 200 independent frames per condition, substantial runtime/storage.\n'
            'RUN_PILOT = False  # Full CUDA pilot including E3-E7; can take hours.\n'
            'CONFIRM_PLAN = None  # Path to the pilot-exported confirm-plan.json for each new GPU session.\n'
            'RUN_REPORT = True  # Generate available measured figures and evidence presentation.\n'
            'SESSION_ID = "session-1"\nDOWNLOAD_RESULTS = True')
    replace('settings-guide', 'The defaults run without edits.',
            'For the first v2 experiment, set `CUDA_MODE="cuda"`, `RUN_FUNCTIONAL=True`, '
            '`RUN_PILOT=True`, `CONFIRM_PLAN=None`, and a unique `SESSION_ID`. '
            'Then run all cells and save the final ZIP. The defaults run correctness only. '
            'The first pilot can take several hours. Bring its ZIP back for analysis before '
            'starting confirmation. Later confirmation runs reuse the exported '
            '`pilot/confirm-plan.json` on the same GPU model with a new session ID. '
            'Actual experiment results are collected by the person running this notebook.')
    replace('settings',
            '    result = subprocess.run(args, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)\n'
            '    with LOG.open("a") as stream:\n'
            '        stream.write("+ " + " ".join(args) + "\\n" + result.stdout + "\\n")\n'
            '    print(result.stdout, end="", flush=True)\n'
            '    result.check_returncode()\n'
            '    return result.stdout.strip()',
            '    chunks = []\n'
            '    with LOG.open("a") as stream:\n'
            '        stream.write("+ " + " ".join(args) + "\\n")\n'
            '        with subprocess.Popen(args, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:\n'
            '            for line in process.stdout:\n'
            '                print(line, end="", flush=True)\n'
            '                stream.write(line)\n'
            '                stream.flush()\n'
            '                chunks.append(line)\n'
            '            status = process.wait()\n'
            '    output = "".join(chunks)\n'
            '    if status:\n'
            '        raise subprocess.CalledProcessError(status, args, output=output)\n'
            '    return output.strip()')
    experiment_source = '''
if not BUILD_VALIDATED or not SCENE_VALIDATED:
    raise RuntimeError("Correctness must pass before experiments")
if RUN_FUNCTIONAL:
    run(sys.executable, SOURCE / "tools/functional.py", "--binary", BUILD / "radar_bench",
        "--out", ARTIFACTS / "functional")
    if USE_CUDA:
        run(sys.executable, SOURCE / "tools/validate_functional_cuda.py", "--functional", ARTIFACTS / "functional",
            "--binary", BUILD / "radar_experiment", "--out", ARTIFACTS / "functional-cuda")
if RUN_PILOT or CONFIRM_PLAN:
    if not USE_CUDA:
        raise RuntimeError("Performance requires CUDA; CPU fallback is not an experiment")
    run(sys.executable, SOURCE / "tools/experiments.py", "--binary", BUILD / "radar_experiment",
        "--plan", Path(CONFIRM_PLAN) if CONFIRM_PLAN else SOURCE / "configs/v2-pilot.json",
        "--out", ARTIFACTS / ("confirm" if CONFIRM_PLAN else "pilot"), "--session", SESSION_ID)
if RUN_REPORT and (RUN_FUNCTIONAL or RUN_PILOT or CONFIRM_PLAN):
    if importlib.util.find_spec("matplotlib") is None:
        run(sys.executable, "-m", "pip", "install", "matplotlib>=3.8,<4")
    report = [sys.executable, SOURCE / "tools/report_v2.py", "--out", ARTIFACTS / "report"]
    if RUN_FUNCTIONAL:
        report += ["--functional", ARTIFACTS / "functional"]
    if RUN_PILOT or CONFIRM_PLAN:
        report += ["--sessions", ARTIFACTS / ("confirm" if CONFIRM_PLAN else "pilot")]
    run(*report)
ENVIRONMENT["v2_setup_complete"] = True
ENVIRONMENT["v2_complete"] = False  # Full measured study; separate from setup readiness.
ENVIRONMENT["cuda_pipeline_validation"] = "passed" if USE_CUDA else "not_run"
(ARTIFACTS / "environment.json").write_text(json.dumps(ENVIRONMENT, indent=2) + "\\n")
'''
    notebook['cells'].insert(notebook['cells'].index(cells['export']),
        {'cell_type': 'code', 'execution_count': None, 'id': 'v2-experiments',
         'metadata': {}, 'outputs': [], 'source': experiment_source.splitlines(True)})
    replace('export', 'run("git", "archive", "--format=tar.gz", "--output", ARTIFACTS / "source.tar.gz", SOURCE_COMMIT, cwd=SOURCE)',
            'import tarfile\n'
            'with tarfile.open(ARTIFACTS / "source.tar.gz", "w:gz") as source_archive:\n'
            '    for name in SOURCE_FILES:\n'
            '        if sha(SOURCE / name) != SOURCE_HASHES[name]:\n'
            '            raise RuntimeError(f"Source changed before export: {name}")\n'
            '        source_archive.add(SOURCE / name, arcname=name, recursive=False)')
    replace('export', 'WORKDIR / "radar-stream-evidence.zip"', 'WORKDIR / "radar-stream-validation-v2-evidence.zip"')
    replace('source-guide', 'The source revision must match the configured full commit hash.',
            'The base revision must match the configured full commit hash. The following overlay '
            'cell applies the public v2 implementation and experiment files; its hashes and the complete resulting '
            'source inventory are exported. The working tree is intentionally dirty.')
    replace('interpretation', 'A passed run supports the exact quantized detection contract.',
            'A passed v2 GPU run checks constructed positive and negative detections, strict '
            'threshold boundaries, valid-region borders, and ordered multi-candidate output, '
            'in addition to the legacy sum comparisons. A CPU-only run does not validate CUDA.')
    path = ROOT/'notebooks/radar_stream_validation_v2.ipynb'
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+'\n')
    print(path)


if __name__ == '__main__':
    main()
