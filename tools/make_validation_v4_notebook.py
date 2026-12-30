"""Build the standalone v4 notebook; the experiment source travels inside it, checksummed."""
import base64
import gzip
import hashlib
import io
import json
import tarfile
import textwrap
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'notebooks/radar_stream_validation_v4.ipynb'
# The experiment tree. V1–v3 notebooks carry their own source, so their tools stay out.
INCLUDE=('CMakeLists.txt','CMakePresets.json','LICENSE','THIRD_PARTY.md','include','src','tests','configs/v4-pilot.json','configs/v4-rehearsal.json',*(f'tools/{n}.py' for n in
         ('audit','campaign','capacity','deck','figures','function_stats','microsuite','plan','rehearse','requirements','runner','selection','stats','trials')))
EXCLUDE=('tests/test_visualization_v3.py',)


def source_files():
    files=[]
    for name in INCLUDE:
        path=ROOT/name
        files+=[path] if path.is_file() else [p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    return sorted(p for p in files if str(p.relative_to(ROOT)) not in EXCLUDE)


def saved_archive(tar):
    """Reuse the saved archive when its content is unchanged: compressed bytes vary between zlib builds."""
    if not OUTPUT.exists(): return None
    source=next(''.join(c['source']) for c in json.loads(OUTPUT.read_text())['cells'] if c['id']=='C03-payload')
    names={}
    exec(compile(source,'<saved-payload>','exec'),names)
    data=base64.b64decode(''.join(names['SOURCE_ARCHIVE']),validate=True)
    return data if gzip.decompress(data)==tar else None


def payload():
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w') as t:
        for p in source_files():
            info=tarfile.TarInfo(str(p.relative_to(ROOT)));data=p.read_bytes();info.size=len(data);info.mode=0o644
            t.addfile(info,io.BytesIO(data))
    data=saved_archive(buffer.getvalue()) or gzip.compress(buffer.getvalue(),mtime=0)
    tree=hashlib.sha256(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files()},sort_keys=True).encode()).hexdigest()
    return data,tree


def md(name,text): return dict(cell_type='markdown',id=name,metadata={},source=text.strip('\n').splitlines(True))


def code(name,text):
    return dict(cell_type='code',execution_count=None,id=name,metadata={},outputs=[],source=text.strip('\n').splitlines(True))


def cells(data,tree):
    encoded=base64.b64encode(data).decode('ascii')
    payload_cell='#@title Embedded v4 source (no edits needed)\n'
    payload_cell+=f'SOURCE_TREE_SHA256 = {tree!r}\nSOURCE_ARCHIVE_SHA256 = {hashlib.sha256(data).hexdigest()!r}\n'
    payload_cell+='SOURCE_ARCHIVE = (\n'+''.join(f'    {line!r}\n' for line in textwrap.wrap(encoded,100))+')\n'
    return [
md('C00','''
# Radar Stream Benchmark v4: closing the experiment

This notebook builds the C++/CUDA executable of `radar-stream-benchmark` and visualizes its results. `smoke` checks the installation, `pilot` checks the design, and `confirm` is the frozen confirmation experiment. Performance results hold only for the recorded GPU, source, configuration and input hashes.

**Question.** At 256×256 and 20 Hz per stream, does the optimized pipeline return the same candidate list while sustaining at least 1.5× the baseline stream count under a 10 ms deadline?

**How this closes the study.** Upload this one file to Colab, select a GPU runtime and choose **Runtime → Run all**. The notebook decides what comes next from a ledger in your Google Drive, so the same notebook runs every step:

| Run all | Runtime | Runs | Then you |
|---|---|---|---|
| 1 | GPU | Build, tests, E0, smoke, E1–E8 pilot, selection, freeze candidate | Review, then set `APPROVE_FREEZE` to the printed hash |
| 2 | New GPU | `confirm-1`: frozen plan, full E1/E2, E3–E7, E8 | Disconnect and delete the runtime |
| 3 | New GPU | `confirm-2` | Disconnect and delete the runtime |
| 4 | New GPU | `confirm-3`, then closure: verdicts, audit, fig01–fig10, ten-slide deck, final ZIP | Keep `radar-stream-final-evidence.zip` |

Plan on about 1–1.5 hours for the pilot and 2–3 hours per confirmation session; the pilot prints the real numbers. Keep the tab open. If a runtime dies, Run all again: finished suites are reused, the partial one is discarded and repeated.

The pilot never promotes itself. Confirmation sessions refuse a different GPU model, a changed plan, changed input bytes, or a runtime that already ran another session.
'''),
md('C01-guide','''
## C01. Settings

Change nothing for the first run. After the pilot, paste the printed hash into `APPROVE_FREEZE`. Everything else has a working default.

- `PERSISTENCE="drive"` keeps the ledger and evidence in `MyDrive/radar-stream-benchmark-v4/<CAMPAIGN_ID>`. Raw logs stay on the runtime during timing and are copied only between suites. If Drive is unavailable use `"upload"`: each run asks for the state ZIP that the previous run downloaded.
- `ALLOW_PARTIAL_CLOSE=True` closes with fewer than three sessions when no more sessions can be obtained. Verdicts then stay inconclusive and the closure status stays `open`.
'''),
code('C01','''
from pathlib import Path
from datetime import datetime, timezone
import base64, hashlib, importlib.util, json, os, re, shutil, subprocess, sys, tarfile, tempfile, zipfile

CAMPAIGN_ID = "campaign-01"
APPROVE_FREEZE = ""            # Paste the hash printed at the end of the pilot.
PERSISTENCE = "drive"          # drive, upload, or directory
STATE_DIRECTORY = None         # Only for PERSISTENCE="directory".
PROFILE = "auto"               # auto follows the ledger; pilot or confirm-N forces one stage.
CUDA_MODE = "cuda"             # cuda; rehearsal runs the CPU fixture and is never evidence.
ALLOW_PARTIAL_CLOSE = False
DOWNLOAD_RESULTS = True

if PERSISTENCE not in {"drive", "upload", "directory"}:
    raise ValueError("PERSISTENCE must be drive, upload or directory")
if CUDA_MODE not in {"cuda", "rehearsal"}:
    raise ValueError("CUDA_MODE must be cuda or rehearsal")
if not re.fullmatch(r"[A-Za-z0-9_-]+", CAMPAIGN_ID):
    raise ValueError("CAMPAIGN_ID may use letters, digits, _ and -")
IN_COLAB = importlib.util.find_spec("google") is not None and importlib.util.find_spec("google.colab") is not None
WORKDIR = Path(tempfile.mkdtemp(prefix="radar-stream-v4-", dir="/content" if IN_COLAB else None))
print("Workspace:", WORKDIR)
'''),
md('C02-guide','''
## C02. GPU and tools

A GPU is required for every measuring stage; closure alone runs without one. No driver or CUDA toolkit is installed or replaced. Only missing CMake or Ninja come from pip. The GPU model is read from the runtime and never hard-coded.
'''),
code('C02','''
if sys.version_info < (3, 10):
    raise RuntimeError("Python 3.10 or newer is required")
for tool in ("git", "c++"):
    if not shutil.which(tool):
        raise RuntimeError(f"Missing {tool}; use a Colab managed runtime")
version = subprocess.run(["cmake", "--version"], text=True, capture_output=True).stdout if shutil.which("cmake") else ""
found = re.search(r"cmake version (\\d+)\\.(\\d+)", version)
packages = ([] if found and tuple(map(int, found.groups())) >= (3, 24) else ["cmake>=3.24,<4"]) + ([] if shutil.which("ninja") else ["ninja>=1.11,<2"])
if packages:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *packages], check=True)
    import sysconfig
    os.environ["PATH"] = sysconfig.get_path("scripts") + os.pathsep + os.environ.get("PATH", "")

GPU_MODEL = None
if CUDA_MODE == "rehearsal":
    GPU_MODEL = "cpu_fixture"
elif shutil.which("nvidia-smi"):
    probe = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, capture_output=True)
    if probe.returncode == 0 and probe.stdout.strip():
        GPU_MODEL = probe.stdout.strip().splitlines()[0].strip()
        subprocess.run(["nvidia-smi"], check=True)
        if not shutil.which("nvcc"):
            raise RuntimeError("A GPU is visible but nvcc is missing; use a Colab GPU runtime")
print("GPU model:", GPU_MODEL)
'''),
md('C03-guide','''
## C03. Restore the embedded source

The experiment source is carried inside this notebook as a checksummed archive. No repository access, credentials or input data are needed. Every file hash is recomputed and compared with the tree identity before anything runs.
'''),
code('C03-payload',payload_cell),
code('C03','''
archive = base64.b64decode("".join(SOURCE_ARCHIVE), validate=True)
if hashlib.sha256(archive).hexdigest() != SOURCE_ARCHIVE_SHA256:
    raise RuntimeError("Embedded source checksum failed; re-download the notebook")
SOURCE = WORKDIR / "source"
SOURCE.mkdir()
import io
with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
    bundle.extractall(SOURCE, filter="data")
inventory = {str(p.relative_to(SOURCE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCE.rglob("*")) if p.is_file()}
if hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest() != SOURCE_TREE_SHA256:
    raise RuntimeError("Restored source tree identity failed")
print(f"Verified {len(inventory)} source files; tree {SOURCE_TREE_SHA256[:16]}")
'''),
md('C04-guide','''
## C04. Python dependencies

Only missing packages are installed. `python-pptx` is needed for the final deck and is installed at closure.
'''),
code('C04','''
wanted = {"numpy": "numpy>=1.26,<3", "pandas": "pandas>=2.2,<4", "matplotlib": "matplotlib>=3.8,<4"}
missing = [spec for name, spec in wanted.items() if importlib.util.find_spec(name) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *missing], check=True)
sys.path.insert(0, str(SOURCE / "tools"))
try:
    from IPython.display import display
except ImportError:
    display = lambda value: None
'''),
md('C05-guide','''
## C05. Campaign state and the next stage

This cell connects durable storage, reads the ledger and chooses the stage. It stops with instructions when a person must act: approve the freeze, reconnect to a new runtime, or wait for the frozen GPU model.
'''),
code('C05','''
from campaign import Campaign, StopCampaign
if PERSISTENCE == "drive":
    if not IN_COLAB:
        raise RuntimeError('PERSISTENCE="drive" needs Colab; use "directory"')
    from google.colab import drive
    drive.mount("/content/drive")
    STATE = Path("/content/drive/MyDrive/radar-stream-benchmark-v4") / CAMPAIGN_ID
elif PERSISTENCE == "upload":
    STATE = Path("/content/radar-stream-state") / CAMPAIGN_ID
    STATE.mkdir(parents=True, exist_ok=True)
    from google.colab import files
    print("Upload the previous campaign-state ZIP, or press Cancel on the first run.")
    uploaded = files.upload()
    for name in uploaded:
        with zipfile.ZipFile(name) as state_zip:
            state_zip.extractall(STATE)
else:
    STATE = Path(STATE_DIRECTORY)
BACKEND = "cuda" if CUDA_MODE == "cuda" else "cpu_fixture"
C = Campaign(SOURCE, STATE, WORKDIR, BACKEND, SOURCE_TREE_SHA256, approve=APPROVE_FREEZE or None, profile=PROFILE,
             allow_partial=ALLOW_PARTIAL_CLOSE, plan_name="v4-pilot.json" if CUDA_MODE == "cuda" else "v4-rehearsal.json", display=display)
STAGE = C.begin(GPU_MODEL)
if STAGE == "closed":
    print("This campaign is closed. The final ZIP is in", STATE / "final")
'''),
md('C06-guide','''
## C06–C08. Build, environment, tests

Release build for the attached GPU, with per-kernel resources in the build log. The environment record holds device limits, tool versions and binary hashes. CTest includes the device suites; a failure stops every later cell.
'''),
code('C06','C.build()'),
code('C07','C.environment()'),
code('C08','C.ctest()'),
md('C09-guide','''
## C09–C11. Inputs, correctness, supply

**C09** creates the immutable banks in the pilot; confirmation reuses frozen bytes. **C10 (E0)** compares every contract case on every algorithm, return path, block shape, padding and batch size with the CPU reference; any mismatch stops the run and keeps the failing input. The smoke suite then checks the whole flow in about a minute. **C11** replays arrivals with a dummy consumer, because a Host that cannot supply the load must not be read as a GPU limit.
'''),
code('C09','C.banks()\nC.figure("inputs")'),
code('C10','C.correctness()\nC.figure("correctness")\nC.smoke()'),
code('C11','C.replay_check()\nC.figure("supply")'),
md('C13-guide','''
## C13–C14. E1/E2 detection behavior

*Holds fixed:* the integer contract. *Varies:* radius, Pfa, SNR, near targets, background step. Each frame is computed twice from the same power: continuous FP64 and quantized integer. The integer flags from an independent NumPy path must equal the C++ reference, and every frame runs on every CUDA path. Confidence intervals resample frames, not correlated CUTs. The ±15% engineering tolerance and theory-inside-CI are separate findings.
'''),
code('C13','C.functional()'),
code('C14','C.figure("fig01_scene", "fig02_pfa", "fig03_pd", "function_pfa", "function_counts", "function_targets", "function_hetero", "function_maps", "function_paths")'),
md('C15-guide','''
## C15–C19. H1, H2, H3 microbenchmarks

Each suite runs in one process with all pipelines preallocated, so a paired round finishes in seconds and comparison order is shuffled every round. Each exact configuration is gated on every input before timing and rechecked after it.

- **H1:** Direct, 256², r=6, equal 256-thread shapes. Criterion: Δ ≥ 10% with paired 95% interval above zero.
- **H2:** Direct, Shared and SAT64 total GPU time, including both SAT scans and the transpose. The falling SAT/Direct ratio and the 10% gain at 512², r=18 are judged separately.
- **H3:** Full Flag against Compact until the Host list exists, including the count round trip. Artificial flags isolate the output stage; the scene's real density is shown beside them.
'''),
code('C15','C.micro("h1")\nC.figure("fig05_blocks", "h1_detail")'),
code('C16','C.micro("h2")'),
code('C17','C.figure("fig06_local_sum", "h2_grid", "h2_ratio", "h2_stages")'),
code('C18','C.micro("h3")'),
code('C19','C.figure("fig07_compaction", "h3_grid", "h3_stages")'),
md('C20-guide','''
## C20–C22. H4 and H-main capacity

Pilot rules choose block shape, sum path and return path; confirmation reads them from the frozen plan and never reselects. Arrivals are scheduled in advance and never delayed by processing. A load passes when completed-frame p95 ≤ 10 ms and misses ≤ 1% of all scheduled frames, drops and failures included. M=1 and M=4 always run. The final pass and the next integer repeat three times. If the top load passes, M* is reported only as a lower bound.

The timeline runs near capacity and under a burst, because frames cannot overlap at a light load. It is diagnostic and separate from the capacity result.
'''),
code('C20-select','C.micro("integration")\nC.select()\nC.figure("fig04_baseline_stages", "integration_matrix")'),
code('C20','C.capacity_streams()'),
code('C22','C.capacity_stages()\nC.figure("fig09_capacity", "fig10_ablation", "capacity_curves", "capacity_load", "capacity_boundary")'),
code('C21','C.timeline()\nC.figure("fig08_overlap", "timeline_all")'),
md('C23-guide','''
## C23. E8 auxiliaries

Simultaneous arrivals and batch sizes k=1,2,4,8 with a 1 ms collection limit, run in the pilot and `confirm-1`. These stay in `aux/` and never enter the primary verdict. SAT32-mod is measured inside the H2 suite.
'''),
code('C23','C.auxiliary()\nC.figure("aux_burst", "aux_batch")'),
md('C24-guide','''
## C24–C27. Session statistics, audit, figures and evidence

Statistics are computed from raw rounds and cohorts, and Python independently recomputes every C++ replay summary. Missing results stay missing and are never drawn as zero. Figures also appear beside each suite above; all of them, with plotted sources, are in `figures/`. A failed audit stops the bundle. Each finished session writes its evidence ZIP to durable storage.
'''),
code('C24','C.statistics()'),
code('C25','C.audit()'),
code('C26','C.figures()'),
code('C27','''
EVIDENCE = C.finish_session()
if EVIDENCE and IN_COLAB and DOWNLOAD_RESULTS:
    from google.colab import files
    files.download(str(EVIDENCE))
'''),
md('C12-guide','''
## C12. Freeze candidate (pilot only)

The rules select B0–B4, calls per job, input banks, load cap and ladders. They are written as a candidate and printed for review. Run all stops here: confirmation requires you to paste the hash, so the pilot cannot promote itself. Read `pilot-review.json` or bring the pilot ZIP for analysis first.
'''),
code('C12','C.freeze()'),
md('C28-guide','''
## C28. Closure and next step

When `confirm-3` finishes, this cell builds the final evidence: per-session and combined verdicts, the requirement ledger, fig01–fig10 in PNG, SVG and PDF, the ten-slide deck, the filled conclusion sentence and `radar-stream-final-evidence.zip`. Otherwise it tells you what to do next. Verdicts are supported, partially supported, not supported, inconclusive or incomplete, and the 1.5× result is reported as measured, whichever way it falls.
'''),
code('C28','''
if C.ready_to_close():
    if importlib.util.find_spec("pptx") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "python-pptx>=1,<2"], check=True)
    CLOSURE = C.close()
    FINAL = STATE / "final" / "radar-stream-final-evidence.zip"
    print("Final evidence:", FINAL)
    print(json.dumps({k: CLOSURE[k] for k in ("status", "sessions", "verdicts", "incomplete_requirements", "owner_decisions")}, indent=2, ensure_ascii=False))
    if IN_COLAB and DOWNLOAD_RESULTS:
        from google.colab import files
        files.download(str(FINAL))
elif STAGE == "pilot":
    print("Pilot finished. Review it, set APPROVE_FREEZE as printed above, then Run all in a new runtime.")
elif STAGE != "closed":
    print(f"{STAGE} finished. Runtime → Disconnect and delete runtime, reconnect to a GPU, then Run all. Next:", C.next_step()["next"])
if PERSISTENCE == "upload":
    STATE_ZIP = WORKDIR / "campaign-state.zip"
    shutil.make_archive(str(STATE_ZIP.with_suffix("")), "zip", root_dir=STATE)
    if IN_COLAB:
        from google.colab import files
        files.download(str(STATE_ZIP))
if PERSISTENCE == "drive":
    from google.colab import drive
    drive.flush_and_unmount()
'''),
]


def build():
    data,tree=payload()
    return dict(cells=cells(data,tree),metadata=dict(accelerator='GPU',colab=dict(name='radar_stream_validation_v4.ipynb',provenance=[],gpuType='T4'),
                kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python')),nbformat=4,nbformat_minor=5)


def main():
    OUTPUT.write_text(json.dumps(build(),ensure_ascii=False,indent=2)+'\n');print(OUTPUT)


if __name__=='__main__': main()
