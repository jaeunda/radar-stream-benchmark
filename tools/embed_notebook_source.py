"""Embed a committed source snapshot for credential-free, single-file execution.

Run after intentionally choosing the experimental source revision:
    python3 tools/embed_notebook_source.py --ref HEAD
Only Git objects reachable from that revision enter the snapshot; working files and
ignored data are never read into it. This does not create commits or change refs.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', default='HEAD')
    args = parser.parse_args()
    if args.ref.startswith('-'):
        parser.error('Expected a Git reference')
    commit = subprocess.check_output(['git', 'rev-parse', '--verify', args.ref + '^{commit}'], cwd=ROOT, text=True).strip()
    files = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', commit], cwd=ROOT, text=True).splitlines()
    if any(name.startswith(('.private/', '.aws/', '.codex/', '.agents/')) for name in files):
        raise RuntimeError('Source revision includes local-only files')
    with tempfile.TemporaryDirectory() as temporary:
        bundle = Path(temporary)/'source.bundle'
        subprocess.run(['git', 'bundle', 'create', str(bundle), args.ref], cwd=ROOT, check=True)
        data = bundle.read_bytes()
    encoded = base64.b64encode(data).decode('ascii')
    source = '#@title Embedded source snapshot (no edits needed)\n'
    source += f'EMBEDDED_COMMIT = {commit!r}\nEMBEDDED_SHA256 = {hashlib.sha256(data).hexdigest()!r}\n'
    source += 'EMBEDDED_SOURCE = (\n' + ''.join(f'    {line!r}\n' for line in textwrap.wrap(encoded, 100)) + ')\n'
    path = ROOT/'notebooks/radar_stream_benchmark.ipynb'
    notebook = json.loads(path.read_text())
    payload = next(cell for cell in notebook['cells'] if cell['id'] == 'source-payload')
    payload['source'] = source.splitlines(True)
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+'\n')
    print(f'Embedded {commit}: {len(data):,} bytes; SHA-256 {hashlib.sha256(data).hexdigest()}')


if __name__ == '__main__':
    main()
