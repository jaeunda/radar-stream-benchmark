"""Verify this evidence without executing archived code or analyzing results."""
import subprocess
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import struct
import tarfile
import zipfile

EVIDENCE_COMMIT = '2087d123b8a2e7805fa2f2b83be0bd1c30187af0'


def sha(data):
    return hashlib.sha256(data).hexdigest()


folder = Path(__file__).resolve().parent
archive = folder / 'radar-stream-validation-v2-evidence.zip'
with zipfile.ZipFile(archive) as z:
    names = z.namelist()
    assert len(names) == len(set(names)), 'Duplicate ZIP members'
    assert all(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts for n in names)
    assert z.testzip() is None, 'ZIP CRC failure'
    checksums = json.loads(z.read('checksums.json'))
    assert set(names) == set(checksums) | {'checksums.json'}
    assert all(sha(z.read(n)) == digest for n, digest in checksums.items())
    env = json.loads(z.read('environment.json'))
    overlay = json.loads(z.read('validation-overlay.json'))
    inventory = json.loads(z.read('source-files.sha256.json'))
    tree_hash = sha(json.dumps(inventory, sort_keys=True).encode())
    assert tree_hash == overlay['source_tree_sha256'] == env['source_tree_sha256']
    assert overlay['base_commit'] == env['source_commit']
    assert overlay['files'] == env['source_patch_sha256']
    assert all(inventory[n] == digest for n, digest in overlay['files'].items())
    with tarfile.open(fileobj=io.BytesIO(z.read('source.tar.gz')), mode='r:gz') as tar:
        members = tar.getmembers()
        assert len(members) == len(inventory)
        assert {m.name for m in members} == set(inventory)
        assert all(m.isfile() for m in members)
        assert all(sha(tar.extractfile(m).read()) == inventory[m.name] for m in members)
    root = folder.parents[1]
    # Later revisions replace these paths, so the identity check reads the recording commit.
    assert all(sha(subprocess.check_output(['git', 'show', f'{EVIDENCE_COMMIT}:{n}'], cwd=root)) == digest for n, digest in overlay['files'].items()), 'Overlay differs from recording commit'
    log = z.read('ctest.log').decode()
    tests = re.findall(r'"([^"\n]+)" start time:', log)
    assert len(tests) == 8 and log.count('Test Passed.') == 8
    assert {'cuda_direct', 'cuda_pipeline'} <= set(tests)
    assert '100% tests passed, 0 tests failed out of 8' in z.read('notebook.log').decode()
    assert env['cuda_selected'] is True
    for key in ('cpu_scene_validation', 'cuda_direct_validation', 'cuda_pipeline_validation'):
        assert env[key] == 'passed'
    assert env['performance_valid'] is False
    scene = next(n.rsplit('/', 1)[0] for n in names if n.endswith('/manifest.json'))
    def read_json(name):
        return json.loads(z.read(scene + '/' + name))
    manifest = read_json('manifest.json')
    config = read_json('config.json')
    assert manifest['status'] == 'passed' and manifest['mismatches'] == 0
    assert manifest['performance_valid'] is False
    assert manifest['git_commit'] == env['source_commit']
    assert manifest['binary_sha256'] == env['binary_sha256']['radar_bench']
    for field, name in [('config_sha256', 'config.json'), ('input_sha256', 'scene.bin'), ('result_sha256', 'reference.csv')]:
        assert manifest[field] == sha(z.read(scene + '/' + name))
    assert env['config_sha256'] == manifest['config_sha256']
    h, w = config['input']['height'], config['input']['width']
    values = struct.unpack(f'<{h*w}H', z.read(scene + '/scene.bin'))
    rows = list(csv.DictReader(io.StringIO(z.read(scene + '/reference.csv').decode())))
    assert len(rows) == manifest['checked_cells'] == h*w
    f = config['cfar']
    g, r, a = f['guard_radius'], f['guard_radius'] + f['training_width'], f['coefficient']
    assert a == manifest['coefficient']
    candidates = []
    for idx, row in enumerate(rows):
        y, x = divmod(idx, w)
        valid = r <= y < h-r and r <= x < w-r
        total = sum(values[yy*w+xx] for yy in range(y-r, y+r+1) for xx in range(x-r, x+r+1)
                    if abs(yy-y) > g or abs(xx-x) > g) if valid else 0
        flag = int(valid and (values[idx] << 32) > a*total)
        assert (int(row['index']), int(row['training_sum']), int(row['flag'])) == (idx, total, flag)
        if flag:
            candidates.append(idx)
    assert candidates == read_json('candidates.json')
    assert len(candidates) == manifest['candidate_count']
    report = dict(status='passed', scope='archive integrity, provenance and correctness evidence only',
                  archive_sha256=sha(archive.read_bytes()), archive_bytes=archive.stat().st_size,
                  checksum_files_verified=len(checksums), source_files_verified=len(inventory),
                  overlay_files_matching_checkout=len(overlay['files']), source_tree_sha256=tree_hash,
                  recorded_ctest_passed=tests, independently_verified_scene_cells=h*w,
                  gpu=env['gpu'], performance_valid=False,
                  limitations=['GPU tests were checked from supplied logs, not rerun locally.',
                               'Executable hashes are recorded; executable files are not included in the ZIP.',
                               'Functional, pilot and confirmation experiment outputs are absent.'])
(folder / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
(folder / (archive.name + '.sha256')).write_text(report['archive_sha256'] + '  ' + archive.name + '\n')
print(json.dumps(report, indent=2))
