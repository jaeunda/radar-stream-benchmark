"""Verify original v3 evidence, independently recompute the scene and audit figures.

No archived code is executed and GPU tests are checked from supplied logs only.
"""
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
archive = folder / 'radar-stream-validation-v3-evidence.zip'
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
    independently_computed_sums = []
    independently_computed_flags = []
    for idx, row in enumerate(rows):
        y, x = divmod(idx, w)
        valid = r <= y < h-r and r <= x < w-r
        total = sum(values[yy*w+xx] for yy in range(y-r, y+r+1) for xx in range(x-r, x+r+1)
                    if abs(yy-y) > g or abs(xx-x) > g) if valid else 0
        flag = int(valid and (values[idx] << 32) > a*total)
        assert (int(row['index']), int(row['training_sum']), int(row['flag'])) == (idx, total, flag)
        independently_computed_sums.append(total)
        independently_computed_flags.append(flag)
        if flag:
            candidates.append(idx)
    assert candidates == read_json('candidates.json')
    assert len(candidates) == manifest['candidate_count']
    # V3 source and figure metadata must agree with this public checkout.
    assert env['visualization_revision'] == 'v3'
    viz_script = z.read('visualizations/visualize_v3.py')
    viz_hash = sha(viz_script)
    provenance = json.loads(z.read('visualizations/provenance.json'))
    assert viz_hash == env['visualization_source_sha256'] == provenance['visualization_source_sha256']
    assert viz_hash == sha((root / 'tools/visualize_v3.py').read_bytes())
    assert provenance['v2_notebook_sha256'] == sha((root / 'notebooks/radar_stream_validation_v2.ipynb').read_bytes())
    assert provenance['source_tree_sha256'] == tree_hash
    index = json.loads(z.read('visualizations/index.json'))
    figure_names = [item['name'] for item in index]
    expected_figures = ['01-cfar-window', '02-pipeline', '03-test-outcomes',
                        '04-smoke-maps', '04-smoke-profiles', '04-smoke-sum-agreement']
    assert figure_names == expected_figures
    verified_source_links = 0
    figure_records = []
    from xml.etree import ElementTree
    for item in index:
        name = item['name']
        prefix = 'visualizations/' + name
        meta = json.loads(z.read(prefix + '.meta.json'))
        assert meta == item
        assert meta['plotting_source_sha256'] == viz_hash
        assert meta['gpu'] == env['gpu'] and meta['session'] == 'session-1'
        assert meta['data_file'] == name + '.data.json'
        json.loads(z.read(prefix + '.data.json'))
        for source in meta['sources']:
            path = source['path']
            if '/artifacts/' in path:
                actual = sha(z.read(path.split('/artifacts/', 1)[1]))
            else:
                matches = [digest for file, digest in inventory.items() if path.endswith('/' + file)]
                assert len(matches) == 1, path
                actual = matches[0]
            assert source['sha256'] == actual, path
            verified_source_links += 1
        png = z.read(prefix + '.png')
        assert png[:8] == b'\x89PNG\r\n\x1a\n' and png[12:16] == b'IHDR'
        width, height = struct.unpack('>II', png[16:24])
        assert width > 0 and height > 0
        svg = ElementTree.fromstring(z.read(prefix + '.svg'))
        assert svg.tag == '{http://www.w3.org/2000/svg}svg'
        figure_records.append(dict(name=name, png_width=width, png_height=height,
                                   png_sha256=sha(png), svg_sha256=sha(z.read(prefix + '.svg'))))
        # Attach convenient figure copies while keeping the original ZIP immutable.
        for suffix in ('.png', '.svg', '.data.json', '.meta.json'):
            target = folder / 'visualizations' / (name + suffix)
            target.parent.mkdir(exist_ok=True)
            data = z.read(prefix + suffix)
            if target.exists():
                assert target.read_bytes() == data, 'Attached figure differs: ' + str(target)
            else:
                target.write_bytes(data)
    for file in ('index.json', 'provenance.json'):
        target = folder / 'visualizations' / file
        data = z.read('visualizations/' + file)
        if target.exists(): assert target.read_bytes() == data
        else: target.write_bytes(data)
    def matrix(flat):
        return [flat[i:i+w] for i in range(0, len(flat), w)]
    valid_flags = [int(r <= i//w < h-r and r <= i%w < w-r) for i in range(h*w)]
    maps = json.loads(z.read('visualizations/04-smoke-maps.data.json'))
    assert maps['power'] == matrix(list(values))
    assert maps['training_sum'] == matrix(independently_computed_sums)
    assert maps['flags'] == maps['oracle_flags'] == matrix(independently_computed_flags)
    assert maps['valid'] == matrix(valid_flags)
    assert maps['oracle_sum_difference'] == matrix([0] * (h*w))
    assert (maps['coefficient'], maps['guard'], maps['training']) == (a, g, r-g)
    assert maps['truth_yx'] is None and maps['recorded_counts'] is None
    profiles = json.loads(z.read('visualizations/04-smoke-profiles.data.json'))
    assert profiles == dict(row=h//2, candidates=candidates, sum_mismatches=0)
    agreement = json.loads(z.read('visualizations/04-smoke-sum-agreement.data.json'))
    assert agreement == dict(valid=matrix(valid_flags), sum_difference=matrix([0] * (h*w)))
    geometry = json.loads(z.read('visualizations/01-cfar-window.data.json'))
    window = [[0 if y == x == 0 else 1 if abs(y) <= g and abs(x) <= g else 2
               for x in range(-r, r+1)] for y in range(-r, r+1)]
    assert geometry == dict(window=window, guard=g, outer_radius=r)
    pipeline = json.loads(z.read('visualizations/02-pipeline.data.json'))
    assert len(pipeline['stages']) == 5 and pipeline['stages'][0] == 'uint16 power map'
    assert pipeline['stages'][-1] == 'Ordered Host list'
    outcomes = json.loads(z.read('visualizations/03-test-outcomes.data.json'))
    assert outcomes['tests'] == tests and outcomes['outcomes'] == ['Passed'] * 8
    assert sum(n.endswith('.png') for n in names) == 6
    assert sum(n.endswith('.svg') for n in names) == 6
    assert not any(n.endswith('.html') for n in names)
    assert not any(n.startswith(('functional/', 'functional-cuda/', 'pilot/', 'confirm/')) for n in names)
    report = dict(status='passed', scope='archive integrity, provenance, correctness and visualization evidence',
                  archive_sha256=sha(archive.read_bytes()), archive_bytes=archive.stat().st_size,
                  started_utc=env['started_utc'], finished_utc=env['finished_utc'],
                  checksum_files_verified=len(checksums), source_files_verified=len(inventory),
                  overlay_files_matching_checkout=len(overlay['files']), source_tree_sha256=tree_hash,
                  visualization_source_sha256=viz_hash, figure_source_links_verified=verified_source_links,
                  figures=figure_records, independently_verified_figure_data=True,
                  recorded_ctest_passed=tests, independently_verified_scene_cells=h*w,
                  valid_cuts=sum(valid_flags), candidate_count=len(candidates), gpu=env['gpu'], performance_valid=False,
                  limitations=['GPU tests were checked from supplied logs, not rerun locally.',
                               'Executable hashes are recorded; executable files are not included in the ZIP.',
                               'Functional, pilot and confirmation experiment outputs are absent.',
                               'Six figures visualize conceptual geometry, recorded test outcomes and CPU smoke data; no GPU performance result is supplied.'])
(folder / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
(folder / (archive.name + '.sha256')).write_text(report['archive_sha256'] + '  ' + archive.name + '\n')
print(json.dumps(report, indent=2))
