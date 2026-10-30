"""Recompute a correctness bundle without regenerating its random input.

This analysis deliberately produces no performance or population Pfa estimates.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import struct
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def analyze(path):
    archive_hash = digest(path.read_bytes())
    if path.with_suffix('.zip.sha256').read_text().split()[0] != archive_hash:
        raise ValueError('Archive checksum mismatch')
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or z.testzip() is not None:
            raise ValueError('Duplicate members or corrupt archive')
        checksums = json.loads(z.read('checksums.json'))
        if set(checksums) != set(names) - {'checksums.json'}:
            raise ValueError('Incomplete checksum inventory')
        for name, expected in checksums.items():
            if digest(z.read(name)) != expected:
                raise ValueError(f'Checksum mismatch: {name}')
        scenes = [n.rsplit('/', 1)[0] for n in names if n.endswith('/scene.bin')]
        if len(scenes) != 1:
            raise ValueError('Expected exactly one smoke scene')
        scene = scenes[0]
        config = json.loads(z.read(f'{scene}/config.json'))
        manifest = json.loads(z.read(f'{scene}/manifest.json'))
        environment = json.loads(z.read('environment.json'))
        candidates = json.loads(z.read(f'{scene}/candidates.json'))
        h, w = config['input']['height'], config['input']['width']
        g, t = config['cfar']['guard_radius'], config['cfar']['training_width']
        a, pfa = config['cfar']['coefficient'], config['cfar']['pfa']
        r = g + t
        n = (2*r+1)**2 - (2*g+1)**2
        coefficient = math.floor(math.expm1(-math.log(pfa)/n)*2**32 + .5)
        if coefficient != a:
            raise ValueError('Coefficient mismatch')
        values = struct.unpack(f'<{h*w}H', z.read(f'{scene}/scene.bin'))
        rows = list(csv.DictReader(io.StringIO(z.read(f'{scene}/reference.csv').decode())))
        if len(rows) != h*w:
            raise ValueError('Incomplete output')
        # Independent prefix sums; do not call the C++ implementation or smoke.py.
        sat = [[0]*(w+1) for _ in range(h+1)]
        for y in range(h):
            for x in range(w):
                sat[y+1][x+1] = values[y*w+x]+sat[y][x+1]+sat[y+1][x]-sat[y][x]

        def box(y, x, radius):
            return (sat[y+radius+1][x+radius+1] - sat[y-radius][x+radius+1]
                    - sat[y+radius+1][x-radius] + sat[y-radius][x-radius])

        expected_candidates, sums, margins = [], [], []
        for idx, row in enumerate(rows):
            y, x = divmod(idx, w)
            valid = r <= y < h-r and r <= x < w-r
            total = box(y, x, r)-box(y, x, g) if valid else 0
            flag = int(valid and (values[idx] << 32) > a*total)
            if tuple(int(row[k]) for k in ('index', 'training_sum', 'flag')) != (idx, total, flag):
                raise ValueError(f'Output mismatch at {idx}')
            if valid:
                sums.append(total)
                margins.append(((values[idx] << 32)-a*total, idx))
            if flag:
                expected_candidates.append(idx)
        if candidates != expected_candidates:
            raise ValueError('Candidate list mismatch')
        valid_count = len(sums)
        largest_margin, closest_idx = max(margins)
        if manifest['candidate_count'] != len(candidates) or manifest['checked_cells'] != h*w:
            raise ValueError('Manifest count mismatch')
        for record in (environment, manifest):
            if record['performance_valid'] is not False:
                raise ValueError('Expected correctness-only evidence')
        return {
            'archive_sha256': archive_hash,
            'analysis_script_sha256': digest(Path(__file__).read_bytes()),
            'archive_member_count': len(names),
            'verified_payload_hash_count': len(checksums),
            'source_commit': environment['source_commit'],
            'gpu': environment['gpu'],
            'scene': scene,
            'input_sha256': digest(z.read(f'{scene}/scene.bin')),
            'shape': [h, w], 'seed': config['seed'],
            'guard_radius': g, 'training_width': t, 'radius': r,
            'training_cells_per_cut': n, 'coefficient': a,
            'checked_cells': h*w, 'valid_cuts': valid_count,
            'border_cells': h*w-valid_count, 'mismatches': 0,
            'candidate_count': len(candidates),
            'observed_noise_flag_fraction': len(candidates)/valid_count,
            'population_pfa_validated': False, 'pd': None,
            'input_min': min(values), 'input_max': max(values),
            'input_mean': statistics.mean(values),
            'training_sum_min': min(sums), 'training_sum_max': max(sums),
            'training_sum_mean': statistics.mean(sums),
            'largest_cut_minus_threshold': largest_margin/2**32,
            'closest_to_detection_index': closest_idx,
            'clipping_count_recorded': manifest['clipping_count'],
            'clipping_count_independently_recoverable_from_quantized_bytes': False,
            'design_pfa': pfa,
            'illustrative_expected_count_at_design_pfa': valid_count*pfa,
            'illustrative_poisson_zero_probability': math.exp(-valid_count*pfa),
            'poisson_caveat': 'Illustration only: quantization changes Pfa and overlapping windows correlate flags.',
            'performance_valid': False,
            'kernel_time_ms': None, 'latency_p95_ms': None,
            'deadline_miss_rate': None, 'capacity': None,
        }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.archive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
