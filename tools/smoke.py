"""Generate and validate one CPU scene; never produce performance claims."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import struct
import subprocess
from datetime import datetime, timezone
from config import load


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--binary', type=Path, default=Path('build/cpu/radar_bench'))
    p.add_argument('--config', type=Path, default=Path('configs/smoke.json'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    config = load(args.config)
    if config['profile'] != 'smoke':
        raise ValueError('This runner only implements smoke validation')
    args.out.mkdir(parents=True, exist_ok=False)
    h, w = config['input']['height'], config['input']['width']
    f = config['cfar']
    g, t, a = f['guard_radius'], f['training_width'], f['coefficient']
    rng = random.Random(config['seed'])
    values, clipped = [], 0
    for _ in range(h*w):
        power = (rng.gauss(0,1)**2 + rng.gauss(0,1)**2)/2
        q = math.floor(128*power+0.5)
        clipped += q > 65535
        values.append(min(q,65535))
    bank = args.out/'scene.bin'
    bank.write_bytes(struct.pack(f'<{h*w}H', *values))
    result = args.out/'reference.csv'
    subprocess.run([str(args.binary.resolve()), 'reference', *map(str,(h,w,g,t,a)), str(bank), str(result)], check=True)
    rows = list(csv.DictReader(result.open()))
    # An independent summed-area implementation checks every direct sum and flag.
    sat = [[0]*(w+1) for _ in range(h+1)]
    for y in range(h):
        for x in range(w):
            sat[y+1][x+1] = values[y*w+x]+sat[y][x+1]+sat[y+1][x]-sat[y][x]
    def box(y,x,r):
        return sat[y+r+1][x+r+1]-sat[y-r][x+r+1]-sat[y+r+1][x-r]+sat[y-r][x-r]
    if len(rows) != h*w:
        raise ValueError('Incomplete result')
    indices = []
    for idx, row in enumerate(rows):
        y,x = divmod(idx,w)
        valid = g+t <= y < h-g-t and g+t <= x < w-g-t
        total = box(y,x,g+t)-box(y,x,g) if valid else 0
        flag = int(valid and (values[idx]<<32) > a*total)
        if (int(row['index']),int(row['training_sum']),int(row['flag'])) != (idx,total,flag):
            raise ValueError(f'Reference mismatch at {idx}')
        if flag:
            indices.append(idx)
    (args.out/'candidates.json').write_text(json.dumps(indices)+'\n')
    (args.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    def git(*command):
        proc = subprocess.run(['git',*command],text=True,capture_output=True)
        return proc.stdout.strip() if proc.returncode == 0 else None
    manifest = dict(status='passed', profile='smoke', backend='cpu', performance_valid=False,
                    utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                    platform=platform.platform(), git_commit=git('rev-parse','HEAD'),
                    git_dirty=bool(git('status','--porcelain')), config_sha256=sha(args.config),
                    binary_sha256=sha(args.binary), input_sha256=sha(bank), result_sha256=sha(result),
                    generator='Python random.Random + two Gaussian components; quantized little-endian uint16',
                    coefficient=a, clipping_count=clipped, clipping_fraction=clipped/(h*w),
                    checked_cells=h*w, mismatches=0, candidate_count=len(indices), gpu=None)
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__ == '__main__':
    main()
