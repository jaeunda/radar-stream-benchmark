"""E1/E2: independent complex Gaussian frames, C++ integer detections, frame bootstrap.

No GPU performance claims. Retains continuous/quantized input bytes and per-frame
counts. The integral floating oracle is deliberately separate from C++ direct sums.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import shutil


def sums(power, h, w, r):
    sat = [[0.0]*(w+1) for _ in range(h+1)]
    for y in range(h):
        running = 0.0
        for x in range(w):
            running += power[y*w+x]
            sat[y+1][x+1] = sat[y][x+1] + running
    result = [0.0]*(h*w)
    for y in range(r,h-r):
        for x in range(r,w-r):
            result[y*w+x] = (sat[y+r+1][x+r+1]-sat[y-r][x+r+1])-(sat[y+r+1][x-r]-sat[y-r][x-r])
    return result


def interval(values, seed=42):
    rng=random.Random(seed)
    means=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(2000))
    return [means[49],means[1949]]


def run(binary,out,frames=200,size=256,seed=20261030):
    if frames<2 or size<40: raise ValueError('Need >=2 frames and size>=40')
    out.mkdir(parents=True,exist_ok=False)
    provenance=out/'provenance';provenance.mkdir()
    shutil.copy2(binary,provenance/'radar_bench')
    root=Path(__file__).resolve().parents[1]
    for name in ('tools/functional.py','src/reference.cpp','src/main.cpp','include/rsb/types.hpp','include/rsb/detection_rule.hpp','CMakeLists.txt'):
        dest=provenance/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/name,dest)
    (provenance/'sha256.json').write_text(json.dumps({str(p.relative_to(provenance)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in provenance.rglob('*') if p.is_file()},indent=2)+'\n')
    bank=out/'inputs'; bank.mkdir()
    rng=random.Random(seed); rows=[]
    conditions=[('pfa',t,pfa,None) for t in (1,4,8,16) for pfa in (1e-3,1e-4)]
    conditions += [('pd',4,1e-4,snr) for snr in (0,5,10,15,20,25)]
    for condition,(suite,t,pfa,snr) in enumerate(conditions):
        r=2+t; n=(2*r+1)**2-25; coef=math.expm1(-math.log(pfa)/n)
        a=math.floor(2**32*coef+0.5); valid=(size-2*r)**2
        for frame in range(frames):
            power=[]
            target=(size//2)*size+size//2
            for i in range(size*size):
                real,imag=rng.gauss(0,1)/math.sqrt(2),rng.gauss(0,1)/math.sqrt(2)
                if suite=='pd' and i==target: real+=math.sqrt(10**(snr/10))
                power.append(real*real+imag*imag)
            raw=[math.floor(128*x+0.5) for x in power]
            quant=[min(x,65535) for x in raw]
            name=f'{condition:02d}-{frame:04d}'
            qpath=bank/(name+'.u16'); qpath.write_bytes(struct.pack(f'<{len(quant)}H',*quant))
            ppath=bank/(name+'.f64'); ppath.write_bytes(struct.pack(f'<{len(power)}d',*power))
            with tempfile.TemporaryDirectory() as tmp:
                result=Path(tmp)/'result.csv'
                subprocess.run([str(binary.resolve()),'reference',str(size),str(size),'2',str(t),str(a),str(qpath),str(result)],check=True,stdout=subprocess.DEVNULL)
                integer=[int(row['flag']) for row in csv.DictReader(result.read_text().splitlines())]
            outer,inner=sums(power,size,size,r),sums(power,size,size,2)
            continuous=[int(r<=i//size<size-r and r<=i%size<size-r and power[i]>coef*(outer[i]-inner[i])) for i in range(size*size)]
            row=dict(suite=suite,condition=condition,frame=frame,training=t,pfa=pfa,snr_db=snr,
                     coefficient=a,valid_cuts=valid,continuous_count=sum(continuous),quantized_count=sum(integer),
                     candidate_disagreement=sum(x!=y for x,y in zip(continuous,integer)),
                     continuous_pd=continuous[target] if suite=='pd' else '',quantized_pd=integer[target] if suite=='pd' else '',
                     clipping_count=sum(x>65535 for x in raw),clipping_fraction=sum(x>65535 for x in raw)/len(raw),
                     quantized_sha256=hashlib.sha256(qpath.read_bytes()).hexdigest(),continuous_sha256=hashlib.sha256(ppath.read_bytes()).hexdigest())
            rows.append(row)
        print(f'{suite} t={t} pfa={pfa} snr={snr}: {frames} independent frames',flush=True)
    with (out/'frames.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summaries=[]
    for condition in range(len(conditions)):
        group=[x for x in rows if x['condition']==condition]
        for kind in ('continuous','quantized'):
            values=[x[kind+'_count']/x['valid_cuts'] if x['suite']=='pfa' else x[kind+'_pd'] for x in group]
            summaries.append(dict(condition=condition,kind=kind,mean=sum(values)/len(values),ci95=interval(values)))
    (out/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    (out/'manifest.json').write_text(json.dumps(dict(seed=seed,frames_per_condition=frames,size=size,
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),performance_valid=False,
        resampling_unit='independent frame',complete_design_sample=frames>=200),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,default=Path('build/cpu/radar_bench'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=int,default=200)
    p.add_argument('--size',type=int,default=256)
    p.add_argument('--seed',type=int,default=20261030)
    a=p.parse_args(); run(a.binary,a.out,a.frames,a.size,a.seed)
