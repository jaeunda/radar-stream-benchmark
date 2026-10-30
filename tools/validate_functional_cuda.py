"""Validate every saved functional frame on all CUDA algorithms and return paths."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def run(folder,binary,out):
    out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((folder/'manifest.json').read_text());size=manifest['size']
    rows=list(csv.DictReader((folder/'frames.csv').read_text().splitlines()))
    records=[]
    for condition in sorted({int(r['condition']) for r in rows}):
        group=[r for r in rows if int(r['condition'])==condition]
        with tempfile.TemporaryDirectory() as temp:
            bank=Path(temp)/'bank.bin'
            with bank.open('wb') as f:
                for row in group:
                    path=folder/'inputs'/f"{condition:02d}-{int(row['frame']):04d}.u16"
                    data=path.read_bytes()
                    if hashlib.sha256(data).hexdigest()!=row['quantized_sha256']:
                        raise ValueError('Functional input checksum mismatch')
                    f.write(data)
            for algorithm in ('direct','shared','sat64'):
                for output in ('flags_cpu','compact'):
                    name=f'c{condition:02d}-{algorithm}-{output}'
                    result=out/(name+'.csv')
                    cmd=[binary,'validate',size,size,2,group[0]['training'],group[0]['coefficient'],algorithm,output,32,8,0,1,bank,result,1,1,manifest['seed'],3]
                    process=subprocess.run(list(map(str,cmd)),text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                    (out/(name+'.log')).write_text(process.stdout);process.check_returncode()
                    actual=list(csv.DictReader(result.read_text().splitlines()))
                    if len(actual)!=len(group) or any(int(r['mismatches']) for r in actual):raise RuntimeError('Incomplete functional GPU validation')
                    records.append(dict(condition=condition,algorithm=algorithm,output=output,frames=len(group),
                        sha256=hashlib.sha256(result.read_bytes()).hexdigest(),file=result.name))
        print(f'Functional condition {condition}: all CUDA paths agree',flush=True)
    (out/'manifest.json').write_text(json.dumps(dict(status='passed',performance_valid=False,
        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),source_frames_sha256=hashlib.sha256((folder/'frames.csv').read_bytes()).hexdigest(),records=records),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--functional',type=Path,required=True);p.add_argument('--binary',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();run(a.functional,a.binary,a.out)
