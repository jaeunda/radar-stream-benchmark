"""Experiment context: the exact binary, exit-code gates, raw files and hashes."""
import gzip
import hashlib
import json
import random
import shutil
import subprocess
from pathlib import Path

EXIT={2:'configuration error',3:'correctness failure',4:'CUDA or execution failure',5:'result writing failure'}


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): digest.update(block)
    return digest.hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)


def read_json(path): return json.loads(Path(path).read_text())


def gzip_file(path):
    path=Path(path);target=path.with_suffix(path.suffix+'.gz')
    with path.open('rb') as a, gzip.open(target,'wb',compresslevel=6) as b: shutil.copyfileobj(a,b)
    path.unlink();return target


def read_csv(path):
    import csv
    path=Path(path)
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f: return list(csv.DictReader(f))


class Context:
    def __init__(self,binary,plan,banks,log,session_seed):
        self.binary,self.plan,self.banks,self.log=Path(binary),plan,Path(banks),Path(log)
        self.rng=random.Random(session_seed);self.warnings=[]

    def bank(self,size): return self.banks/f'bank-{size}.bin'

    def execute(self,*args,echo=False):
        command=[str(self.binary),*map(str,args)];lines=[]
        with self.log.open('a') as log, subprocess.Popen(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as process:
            log.write('+ '+' '.join(command)+'\n')
            for line in process.stdout:
                log.write(line);lines.append(line)
                if echo: print(line,end='',flush=True)
            code=process.wait();log.write(f'[exit {code}]\n')
        if code:
            reason=EXIT.get(code,'unexpected exit')
            raise RuntimeError(f"radar_bench {args[0]}: {reason} ({code}): {''.join(lines).strip()[-400:]}")
        return ''.join(lines)
