"""CUDA experiment orchestration. Raw rounds/trials remain separate by session.

No CPU fallback. Confirmation requires an externally frozen plan with pilot evidence.
This runner implements timing matrices and replay of explicit load points; it does
not infer a capacity boundary from an untested load or mark three sessions complete.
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
import platform
from datetime import datetime, timezone
from copy import deepcopy
from pilot_selection import select_stages, next_boundary_load
from summarize_trials import summarize, capacity


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bank(path,size,seed,frames):
    rng=random.Random(seed); clipped=0
    targets={(size//4,size//4):10,(size//4,3*size//4):15,
             (3*size//4,size//4):20,(3*size//4,3*size//4):25}
    with path.open('wb') as f:
        for _ in range(frames):
            values=[]
            for y in range(size):
                for x in range(size):
                    real,imag=rng.gauss(0,1)/math.sqrt(2),rng.gauss(0,1)/math.sqrt(2)
                    if (y,x) in targets: real+=math.sqrt(10**(targets[y,x]/10))
                    q=math.floor(128*(real*real+imag*imag)+0.5)
                    clipped+=q>65535; values.append(min(q,65535))
            f.write(struct.pack(f'<{size*size}H',*values))
    return dict(sha256=sha(path),clipping_count=clipped,frames=frames,
                targets=[dict(y=y,x=x,snr_db=s) for (y,x),s in targets.items()])


def matrix():
    def config(suite,size=256,t=4,algorithm='direct',bx=16,by=16,pad=0,output='flags_cpu',streams=1):
        return dict(suite=suite,size=size,training=t,algorithm=algorithm,bx=bx,by=by,padding=pad,output=output,streams=streams)
    rows=[]
    for size in (256,512):
        for bx,by in ((16,16),(32,8),(8,32)): rows.append(config('E3',size,bx=bx,by=by))
    for size in (128,256,512,1024):
        for t in (1,4,8,16):
            for algorithm in ('direct','shared','sat64'):
                rows.append(config('E4',size,t,algorithm,bx=32,by=8))
    for size in (256,512,1024):
        for output in ('flags_cpu','compact'): rows.append(config('E5_actual_scene',size,output=output))
    for size in (256,512,1024):
        for density in (0,.0001,.001,.01,.05,.25,1):
            for layout in ('random','clustered'):
                for output in ('flags_cpu','compact'):
                    row=config('E5_density',size,output=output)
                    row.update(density=density,layout=layout); rows.append(row)
    for algorithm in ('direct','shared','sat64'):
        for bx,by in ((16,16),(32,8),(8,32)):
            for output in ('flags_cpu','compact'):
                rows.append(config('integration',algorithm=algorithm,bx=bx,by=by,output=output))
    for algorithm in ('shared','sat64'):
        for pad in (0,1): rows.append(config('padding',algorithm=algorithm,bx=32,by=8,pad=pad))
    return rows


def validate_plan(plan):
    if any(plan.get('coefficients',{}).get(str(t)) != math.floor(math.expm1(-math.log(1e-4)/((2*(2+t)+1)**2-25))*2**32+.5) for t in (1,4,8,16)):
        raise ValueError('Missing or incorrect frozen coefficients')
    if plan['profile'] not in ('pilot','confirm'): raise ValueError('Invalid profile')
    if not plan['loads'] or min(plan['loads'])<1 or max(plan['loads'])<4: raise ValueError('Load cap must include M=4')
    if plan['rounds']<1 or plan['calls']<1 or plan['bank_frames']<1: raise ValueError('Invalid repetitions')
    if plan['profile']=='confirm':
        if not plan.get('frozen') or not plan.get('pilot_evidence_sha256'):
            raise ValueError('Confirmation requires frozen pilot selection and evidence hash')
        if plan['rounds']<30 or plan['duration_s']!=60 or plan['boundary_repeats']<3:
            raise ValueError('Confirmation must retain design repetitions/duration')
        if not all(k in plan.get('ablation',{}) for k in ('B0','B1','B2','B3','B4')):
            raise ValueError('Freeze B0–B4 before confirmation')
    if plan.get('ablation'):
        b=plan['ablation']['B0']
        if (b['algorithm'],b['bx'],b['by'],b['output'],b['streams'])!=('direct',16,16,'flags_cpu',1):
            raise ValueError('B0 baseline changed')
    if plan['duration_s']<=0 or plan['boundary_repeats']<3: raise ValueError('Invalid duration or boundary repeats')
    for c in plan['matrix']+list(plan.get('ablation',{}).values()):
        if c['size'] not in (128,256,512,1024) or c['training'] not in (1,4,8,16): raise ValueError('Unsupported input')
        if c['algorithm'] not in ('direct','shared','sat64') or c['output'] not in ('flags_cpu','compact'): raise ValueError('Unsupported path')
        if c['streams'] not in (1,2,4): raise ValueError('Unsupported streams')
        if c['bx']*c['by']!=256 or (c['bx'],c['by']) not in ((8,32),(16,16),(32,8)) or c['padding'] not in (0,1): raise ValueError('Unsupported shape or padding')
        if c['suite']=='E5_density' and (c['density'] not in (0,.0001,.001,.01,.05,.25,1) or c['layout'] not in ('random','clustered')): raise ValueError('Invalid density/layout')


def run(args):
    plan=json.loads(args.plan.read_text()); validate_plan(plan)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
    args.out.mkdir(parents=True,exist_ok=False)
    # A passing exact-build CUDA suite is mandatory before measurement.
    gate=subprocess.run(['ctest','--test-dir',str(args.binary.parent),'--output-on-failure','--no-tests=error'],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (args.out/'ctest.log').write_text(gate.stdout); gate.check_returncode()
    listing=subprocess.check_output(['ctest','--test-dir',str(args.binary.parent),'-N'],text=True)
    if 'cuda_pipeline' not in listing or 'cuda_direct' not in listing: raise RuntimeError('CUDA tests absent')
    (args.out/'plan.json').write_bytes(args.plan.read_bytes())
    manifest=dict(session=args.session,utc=datetime.now(timezone.utc).isoformat(),gpu=gpu,platform=platform.platform(),
                  binary_sha256={p.name:sha(p) for p in (args.binary,args.binary.parent/'radar_return')},plan_sha256=sha(args.plan),performance_valid=False,status='running',banks={})
    sizes={c['size'] for c in plan['matrix']}|{c['size'] for c in plan.get('ablation',{}).values()}
    for size in sorted(sizes): manifest['banks'][str(size)]=bank(args.out/f'bank-{size}.bin',size,plan['seed']+size,plan['bank_frames'])
    def save(): (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    root=Path(__file__).resolve().parents[1]
    source_paths=[p for folder in ('src','include','tools','configs','tests') for p in (root/folder).rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts]
    source_paths += [root/'CMakeLists.txt']
    manifest['source_sha256']={str(p.relative_to(root)):sha(p) for p in sorted(source_paths)}
    if plan['profile']=='confirm':
        if plan.get('source_sha256') != manifest['source_sha256']:
            raise RuntimeError('Source differs from the frozen pilot build')
        if plan.get('required_gpu_model') != gpu.split(',')[0]:
            raise RuntimeError('GPU model differs from frozen confirmation plan')
        if plan.get('bank_sha256') != {k:v['sha256'] for k,v in manifest['banks'].items()}:
            raise RuntimeError('Confirmation input bank differs from frozen bytes')
    manifest['measurement_warnings']=[]
    save(); records=[]
    rng=random.Random(plan['seed'])
    def execute(c,mode,load,extent,name):
        print(f"[{plan['profile']}] {name}: {mode}, load/calls={load}, duration/rounds={extent}",flush=True)
        size,t=c['size'],c['training']; n=(2*(2+t)+1)**2-25
        a=plan['coefficients'][str(t)]
        dest=args.out/(name+'.csv')
        cmd=[args.binary,'micro' if mode=='calibration' else mode,size,size,2,t,a,c['algorithm'],c['output'],c['bx'],c['by'],c['padding'],c['streams'],args.out/f'bank-{size}.bin',dest,load,extent,plan['seed'],3]
        if c['suite']=='E5_density':
            cmd=[args.binary.parent/'radar_return',size,c['density'],c['layout'],c['output'],load,extent,plan['seed'],dest]
        result=subprocess.run(list(map(str,cmd)),text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=max(600,extent+120))
        (args.out/(name+'.log')).write_text(result.stdout); result.check_returncode()
        if mode=='micro':
            raw=list(csv.DictReader(dest.read_text().splitlines()))
            metric='host_ms' if c['suite'].startswith('E5') else 'detection_ms'
            if any(float(r[metric])*int(r['calls'])<10 for r in raw):
                manifest['measurement_warnings'].append(name+': round interval below 10ms; increase calls during pilot')
                if plan['profile']=='confirm': raise RuntimeError('Frozen round interval is too short')
        record=dict(file=dest.name,sha256=sha(dest),configuration=c,load=load,mode=mode,extent=extent)
        resource=Path(str(dest)+'.resources.json')
        if resource.exists():record['resources']=dict(file=resource.name,sha256=sha(resource))
        records.append(record)
        (args.out/'records.json').write_text(json.dumps(records,indent=2)+'\n')
        return dest
    try:
        calls_by_config=dict(plan.get('calls_by_config',{}))
        if plan['profile']=='pilot':
            for i,c in enumerate(plan['matrix']):
                path=execute(c,'calibration',plan['calls'],1,f'calibration-c{i:03d}')
                row=next(csv.DictReader(path.read_text().splitlines()))
                metric='host_ms' if c['suite'].startswith('E5') else 'detection_ms'
                duration=float(row[metric])
                if not math.isfinite(duration) or duration<=0: raise RuntimeError('Invalid calibration interval')
                calls_by_config[str(i)]=max(plan['calls'],math.ceil(15/duration))
        elif set(calls_by_config)!=set(map(str,range(len(plan['matrix'])))):
            raise ValueError('Confirmation requires frozen per-configuration calls')
        manifest['calls_by_config']=calls_by_config
        for round_id in range(plan['rounds']):
            order=list(enumerate(plan['matrix'])); rng.shuffle(order)
            for i,c in order: execute(c,'micro',calls_by_config[str(i)],1,f'micro-r{round_id:03d}-c{i:03d}')
        stages=deepcopy(plan.get('ablation',{}))
        if plan['profile']=='pilot': stages=select_stages(records,args.out)
        if stages:
            variants=deepcopy(stages)
            variants['S1']=dict(stages['B3'],streams=1)
            variants['S2']=dict(stages['B3'],streams=2)
            cap=max(plan['loads']); trial_groups={stage:[] for stage in variants}; audited=set()
            def measure(load,labels):
                if load not in audited:
                    path=execute(stages['B0'],'replay_host',load,plan['duration_s'],f'host-audit-m{load}')
                    audit=summarize(list(csv.DictReader(path.read_text().splitlines())),sensors=load,duration_s=plan['duration_s'])
                    manifest.setdefault('host_audits',{})[str(load)]=audit;audited.add(load)
                    if audit['host_replay_limited']: manifest['measurement_warnings'].append(f'M={load}: Host issuer p99 exceeds 1ms')
                for repeat in range(plan['boundary_repeats']):
                    order=list(labels);rng.shuffle(order)
                    for stage in order:
                        path=execute(variants[stage],'replay',load,plan['duration_s'],f'{stage}-m{load}-r{repeat}')
                        summary=summarize(list(csv.DictReader(path.read_text().splitlines())),sensors=load,duration_s=plan['duration_s'])
                        summary.update(load=load,repeat=repeat,file=path.name)
                        trial_groups[stage].append(summary)
                (args.out/'capacity-trials.json').write_text(json.dumps(trial_groups,indent=2)+'\n')
            # All coarse points retain evidence of nonmonotonic behavior.
            for load in sorted(set(plan['loads'])|{1,4}): measure(load,list(variants))
            for stage in variants:
                while True:
                    load=next_boundary_load(trial_groups[stage],cap)
                    if load is None: break
                    measure(load,[stage])
            for streams in (1,2):
                execute(dict(stages['B3'],streams=streams),'timeline',4,1,f'timeline-s{streams}')
            capacities={stage:capacity(group,cap,plan['boundary_repeats']) for stage,group in trial_groups.items()}
            (args.out/'capacity.json').write_text(json.dumps(capacities,indent=2)+'\n')
            if plan['profile']=='pilot':
                s1,s2=capacities['S1'],capacities['S2']
                if (s1['status']=='maximum_tested_pass' and s2['status'] in ('maximum_tested_pass','lower_bound')
                        and s2['value']>s1['value']):
                    stages['B4']['streams']=2
                else: stages['B4']['streams']=1
                frozen=deepcopy(plan)
                frozen.update(profile='confirm',frozen=True,seed=plan['seed']+2,rounds=30,duration_s=60,
                              ablation=stages,calls_by_config=calls_by_config,pilot_evidence_sha256=sha(args.out/'records.json'))
                frozen['source_sha256']=manifest['source_sha256']
                frozen['required_gpu_model']=gpu.split(',')[0]
                confirm_bank_dir=args.out/'confirmation-inputs';confirm_bank_dir.mkdir()
                frozen['bank_sha256']={str(size):bank(confirm_bank_dir/f'bank-{size}.bin',size,
                    frozen['seed']+size,frozen['bank_frames'])['sha256'] for size in sorted(sizes)}
                (args.out/'confirm-plan.json').write_text(json.dumps(frozen,indent=2)+'\n')
        manifest.update(status='requested_trials_completed',performance_valid=True,v2_complete=False,
                        remaining=['three independent same-model GPU sessions','final hypothesis analysis and presentation'])
    except BaseException:
        manifest['status']='failed'; raise
    finally: save()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write-pilot',type=Path)
    p.add_argument('--plan',type=Path)
    p.add_argument('--binary',type=Path,default=Path('build/cuda/radar_experiment'))
    p.add_argument('--out',type=Path)
    p.add_argument('--session')
    a=p.parse_args()
    if a.write_pilot:
        plan=dict(profile='pilot',frozen=False,seed=20261030,rounds=5,calls=100,bank_frames=16,
                  coefficients={str(t):math.floor(math.expm1(-math.log(1e-4)/((2*(2+t)+1)**2-25))*2**32+.5) for t in (1,4,8,16)},
                  duration_s=10,boundary_repeats=3,loads=[1,2,4,8,16,32,64,128,256,512,1024],matrix=matrix(),ablation={})
        a.write_pilot.write_text(json.dumps(plan,indent=2)+'\n')
    else:
        if not a.plan or not a.out or not a.session: p.error('--plan, --out and --session are required')
        run(a)
