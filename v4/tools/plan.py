"""Experiment plan: the fixed contract, the measurement matrix and plan validation."""
import json
import math
from pathlib import Path

SIZES=(128,256,512,1024)
TRAININGS=(1,4,8,16)
GUARD=2
DENSITIES=(0,.0001,.001,.01,.05,.25,1)
STAGES=('B0','B1','B2','B3','B4')
GROUPS={'h1':('E3','E3_aux'),'h2':('E4','E4_stages','E8_sat32','padding'),
        'h3':('E5_actual_scene','E5_density'),'integration':('integration',)}


def training_cells(t): return (2*(GUARD+t)+1)**2-(2*GUARD+1)**2


def coefficient(pfa,t):
    n=training_cells(t); a=math.floor(math.expm1(-math.log(pfa)/n)*2**32+.5)
    if a<=0 or a*n*65535>=2**64: raise ValueError('Threshold multiplication may overflow')
    return a


def targets(size): return [dict(y=size//4,x=size//4,snr_db=10),dict(y=size//4,x=3*size//4,snr_db=15),
                           dict(y=3*size//4,x=size//4,snr_db=20),dict(y=3*size//4,x=3*size//4,snr_db=25)]


def job(suite,size=256,t=4,algorithm='direct',bx=16,by=16,pad=0,output='flags_cpu',kind='detect',density=0,layout='-',stage_events=0):
    return dict(suite=suite,size=size,training=t,algorithm=algorithm,bx=bx,by=by,padding=pad,output=output,
                kind=kind,density=density,layout=layout,stage_events=stage_events,streams=1)


def matrix():
    rows=[]
    for size in (256,512):
        for bx,by in ((16,16),(32,8),(8,32)): rows.append(job('E3',size,bx=bx,by=by))
        rows.append(job('E3_aux',size,bx=32,by=4))  # 128 threads: separates count from shape.
    for size in SIZES:
        for t in TRAININGS:
            for algorithm in ('direct','shared','sat64'): rows.append(job('E4',size,t,algorithm,bx=32,by=8))
            rows.append(job('E4_stages',size,t,'sat64',bx=32,by=8,stage_events=1))
            rows.append(job('E8_sat32',size,t,'sat32',bx=32,by=8))
    for size in (256,512,1024):
        for output in ('flags_cpu','compact'): rows.append(job('E5_actual_scene',size,output=output))
        for density in DENSITIES:
            for layout in ('random','clustered'):
                for output in ('flags_cpu','compact'):
                    rows.append(job('E5_density',size,output=output,kind='return',density=density,layout=layout))
    for algorithm in ('direct','shared','sat64'):
        for bx,by in ((16,16),(32,8),(8,32)):
            for output in ('flags_cpu','compact'): rows.append(job('integration',algorithm=algorithm,bx=bx,by=by,output=output))
    for algorithm in ('shared','sat64'):
        for pad in (0,1): rows.append(job('padding',algorithm=algorithm,bx=32,by=8,pad=pad))
    for i,row in enumerate(rows): row['id']=f"{row['suite']}-{i:03d}"
    return rows


def group_jobs(group,jobs=None): return [j for j in (jobs or matrix()) if j['suite'] in GROUPS[group]]


def replay_config(job_row): return {k:job_row[k] for k in ('size','training','algorithm','bx','by','padding','output','streams')}


def load_plan(path):
    plan=json.loads(Path(path).read_text()); validate_plan(plan); return plan


def validate_plan(plan):
    for key in ('profile','seed','pfa','rounds','calls_min','bank_frames','duration_s','warmup_s','boundary_repeats','loads'):
        if key not in plan: raise ValueError(f'Plan lacks {key}')
    if plan['profile'] not in ('pilot','confirm'): raise ValueError('Invalid profile')
    if plan['pfa'] not in (1e-3,1e-4): raise ValueError('Unsupported Pfa')
    if plan['rounds']<1 or plan['calls_min']<1 or plan['duration_s']<=0 or plan['boundary_repeats']<3: raise ValueError('Invalid repetitions')
    if not plan['loads'] or min(plan['loads'])!=1 or 4 not in plan['loads'] or sorted(plan['loads'])!=plan['loads']:
        raise ValueError('Loads must ascend and include the operating points M=1 and M=4')
    if plan['warmup_s']<3 and not plan.get('rehearsal'): raise ValueError('Capacity warm-up is three seconds')
    if plan['profile']=='confirm':
        for key in ('frozen','pilot_evidence_sha256','source_tree_sha256','required_gpu_model','bank_sha256','calls_by_job','stages','ladders','load_cap'):
            if not plan.get(key): raise ValueError(f'Confirmation requires frozen {key}')
        if not plan.get('rehearsal') and (plan['rounds']<30 or plan['duration_s']!=60):
            raise ValueError('Confirmation must retain design repetitions and duration')
        if not all(k in plan['stages'] for k in STAGES): raise ValueError('Freeze B0–B4 before confirmation')
        b=plan['stages']['B0']
        if (b['algorithm'],b['bx'],b['by'],b['output'],b['streams'])!=('direct',16,16,'flags_cpu',1): raise ValueError('B0 baseline changed')
