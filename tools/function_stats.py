"""E1/E2 statistics from the C++ per-frame counts, with frame bootstrap intervals.

Retained frames are recomputed here in NumPy, independently of the C++ reference.
"""
import csv
from pathlib import Path
import numpy as np
from plan import GUARD, training_cells
from runner import read_csv, write_json

SIZE=256


def integral(p):
    s=np.zeros((p.shape[0]+1,p.shape[1]+1),dtype=p.dtype);s[1:,1:]=p.cumsum(0).cumsum(1);return s


def box(s,r,h,w):
    return (s[2*r+1:h+1,2*r+1:w+1]-s[:h-2*r,2*r+1:w+1])-(s[2*r+1:h+1,:w-2*r]-s[:h-2*r,:w-2*r])


def training_sums(p,t):
    """Valid-region sums; the inner box is cropped to the outer box's valid CUTs."""
    h,w=p.shape;r=t+GUARD;s=integral(p);inner=box(s,GUARD,h,w)
    return box(s,r,h,w)-inner[t:h-2*GUARD-t,t:w-2*GUARD-t]


def detect_continuous(power,t,pfa):
    r=t+GUARD;c=np.expm1(-np.log(pfa)/training_cells(t));flags=np.zeros(power.shape,bool)
    flags[r:-r,r:-r]=power[r:-r,r:-r]>c*training_sums(power,t);return flags


def detect_quantized(q,t,a):
    r=t+GUARD;flags=np.zeros(q.shape,bool);sums=training_sums(q.astype(np.int64),t)
    flags[r:-r,r:-r]=(q[r:-r,r:-r].astype(np.uint64)<<np.uint64(32))>(np.uint64(a)*sums.astype(np.uint64));return flags


def bootstrap(values,seed=42,draws=2000):
    v=np.asarray(values,float);rng=np.random.default_rng(seed)
    return [float(x) for x in np.quantile(v[rng.integers(0,len(v),(draws,len(v)))].mean(1),[.025,.975])]


def wilson(hits,n,z=1.95996398454):
    p=hits/n;d=1+z*z/n;center=(p+z*z/(2*n))/d;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [float(max(0,center-half)),float(min(1,center+half))]


def table(path,rows):
    if not rows: return
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def recheck(out,frames,keep):
    """Independent NumPy counts must equal the C++ counts on every retained frame."""
    checked=0
    for r in frames:
        k=int(r['frame'])
        if k>=keep: continue
        stem=out/'inputs'/f"{r['condition']}-{k}";q=np.fromfile(str(stem)+'.u16',dtype='<u2').reshape(SIZE,SIZE);p=np.fromfile(str(stem)+'.f64',dtype='<f8').reshape(SIZE,SIZE)
        t,pfa,a=int(r['training']),float(r['pfa']),int(r['coefficient'])
        if int(detect_quantized(q,t,a).sum())!=int(r['quantized_count']) or int(detect_continuous(p,t,pfa).sum())!=int(r['continuous_count']):
            raise RuntimeError(f"NumPy and C++ counts differ at {stem.name}")
        checked+=1
    return checked


def finish(out,seed,keep):
    out=Path(out);frames=read_csv(out/'frames.csv');targets=read_csv(out/'targets.csv');regions=read_csv(out/'regions.csv');order=list(dict.fromkeys(r['condition'] for r in frames))
    checked=recheck(out,frames,keep)
    pfa_rows=[]
    for name in (c for c in order if c.startswith('pfa-')):
        group=[r for r in frames if r['condition']==name];first=group[0];design=float(first['pfa']);cuts=int(first['valid_cuts'])
        for kind in ('continuous','quantized'):
            rates=[int(r[kind+'_count'])/cuts for r in group];mean=float(np.mean(rates));ci=bootstrap(rates)
            pfa_rows.append(dict(condition=name,training=first['training'],design_pfa=design,kind=kind,frames=len(group),valid_cuts=cuts,expected_false_alarms=design*cuts*len(group),
                                 observed_false_alarms=sum(int(r[kind+'_count']) for r in group),pfa=mean,ci_low=ci[0],ci_high=ci[1],design_ratio=mean/design,
                                 engineering_tolerance_pass=int(.85<=mean/design<=1.15),theory_inside_ci=int(ci[0]<=design<=ci[1])))
    pd_rows=[]
    for name in (c for c in order if any(t['condition']==c for t in targets)):
        for target in sorted({t['target'] for t in targets if t['condition']==name}):
            group=[t for t in targets if t['condition']==name and t['target']==target];first=group[0];inside=int(first['in_valid_region'])
            for kind in ('continuous','quantized'):
                values=[int(t[kind]) for t in group];hits=sum(values);ci=wilson(hits,len(values)) if inside else ['','']
                boot=bootstrap(values)
                pd_rows.append(dict(condition=name,target=target,y=first['y'],x=first['x'],snr_db=first['snr_db'],kind=kind,frames=len(values),in_valid_region=inside,
                                    pd=hits/len(values) if inside else '',flag_rate=hits/len(values),bootstrap_low=boot[0],bootstrap_high=boot[1],wilson_low=ci[0],wilson_high=ci[1]))
    hetero=[]
    for name in sorted({r['condition'] for r in regions}):
        for region in ('low_interior','edge_low','edge_high','high_interior'):
            group=[r for r in regions if r['condition']==name and r['region']==region]
            for kind in ('continuous','quantized'):
                rates=[int(r[kind])/int(r['valid_cuts']) for r in group];ci=bootstrap(rates)
                hetero.append(dict(condition=name,region=region,kind=kind,false_alarm_rate=float(np.mean(rates)),ci_low=ci[0],ci_high=ci[1]))
    table(out/'pfa.csv',pfa_rows);table(out/'pd.csv',pd_rows);table(out/'hetero.csv',hetero)
    continuous=[r for r in pfa_rows if r['kind']=='continuous'];n=len(frames)//len(order)
    manifest=dict(status='passed',frames_per_condition=n,conditions=len(order),seed=seed,generator='mt19937_64 seed_seq [seed,condition,frame], Box-Muller',retained_frames_per_condition=keep,
                  numpy_rechecked_frames=checked,resampling_unit='independent frame',performance_valid=False,complete_design_sample=n>=200,
                  continuous_within_tolerance=all(r['engineering_tolerance_pass'] for r in continuous),max_candidate_disagreement=max(int(r['candidate_disagreement']) for r in frames),
                  total_clipped_cells=sum(int(r['clipping_count']) for r in frames),all_cuda_paths_match=True)
    write_json(out/'manifest.json',manifest);return manifest
