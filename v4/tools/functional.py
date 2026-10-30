"""E1/E2: independent frames, continuous and quantized detection, frame bootstrap.

The integer flags here are an independent NumPy computation; they are compared per frame
with the C++ oracle, and the saved frames run on every CUDA path. No timing is measured.
"""
import csv
import hashlib
from pathlib import Path
import numpy as np
from banks import complex_noise, quantize
from plan import GUARD, coefficient, training_cells
from runner import write_json

SIZE=256
KEEP=8  # Frames retained per condition; every frame keeps its hash and seed identity.


def conditions():
    c=[dict(name=f'pfa-t{t}-{p}',suite='pfa',training=t,pfa=p,targets=[]) for t in (1,4,8,16) for p in (1e-3,1e-4)]
    c+=[dict(name=f'pd-snr{s}',suite='pd',training=4,pfa=1e-4,targets=[(128,128,s)]) for s in (0,5,10,15,20,25)]
    c+=[dict(name='multi-isolated',suite='multi',training=4,pfa=1e-4,targets=[(64,64,10),(64,192,15),(192,64,20),(192,192,25)]),
        dict(name='near-training',suite='near',training=4,pfa=1e-4,targets=[(128,128,20),(128,132,20)]),
        dict(name='near-guard',suite='near',training=4,pfa=1e-4,targets=[(128,128,20),(128,130,20)]),
        dict(name='border-excluded',suite='border',training=4,pfa=1e-4,targets=[(5,128,25)]),
        dict(name='hetero-step',suite='hetero',training=4,pfa=1e-4,targets=[],step=True),
        dict(name='hetero-target',suite='hetero',training=4,pfa=1e-4,targets=[(128,124,15)],step=True)]
    return c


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
    # Both sides fit uint64 by the coefficient range check; signed values are never used.
    flags[r:-r,r:-r]=(q[r:-r,r:-r].astype(np.uint64)<<np.uint64(32))>(np.uint64(a)*sums.astype(np.uint64));return flags


def bootstrap(values,seed=42,draws=2000):
    v=np.asarray(values,float);rng=np.random.default_rng(seed)
    means=v[rng.integers(0,len(v),(draws,len(v)))].mean(1)
    return [float(x) for x in np.quantile(means,[.025,.975])]


def wilson(hits,n,z=1.95996398454):
    p=hits/n;d=1+z*z/n;center=(p+z*z/(2*n))/d;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [float(max(0,center-half)),float(min(1,center+half))]


def frame(c,rng):
    z=complex_noise(rng,(SIZE,SIZE))
    mu=np.ones((SIZE,SIZE))
    if c.get('step'): mu[:,128:]=10.0
    z=z*np.sqrt(mu)
    for y,x,snr in c['targets']: z[y,x]+=np.sqrt(10**(snr/10))
    return np.abs(z)**2


def regions(t):
    r=t+GUARD;edge=np.arange(SIZE)
    return dict(low_interior=(edge>=r)&(edge<128-r),edge_low=(edge>=128-r)&(edge<128),edge_high=(edge>=128)&(edge<128+r),high_interior=(edge>=128+r)&(edge<SIZE-r))


def run(ctx,out,frames,seed,functional_gate=False):
    out=Path(out);inputs=out/'inputs';inputs.mkdir(parents=True,exist_ok=True)
    frame_rows,target_rows,region_rows,jobs=[],[],[],[]
    for index,c in enumerate(conditions()):
        t,pfa=c['training'],c['pfa'];a=coefficient(pfa,t);r=t+GUARD;valid=(SIZE-2*r)**2;bank=out/f"{c['name']}.bin"
        with bank.open('wb') as f:
            for k in range(frames):
                rng=np.random.Generator(np.random.PCG64([seed,index,k]))
                power=frame(c,rng);q,clipped=quantize(power);f.write(q.tobytes())
                if k<KEEP:
                    q.tofile(inputs/f"{c['name']}-{k:04d}.u16");power.astype('<f8').tofile(inputs/f"{c['name']}-{k:04d}.f64")
                cont=detect_continuous(power,t,pfa);quant=detect_quantized(q,t,a)
                frame_rows.append(dict(condition=c['name'],suite=c['suite'],frame=k,training=t,pfa=pfa,coefficient=a,valid_cuts=valid,
                                       continuous_count=int(cont.sum()),quantized_count=int(quant.sum()),candidate_disagreement=int((cont!=quant).sum()),
                                       clipping_count=clipped,clipping_fraction=clipped/SIZE**2,quantized_sha256=hashlib.sha256(q.tobytes()).hexdigest()))
                for i,(y,x,snr) in enumerate(c['targets']):
                    inside=r<=y<SIZE-r and r<=x<SIZE-r
                    target_rows.append(dict(condition=c['name'],frame=k,target=i,y=y,x=x,snr_db=snr,in_valid_region=int(inside),
                                            continuous=int(cont[y,x]),quantized=int(quant[y,x])))
                if c.get('step'):
                    for name,mask in regions(t).items():
                        cuts=(SIZE-2*r)*int(mask.sum())
                        region_rows.append(dict(condition=c['name'],frame=k,region=name,valid_cuts=cuts,
                                                continuous=int(cont[:,mask].sum()),quantized=int(quant[:,mask].sum())))
        jobs.append(dict(name=c['name'],height=SIZE,width=SIZE,guard=GUARD,training=t,coefficient=a,bank=bank))
    keys=('name','height','width','guard','training','coefficient','bank')
    with (out/'jobs.tsv').open('w') as f:
        f.write('\t'.join(keys)+'\n');f.writelines('\t'.join(str(j[k]) for k in keys)+'\n' for j in jobs)
    # Every frame on every path; the binary exits 3 on any sum, flag or list mismatch.
    ctx.execute('validate-suite','--jobs',out/'jobs.tsv','--out',out/'cuda-paths.csv')
    oracle={(r['name'],int(r['frame'])):int(r['candidates']) for r in csv.DictReader((out/'cuda-paths.csv.frames.csv').open())}
    disagreements=sum(oracle[(r['condition'],r['frame'])]!=r['quantized_count'] for r in frame_rows)
    if disagreements: raise RuntimeError(f'NumPy and C++ integer counts differ on {disagreements} frames')
    for j in jobs: Path(j['bank']).unlink()
    def table(name,rows):
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    table('frames.csv',frame_rows);table('targets.csv',target_rows);table('regions.csv',region_rows)
    pfa_rows=[]
    for c in (x for x in conditions() if x['suite']=='pfa'):
        group=[r for r in frame_rows if r['condition']==c['name']]
        for kind in ('continuous','quantized'):
            rates=[r[kind+'_count']/r['valid_cuts'] for r in group];mean=float(np.mean(rates));ci=bootstrap(rates)
            pfa_rows.append(dict(condition=c['name'],training=c['training'],design_pfa=c['pfa'],kind=kind,frames=len(group),valid_cuts=group[0]['valid_cuts'],
                                 expected_false_alarms=c['pfa']*group[0]['valid_cuts']*len(group),observed_false_alarms=sum(r[kind+'_count'] for r in group),
                                 pfa=mean,ci_low=ci[0],ci_high=ci[1],design_ratio=mean/c['pfa'],engineering_tolerance_pass=int(.85<=mean/c['pfa']<=1.15),
                                 theory_inside_ci=int(ci[0]<=c['pfa']<=ci[1])))
    pd_rows=[]
    for name in sorted({r['condition'] for r in target_rows},key=[c['name'] for c in conditions()].index):
        for target in sorted({r['target'] for r in target_rows if r['condition']==name}):
            group=[r for r in target_rows if r['condition']==name and r['target']==target];first=group[0]
            for kind in ('continuous','quantized'):
                values=[r[kind] for r in group];hits=sum(values)
                ci=wilson(hits,len(values)) if first['in_valid_region'] else [None,None]
                pd_rows.append(dict(condition=name,target=target,y=first['y'],x=first['x'],snr_db=first['snr_db'],kind=kind,frames=len(values),
                                    in_valid_region=first['in_valid_region'],pd=hits/len(values) if first['in_valid_region'] else '',flag_rate=hits/len(values),
                                    bootstrap_low=bootstrap(values)[0],bootstrap_high=bootstrap(values)[1],wilson_low=ci[0] if ci[0] is not None else '',wilson_high=ci[1] if ci[1] is not None else ''))
    region_summary=[]
    for name in sorted({r['condition'] for r in region_rows}):
        for region in regions(4):
            group=[r for r in region_rows if r['condition']==name and r['region']==region]
            for kind in ('continuous','quantized'):
                rates=[r[kind]/r['valid_cuts'] for r in group];ci=bootstrap(rates)
                region_summary.append(dict(condition=name,region=region,kind=kind,false_alarm_rate=float(np.mean(rates)),ci_low=ci[0],ci_high=ci[1]))
    table('pfa.csv',pfa_rows);table('pd.csv',pd_rows);table('hetero.csv',region_summary)
    continuous=[r for r in pfa_rows if r['kind']=='continuous']
    manifest=dict(status='passed',frames_per_condition=frames,conditions=len(conditions()),seed=seed,generator=f'numpy {np.__version__} PCG64 per [seed,condition,frame]',
                  retained_frames_per_condition=KEEP,resampling_unit='independent frame',performance_valid=False,complete_design_sample=frames>=200,
                  continuous_within_tolerance=all(r['engineering_tolerance_pass'] for r in continuous),max_candidate_disagreement=max(r['candidate_disagreement'] for r in frame_rows),
                  total_clipped_cells=sum(r['clipping_count'] for r in frame_rows),all_cuda_paths_match=True)
    write_json(out/'manifest.json',manifest);return manifest
