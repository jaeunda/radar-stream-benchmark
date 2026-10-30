"""Session and campaign statistics from raw rounds and cohorts; missing stays missing."""
import csv
import json
from pathlib import Path
import numpy as np
from plan import training_cells
from runner import read_csv, read_json, write_json
from selection import load_group

LABELS=dict(supported='supported',partially_supported='partially supported',not_supported='not supported',inconclusive='inconclusive',incomplete='incomplete')


def paired(base,candidate,seed=42):
    common=sorted(set(base)&set(candidate))
    if not common: return dict(status='incomplete')
    values=np.array([1-candidate[k]/base[k] for k in common]);rng=np.random.default_rng(seed)
    samples=np.median(values[rng.integers(0,len(values),(5000,len(values)))],axis=1);low,high=np.quantile(samples,[.025,.975])
    delta=float(np.median(values))
    return dict(status='supported' if delta>=.1 and low>0 else 'not_supported',rounds=len(common),median_reduction=delta,
                speedup=float(1/(1-delta)) if delta<1 else None,ci95=[float(low),float(high)])


def all_jobs(run):
    jobs,rows={}, {}
    for group in ('h1','h2','h3','integration'):
        if not (run/group/'rounds.csv').exists(): continue
        j,r=load_group(run/group);jobs.update(j);rows.update(r)
    return jobs,rows


def series(rows,job,metric): return {int(r['round']):float(r[metric]) for r in rows.get(job['id'],[])}


def find(jobs,**want):
    return next((j for j in jobs.values() if all(j.get(k)==v for k,v in want.items())),None)


def capacities(run):
    path=run/'capacity'/'stages.json'
    return read_json(path) if path.exists() else {}


def ratio(a,b,support,partial=None):
    if not a or not b: return dict(status='incomplete')
    if a['capacity']['status']!='maximum_tested_pass' or not a['capacity']['value'] or b['capacity']['status'] not in ('maximum_tested_pass','lower_bound'):
        return dict(status='inconclusive',reason='baseline boundary not observed',base=a['capacity'],candidate=b['capacity'])
    value=b['capacity']['value']/a['capacity']['value'];lower=b['capacity']['status']=='lower_bound'
    if lower and value<support: return dict(status='inconclusive',reason='upper load censored below the target ratio',ratio_lower_bound=value)
    status='supported' if value>=support else 'partially_supported' if partial and value>=partial else 'not_supported'
    return dict(status=status,ratio=value,lower_bound=lower,base=a['capacity']['value'],candidate=b['capacity']['value'])


def crossings(jobs,rows,size):
    paths=('direct','shared','sat64');best=[]
    for t in (1,4,8,16):
        medians={p:float(np.median(list(series(rows,find(jobs,suite='E4',size=size,training=t,algorithm=p),'detection_ms').values()))) for p in paths if find(jobs,suite='E4',size=size,training=t,algorithm=p)}
        if medians: best.append(dict(radius=t+2,fastest=min(medians,key=medians.get),medians_ms=medians))
    changes=[[a['radius'],b['radius']] for a,b in zip(best,best[1:]) if a['fastest']!=b['fastest']]
    return dict(size=size,points=best,crossing_intervals=changes)


def overlap(path):
    """Fraction of busy GPU-clock time with at least two slots active, from Event intervals only."""
    rows=[r for r in read_csv(path) if r['status']=='completed' and float(r['gpu_finished_ms'])>0]
    if not rows: return None
    edges=sorted([(float(r['gpu_start_ms']),1) for r in rows]+[(float(r['gpu_finished_ms']),-1) for r in rows])
    busy=multi=0.;depth=0;last=edges[0][0]
    for at,delta in edges:
        if depth>=1: busy+=at-last
        if depth>=2: multi+=at-last
        depth+=delta;last=at
    return dict(frames=len(rows),busy_ms=busy,overlapped_ms=multi,overlap_fraction=multi/busy if busy else 0)


def session_summary(run):
    run=Path(run);out=run/'summary';out.mkdir(exist_ok=True);jobs,rows=all_jobs(run)
    timing=[]
    for i,j in jobs.items():
        record={k:j[k] for k in ('suite','size','training','algorithm','bx','by','padding','output','density','layout')}
        record.update(job=i,rounds=len(rows[i]),valid_cuts=(j['size']-2*(j['training']+2))**2)
        for metric in ('host_ms','h2d_ms','detection_ms','return_ms','compact_ms','count_d2h_ms','list_d2h_ms','count_wait_ms','sat_rows_ms','sat_transpose_ms','sat_scan_ms','sat_query_ms'):
            values=[float(r[metric]) for r in rows[i]]
            record[metric+'_median']=float(np.median(values));record[metric+'_p025'],record[metric+'_p975']=map(float,np.quantile(values,[.025,.975]))
        record['detection_ns_per_valid_cut']=record['detection_ms_median']*1e6/record['valid_cuts']
        record['d2h_bytes_median']=float(np.median([float(r['d2h_bytes']) for r in rows[i]]))
        record['candidates_per_call']=float(np.median([int(r['candidates'])/int(r['calls']) for r in rows[i]]))
        timing.append(record)
    if timing:
        with (out/'timing_summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(timing[0]));w.writeheader();w.writerows(timing)
    def compare(base,candidate,metric):
        return paired(series(rows,base,metric),series(rows,candidate,metric)) if base and candidate else dict(status='incomplete')
    v={}
    v['H1']=compare(find(jobs,suite='E3',size=256,bx=16,by=16),find(jobs,suite='E3',size=256,bx=32,by=8),'detection_ms')
    v['H2_large_radius']=compare(find(jobs,suite='E4',size=512,training=16,algorithm='direct'),find(jobs,suite='E4',size=512,training=16,algorithm='sat64'),'detection_ms')
    frac={}
    for t in (1,16):
        d,s=find(jobs,suite='E4',size=512,training=t,algorithm='direct'),find(jobs,suite='E4',size=512,training=t,algorithm='sat64')
        if d and s:
            a,b=series(rows,d,'detection_ms'),series(rows,s,'detection_ms');frac[t]={k:b[k]/a[k] for k in a if k in b}
    if len(frac)==2:
        keys=sorted(set(frac[1])&set(frac[16]));diff=np.array([frac[16][k]-frac[1][k] for k in keys]);rng=np.random.default_rng(42)
        low,high=np.quantile(np.median(diff[rng.integers(0,len(diff),(5000,len(diff)))],axis=1),[.025,.975])
        v['H2_ratio_trend']=dict(status='supported' if high<0 else 'not_supported',ratio_r3=float(np.median(list(frac[1].values()))),ratio_r18=float(np.median(list(frac[16].values()))),
                                 ci95_ratio_change=[float(low),float(high)],rounds=len(keys))
    else: v['H2_ratio_trend']=dict(status='incomplete')
    v['H3']=compare(find(jobs,suite='E5_density',size=256,density=.001,layout='random',output='flags_cpu'),find(jobs,suite='E5_density',size=256,density=.001,layout='random',output='compact'),'host_ms')
    stages=capacities(run)
    v['H4']=ratio(stages.get('S1'),stages.get('S2'),1.1)
    v['H4_S4']=ratio(stages.get('S1'),stages.get('S4'),1.1)
    v['H-main']=ratio(stages.get('B0'),stages.get('B4'),1.5,1.2)
    extra=dict(crossings=[crossings(jobs,rows,s) for s in (128,256,512,1024)],
               overlap={p.stem:overlap(p) for p in sorted((run/'timeline').glob('*.csv.gz'))} if (run/'timeline').exists() else {})
    b4=stages.get('B4',{}).get('config')
    if b4:
        j=find(jobs,suite='integration',algorithm=b4['algorithm'],bx=b4['bx'],by=b4['by'],output=b4['output'])
        if j:
            shares={m:float(np.median([float(r[m+'_ms']) for r in rows[j['id']]])) for m in ('h2d','detection','return')}
            extra['bottleneck']=dict(stage=max(shares,key=shares.get),gpu_stage_medians_ms=shares,scope='B4 path, one stream, paired-round Event intervals')
    result=dict(verdicts=v,capacity={k:s['capacity'] for k,s in stages.items()},**extra)
    write_json(out/'session_verdicts.json',result)
    if stages:
        with (out/'capacity_summary.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['stage','status','value','alias_of','host_replay_limited_near_boundary','algorithm','bx','by','output','streams'])
            for k,s in stages.items():
                c=s['config'];w.writerow([k,s['capacity']['status'],s['capacity']['value'],s.get('alias_of'),s['capacity'].get('host_replay_limited_near_boundary'),c['algorithm'],c['bx'],c['by'],c['output'],c['streams']])
    return result


def combine(name,session_results,sessions_required):
    items=[s['verdicts'].get(name,dict(status='incomplete')) for s in session_results]
    statuses=[i['status'] for i in items]
    if 'incomplete' in statuses or len(items)==0: status='incomplete'
    elif len(items)<sessions_required: status='inconclusive'
    elif all(s=='supported' for s in statuses): status='supported'
    elif all(s=='not_supported' for s in statuses): status='not_supported'
    elif name=='H-main' and all(s in ('supported','partially_supported') for s in statuses): status='partially_supported'
    else: status='inconclusive'
    return dict(status=status,label=LABELS[status],per_session=items)


def campaign_summary(session_dirs,out,sessions_required=3):
    results=[read_json(Path(s)/'summary'/'session_verdicts.json') for s in session_dirs]
    names=('H-main','H1','H2_ratio_trend','H2_large_radius','H3','H4')
    verdicts={n:combine(n,results,sessions_required) for n in names}
    with (Path(out)/'hypothesis_verdicts.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['hypothesis','verdict','label','sessions','per_session_status','per_session_estimate'])
        for n,v in verdicts.items():
            w.writerow([n,v['status'],v['label'],len(v['per_session']),';'.join(i['status'] for i in v['per_session']),
                        ';'.join(str(i.get('ratio',i.get('median_reduction',i.get('ratio_r18','')))) for i in v['per_session'])])
    return dict(verdicts=verdicts,sessions=results)


def conclusion(summary,gpu):
    """The design's one-sentence template, filled only from measured values."""
    h=summary['verdicts']['H-main'];items=h['per_session']
    if h['status']=='incomplete' or not items: return 'No conclusion: H-main is incomplete because required results are missing.'
    if any('ratio' not in i for i in items): return f'On {gpu} the capacity boundary was not closed, so H-main is inconclusive.'
    base=[i['base'] for i in items];final=[i['candidate'] for i in items];r=[i['ratio'] for i in items]
    bound='at least ' if any(i.get('lower_bound') for i in items) else ''
    limit=dict(h2d='input transfer',detection='detection',**{'return':'candidate return'}).get(summary['sessions'][-1].get('bottleneck',{}).get('stage'),'undetermined')
    span=lambda v:f'{min(v)}–{max(v)}' if min(v)!=max(v) else f'{v[0]}'
    ratio=f'{r[0]:.2f}' if f'{min(r):.2f}'==f'{max(r):.2f}' else f'{min(r):.2f}–{max(r):.2f}'
    return (f'On {gpu} at 256², 20 Hz with synthetic input and identical detections, the streams sustained under the 10 ms deadline '
            f"went from {span(base)} to {bound}{span(final)}, a {ratio}× change; the limiting stage was {limit}. H-main: {h['label']}.")
