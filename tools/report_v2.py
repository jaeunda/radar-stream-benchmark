"""Regenerate figures, paired-round estimates, and a ten-page evidence presentation.

Missing GPU sessions remain explicitly unmeasured; no synthetic performance values.
Requires matplotlib (python/requirements.txt). Run after each independent session.
"""
import argparse
import csv
import hashlib
import html
import json
import random
import re
from pathlib import Path
from statistics import median
from analyze_functional import analyze
from summarize_trials import summarize, capacity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def paired(base,candidate):
    common=sorted(set(base)&set(candidate))
    if not common: return dict(status='unmeasured')
    ratios=[1-candidate[k]/base[k] for k in common]
    rng=random.Random(42)
    samples=sorted(median(rng.choices(ratios,k=len(ratios))) for _ in range(5000))
    delta=median(ratios)
    return dict(status='measured',rounds=len(common),median_reduction=delta,ci95=[samples[124],samples[4874]],
                supports_10_percent=delta>=.1 and samples[124]>0)


def ratio(a,b,threshold):
    if a['status']!='maximum_tested_pass' or b['status'] not in ('maximum_tested_pass','lower_bound') or not a['value']:
        return dict(status='inconclusive_boundary')
    value=b['value']/a['value']
    return dict(status='lower_bound' if b['status']=='lower_bound' else 'measured',ratio=value,supports=value>=threshold)


def generate(args):
    args.out.mkdir(parents=True,exist_ok=False); sources={}; figures=[]; evidence={}
    def read(path): sources[str(path.resolve())]=sha(path);return json.loads(path.read_text())
    def save(name,title,units,samples):
        plt.title(title);plt.tight_layout();plt.savefig(args.out/(name+'.png'),dpi=160);plt.savefig(args.out/(name+'.svg'));plt.close()
        metadata=dict(title=title,units=units,samples=samples,source_sha256=dict(sources),
                      plotting_source_sha256=sha(Path(__file__)),gpu_session=[{'gpu':s['gpu'],'session':s['session']} for s in evidence.get('sessions',[])])
        (args.out/(name+'.meta.json')).write_text(json.dumps(metadata,indent=2)+'\n');figures.append(name)
    if args.functional:
        summary=read(args.functional/'summary.json');manifest=read(args.functional/'manifest.json')
        path=args.functional/'frames.csv';sources[str(path.resolve())]=sha(path)
        rows=list(csv.DictReader(path.read_text().splitlines()));conditions={int(r['condition']):r for r in rows}
        evidence['functional']=dict(manifest=manifest,summary=summary,analysis=analyze(args.functional))
        for suite in ('pfa','pd'):
            plt.figure(figsize=(8,5))
            for kind,offset in (('continuous',-.04),('quantized',.04)):
                chosen=[s for s in summary if conditions[s['condition']]['suite']==suite]
                xs=[s['condition']+offset if suite=='pfa' else float(conditions[s['condition']]['snr_db'])+offset for s in chosen]
                ys=[s['mean'] for s in chosen]
                plt.errorbar(xs,ys,yerr=[[max(0,s['mean']-s['ci95'][0]) for s in chosen],[max(0,s['ci95'][1]-s['mean']) for s in chosen]],fmt='o' if suite=='pfa' else 'o-',label=kind)
            if suite=='pfa':
                ids=[i for i,c in conditions.items() if c['suite']=='pfa']
                plt.scatter(ids,[float(conditions[i]['pfa']) for i in ids],marker='x',color='black',label='design Pfa')
                plt.xticks(ids,[f"t={conditions[i]['training']}\n{conditions[i]['pfa']}" for i in ids]);plt.yscale('log');plt.ylabel('False alarm probability')
            else: plt.xlabel('Injected SNR (dB)');plt.ylabel('Exact-bin detection probability');plt.ylim(-.02,1.02)
            plt.legend();save(suite,'Independent frame bootstrap 95% intervals','probability',manifest['frames_per_condition'])
        plt.figure(figsize=(8,4));groups=sorted({int(r['condition']) for r in rows})
        plt.bar(groups,[sum(int(r['clipping_count']) for r in rows if int(r['condition'])==g) for g in groups]);plt.xlabel('Condition');plt.ylabel('Clipped input cells')
        save('clipping','Clipping across all generated frames','cells',len(rows))
    sessions=[]
    evidence['sessions']=sessions
    for folder in args.sessions:
        m=read(folder/'manifest.json');p=read(folder/'plan.json');records=read(folder/'records.json')
        by_config={}; raw_trials={};coverage=set()
        for record in records:
            path=folder/record['file']
            if sha(path)!=record['sha256']:raise ValueError('Raw record hash mismatch')
            if record['mode']=='replay':
                summary=summarize(list(csv.DictReader(path.read_text().splitlines())),sensors=record['load'],duration_s=record['extent'])
                stage=path.name.split('-')[0]
                summary.update(load=record['load'])
                raw_trials.setdefault(stage,[]).append(summary)
        for record in records:
            if record['mode']=='micro':
                match=re.fullmatch(r'micro-r(\d+)-c(\d+)\.csv',record['file'])
                if not match:raise ValueError('Unknown paired-round filename')
                key=tuple(map(int,match.groups()))
                if key in coverage:raise ValueError('Duplicate paired-round result')
                coverage.add(key)
        full_round_coverage=coverage=={(r,c) for r in range(p['rounds']) for c in range(len(p['matrix']))}

        for record in records:
            if record['mode']!='micro':continue
            c=record['configuration'];key=json.dumps(c,sort_keys=True)
            file=folder/record['file']
            if sha(file)!=record['sha256']: raise ValueError('Raw record hash mismatch')
            sources[str(file.resolve())]=sha(file)
            row=next(csv.DictReader(file.read_text().splitlines()));round_id=int(re.search(r'-r(\d+)-',file.name).group(1))
            entry=by_config.setdefault(key,dict(configuration=c,host_ms={},detection_ms={}))
            entry['host_ms'][round_id]=float(row['host_ms'])
            if 'detection_ms' in row:entry['detection_ms'][round_id]=float(row['detection_ms'])
        data=list(by_config.values());verdict={}
        def find(suite,**kwargs):
            return next((d for d in data if d['configuration']['suite']==suite and all(d['configuration'].get(k)==v for k,v in kwargs.items())),None)
        baseline=find('E3',size=256,bx=16,by=16)
        candidate=find('E3',size=256,bx=32,by=8)
        verdict['H1']=paired(baseline['detection_ms'],candidate['detection_ms']) if baseline and candidate else dict(status='unmeasured')
        baseline=find('E4',size=512,training=16,algorithm='direct')
        candidate=find('E4',size=512,training=16,algorithm='sat64')
        verdict['H2_primary']=paired(baseline['detection_ms'],candidate['detection_ms']) if baseline and candidate else dict(status='unmeasured')
        ratios={}
        for t in (1,16):
            direct=find('E4',size=512,training=t,algorithm='direct')
            sat=find('E4',size=512,training=t,algorithm='sat64')
            if direct and sat: ratios[str(t)]=median(sat['detection_ms'].values())/median(direct['detection_ms'].values())
        verdict['H2_primary']['sat_direct_ratios']=ratios
        verdict['H2_primary']['ratio_decreases']=ratios.get('16',float('inf'))<ratios.get('1',0)
        baseline=find('E5_density',size=256,density=.001,layout='random',output='flags_cpu')
        candidate=find('E5_density',size=256,density=.001,layout='random',output='compact')
        verdict['H3_primary']=paired(baseline['host_ms'],candidate['host_ms']) if baseline and candidate else dict(status='unmeasured')
        cap={stage:capacity(trials,max(p['loads']),p['boundary_repeats']) for stage,trials in raw_trials.items()}
        for name,a,b,threshold in (('H4','S1','S2',1.1),('H-main','B0','B4',1.5)):
            verdict[name]=ratio(cap[a],cap[b],threshold) if a in cap and b in cap else dict(status='unmeasured')
        session=dict(session=m['session'],gpu=m['gpu'],profile=p['profile'],plan_sha256=m['plan_sha256'],verdicts=verdict,
                     measurement_warnings=m.get('measurement_warnings',[]),performance_valid=m['performance_valid'],full_round_coverage=full_round_coverage)
        sessions.append(session)
        prefix=re.sub('[^a-zA-Z0-9_-]','_',m['session'])
        for suite in ('E3','E4','E5_density'):
            selected=[d for d in data if d['configuration']['suite']==suite and d['configuration']['size']==(512 if suite=='E4' else 256)]
            plt.figure(figsize=(12,5))
            metric='host_ms' if suite=='E5_density' else 'detection_ms'
            for output in ('flags_cpu','compact'):
                for alg in ('direct','shared','sat64'):
                    group=[d for d in selected if d['configuration']['output']==output and d['configuration']['algorithm']==alg and d['configuration'].get('layout','random')=='random']
                    if not group:continue
                    x=[d['configuration'].get('density',d['configuration']['training'] if suite=='E4' else d['configuration']['bx']) for d in group]
                    y=[median(d[metric].values()) for d in group]
                    ordered=sorted(zip(x,y));plt.plot([v[0] for v in ordered],[v[1] for v in ordered],'o-',label=alg+'/'+output)
            plt.xlabel('Density' if suite=='E5_density' else 'Training width' if suite=='E4' else 'Block x dimension (256 threads)');plt.ylabel(metric);plt.legend()
            save(prefix+'-'+suite,m['session']+' '+suite,'milliseconds',p['rounds'])
        for record in records:
            if record['mode']!='timeline': continue
            path=folder/record['file']; sources[str(path.resolve())]=sha(path)
            frame_rows=[r for r in csv.DictReader(path.read_text().splitlines()) if r['status']=='completed'][:80]
            if not frame_rows: continue
            fig,axes=plt.subplots(2,1,figsize=(11,7))
            origin=min(float(r['gpu_start_ms']) for r in frame_rows)
            host_origin=min(int(r['scheduled_ns']) for r in frame_rows)
            for r in frame_rows:
                slot=int(r['slot']);a=float(r['gpu_start_ms'])-origin;b=float(r['gpu_uploaded_ms'])-origin
                c=float(r['gpu_detected_ms'])-origin;d=float(r['gpu_finished_ms'])-origin
                for start,end,color in ((a,b,'#64748b'),(b,c,'#2563eb'),(c,d,'#059669')):
                    axes[0].broken_barh([(start,max(0,end-start))],(slot-.3,.6),facecolors=color)
                scheduled=(int(r['scheduled_ns'])-host_origin)/1e6
                ready=(int(r['host_ready_ns'])-host_origin)/1e6
                axes[1].plot([scheduled,ready],[slot,slot],color='#64748b',linewidth=3)
            axes[0].set_xlabel('GPU event clock, relative ms (H2D gray / detection blue / return green)')
            axes[1].set_xlabel('Host steady clock, relative ms (scheduled to Host ready)')
            for ax in axes: ax.set_ylabel('Slot')
            save(prefix+'-'+path.stem,'Diagnostic timeline; separate GPU and Host clock origins','milliseconds',len(frame_rows))
        if (folder/'capacity-trials.json').exists():
            trials=read(folder/'capacity-trials.json');fig,axes=plt.subplots(2,1,figsize=(10,8),sharex=True)
            for stage,group in trials.items():
                loads=sorted({t['load'] for t in group})
                for ax,key in zip(axes,('p95_ms','miss_rate')):
                    vals=[max((t[key] for t in group if t['load']==load and t[key] is not None),default=float('nan')) for load in loads]
                    ax.plot(loads,vals,'o-',label=stage)
            axes[0].axhline(10,color='black',linestyle='--');axes[1].axhline(.01,color='black',linestyle='--')
            axes[0].set_ylabel('Completed-frame p95 (ms)');axes[1].set_ylabel('All-scheduled miss rate');axes[1].set_xlabel('Input streams M');axes[0].legend()
            save(prefix+'-capacity','Worst repeat per tested load','ms / fraction',p['boundary_repeats'])
    evidence['sessions']=sessions
    complete_sessions=(len(sessions)>=3 and len({s['session'] for s in sessions})==len(sessions)
                       and len({s['gpu'].split(',')[0] for s in sessions})==1
                       and len({s['plan_sha256'] for s in sessions})==1
                       and all(s['profile']=='confirm' and s['performance_valid'] and s['full_round_coverage'] and not s['measurement_warnings'] for s in sessions))
    evidence['three_session_gate']=complete_sessions
    evidence['measurement_gates_complete']=(complete_sessions and evidence.get('functional',{}).get('manifest',{}).get('complete_design_sample',False)
        and all(s['verdicts'][h].get('rounds',0)>=30 for s in sessions for h in ('H1','H2_primary','H3_primary'))
        and all(s['verdicts'][h].get('status')!='unmeasured' for s in sessions for h in ('H4','H-main')))
    evidence['v2_complete']=False
    evidence['final_review_required']='Review correctness evidence, capacity censoring, bottlenecks, and presentation against the full design before final completion.'
    evidence['H-main_reproduced_support']=complete_sessions and all(s['verdicts']['H-main'].get('supports',False) for s in sessions)
    (args.out/'analysis.json').write_text(json.dumps(evidence,indent=2)+'\n')
    titles=['Question and evaluation budget','CA-CFAR input and exact integer contract','Correctness and Pfa/Pd',
            'B0–B4 and measurement boundaries','Block shape','Local sums and SAT preparation',
            'Candidate return and density','Frame overlap and scheduled arrivals','Capacity and deadline misses','Conclusions and limitations']
    pages=[]
    for i,title in enumerate(titles):
        chosen=([f for f in figures if f in ('pfa','pd','clipping')] if i==2 else
                [f for f in figures if f.endswith('-E3')] if i==4 else
                [f for f in figures if f.endswith('-E4')] if i==5 else
                [f for f in figures if f.endswith('-E5_density')] if i==6 else
                [f for f in figures if '-timeline-' in f] if i==7 else
                [f for f in figures if f.endswith('-capacity')] if i==8 else [])
        text=['256² bins, 20 Hz per input stream, 10 ms deadline; target capacity ratio 1.5×.',
              'uint16 input; uint32 local sums; uint64 SAT; strict fixed-point comparison; ordered Host candidates.',
              'Independent frames; 95% frame-bootstrap intervals. CPU evidence does not certify CUDA.',
              'Pinned/preallocated B0 onward. Compact includes count observation and variable-length copy.',
              '256-thread shapes; paired rounds. Selected confirmation comparison remains frozen.',
              'Direct / Shared / SAT64. SAT time includes both scans, transpose and query.',
              'Artificial flag density is distinct from actual radar scenes; compare equal Host lists.',
              'Scheduled arrivals, bounded queue, oldest-waiting drops, independent slot lifetime.',
              'Completed p95 and all-scheduled misses; repeated adjacent boundaries; censored capacity is a lower bound.',
              'GPU confirmation is pending.' if not sessions else json.dumps([s['verdicts'] for s in sessions])][i]
        pages.append(f'<section><small>{i+1}/10</small><h1>{html.escape(title)}</h1><p>{html.escape(text)}</p>'+''.join(f'<img src="{f}.png">' for f in chosen)+('</section>'))
    (args.out/'presentation.html').write_text('<!doctype html><meta charset="utf-8"><title>Radar Stream Benchmark v2 evidence</title><style>body{font:20px sans-serif;background:#eee}section{background:white;padding:40px;margin:30px;min-height:560px;break-after:page}img{max-width:48%;max-height:450px}small{color:#555}@media print{section{margin:0}}</style>'+''.join(pages))
    (args.out/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--functional',type=Path);p.add_argument('--sessions',type=Path,nargs='*',default=[]);p.add_argument('--out',type=Path,required=True)
    generate(p.parse_args())
