"""Capacity boundary search. Every load runs a full scheduled cohort from a fresh process.

Coarse loads ascend until two consecutive failures show the local trend, the interval is
refined by bisection, and the final passing load and the next integer are repeated.
"""
from pathlib import Path
from plan import coefficient
from runner import gzip_file, read_csv, sha, write_json
from trials import capacity, summarize


def trial(ctx,config,load,out,name,mode='replay',seconds=None,burst=False,batch=1):
    plan=ctx.plan;seconds=seconds or plan['duration_s'];raw=Path(out)/f'{name}.csv'
    ctx.execute('replay','--mode',mode,'--size',config['size'],'--t',config['training'],'--a',coefficient(plan['pfa'],config['training']),
                '--algorithm',config['algorithm'],'--output',config['output'],'--bx',config['bx'],'--by',config['by'],'--pad',config['padding'],
                '--streams',config['streams'],'--batch',batch,'--bank',ctx.bank(config['size']),'--sensors',load,'--seconds',seconds,
                '--warmup-seconds',plan['warmup_s'],'--burst',int(burst),'--out',raw,timeout=max(900,seconds*4))
    rows=read_csv(raw)
    summary=summarize(rows,sensors=load,duration_s=seconds,burst=burst)
    summary.update(load=load,file=raw.name+'.gz',mode=mode,seconds=seconds,burst=burst,batch=batch,streams=config['streams'])
    gzipped=gzip_file(raw);summary['sha256']=sha(gzipped)
    return summary


def tested(trials): return {m:[t for t in trials if t['load']==m] for m in {t['load'] for t in trials}}


def search(ctx,label,config,ladder,cap,out):
    """Returns (trials, capacity) with the raw cohort of every executed load retained."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True);plan=ctx.plan;repeats=plan['boundary_repeats'];trials=[]
    def measure(load):
        repeat=sum(t['load']==load for t in trials)
        t=trial(ctx,config,load,out,f'{label}-m{load}-r{repeat}');t['repeat']=repeat
        trials.append(t);write_json(out/'trials.json',trials)
        print(f"  {label} M={load} repeat {repeat}: p95 {t['p95_ms']} ms, miss {t['miss_rate']:.4f}, {'pass' if t['passed'] else 'fail'}",flush=True)
        return t
    failures=0
    for load in sorted(set(ladder)|{1,4}):
        if load>cap: break
        failures=0 if measure(load)['passed'] else failures+1
        if failures==2: break
    for _ in range(plan.get('max_trials_per_stage',40)):
        groups=tested(trials);ok=[m for m,g in groups.items() if all(t['passed'] for t in g)]
        if not ok: break
        low=max(ok);upper=min((m for m in groups if m>low),default=None)
        if low<cap and upper is None: upper=min(cap,low*2) if low*2>low+1 else low+1
        if low<cap and upper not in groups: measure(upper);continue
        if low<cap and upper-low>1: measure((low+upper)//2);continue
        if len(groups[low])<repeats: measure(low);continue
        if low>=cap: break
        if len(groups[low+1])<repeats: measure(low+1);continue
        break
    else: ctx.warnings.append(f'{label}: trial budget exhausted before the boundary closed')
    result=capacity(trials,cap,repeats)
    result['host_replay_limited_near_boundary']=any(t['host_replay_limited'] for t in trials if result['value'] and result['value']<=t['load']<=result['value']+1)
    write_json(out/'capacity.json',result);return trials,result


def replay_check(ctx,config,loads,out):
    """Dummy consumer: scheduled, issued and dropped counts of the Host supply alone."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for load in loads:
        rows.append(trial(ctx,config,load,out,f'host-m{load}',mode='replay_host',seconds=ctx.plan['host_audit_s']))
    write_json(out/'replay_check.json',rows);return rows
