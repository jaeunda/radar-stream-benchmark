"""Paired timing rounds for one suite in a single process, with shuffled order per round."""
import math
from pathlib import Path
from plan import coefficient, group_jobs
from runner import read_csv, sha, write_json

COLUMNS=('id','kind','size','t','a','algorithm','output','bx','by','pad','calls','bank','density','layout','seed','stage_events')


def metric(job): return 'host_ms' if job['suite'].startswith('E5') else 'detection_ms'


def write_jobs(ctx,path,jobs,calls):
    with Path(path).open('w') as f:
        f.write('\t'.join(COLUMNS)+'\n')
        for j in jobs:
            row=dict(id=j['id'],kind=j['kind'],size=j['size'],t=j['training'],a=coefficient(ctx.plan['pfa'],j['training']),algorithm=j['algorithm'],
                     output=j['output'],bx=j['bx'],by=j['by'],pad=j['padding'],calls=calls[j['id']],bank=ctx.bank(j['size']),density=j['density'],
                     layout=j['layout'],seed=ctx.plan['seed'],stage_events=j['stage_events'])
            f.write('\t'.join(str(row[k]) for k in COLUMNS)+'\n')


def execute(ctx,out,name,jobs,calls,rounds):
    jobs_file,order_file,raw=out/f'{name}-jobs.tsv',out/f'{name}-order.tsv',out/f'{name}.csv'
    write_jobs(ctx,jobs_file,jobs,calls)
    with order_file.open('w') as f:
        f.write('round\tjob\n')
        for r in range(rounds):
            order=[j['id'] for j in jobs];ctx.rng.shuffle(order)
            f.writelines(f'{r}\t{i}\n' for i in order)
    ctx.execute('micro-suite','--jobs',jobs_file,'--order',order_file,'--out',raw)
    return raw


def run(ctx,group,out,frozen_calls=None):
    """Pilot calibrates calls; confirmation must reuse the frozen counts unchanged."""
    out=Path(out);out.mkdir(parents=True,exist_ok=True);jobs=group_jobs(group);plan=ctx.plan;warnings=[]
    if frozen_calls is None:
        probe=execute(ctx,out,'calibration',jobs,{j['id']:plan['calls_min'] for j in jobs},1)
        rows={r['job']:r for r in read_csv(probe)};calls={}
        for j in jobs:
            value=float(rows[j['id']][metric(j)])
            if not math.isfinite(value) or value<=0: raise RuntimeError(f"Invalid calibration interval {j['id']}")
            calls[j['id']]=max(plan['calls_min'],math.ceil(plan['target_interval_ms']/value))
    else:
        if set(frozen_calls)!={j['id'] for j in jobs}: raise ValueError('Frozen calls do not match the matrix')
        calls=frozen_calls
    raw=execute(ctx,out,'rounds',jobs,calls,plan['rounds'])
    rows=read_csv(raw)
    if len(rows)!=plan['rounds']*len(jobs): raise RuntimeError('Paired rounds are incomplete')
    by_id={j['id']:j for j in jobs}
    short=sorted({r['job'] for r in rows if float(r[metric(by_id[r['job']])])*int(r['calls'])<10})
    if short and plan['profile']=='confirm' and not plan.get('rehearsal'): warnings.append(f'{len(short)} jobs have a round interval below 10 ms: {short[:5]}')
    write_json(out/'jobs.json',jobs);write_json(out/'calls.json',calls)
    write_json(out/'suite.json',dict(group=group,rounds=plan['rounds'],jobs=len(jobs),warnings=warnings,rounds_sha256=sha(raw)))
    return calls
