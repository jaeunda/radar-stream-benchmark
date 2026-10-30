"""Invoke the C++ capacity and replay commands; compress raw cohorts and record hashes."""
from pathlib import Path
from plan import coefficient
from runner import gzip_file, read_json, sha, write_json


def arguments(ctx,config,batch=1):
    plan=ctx.plan
    return ['--size',config['size'],'--t',config['training'],'--a',coefficient(plan['pfa'],config['training']),'--algorithm',config['algorithm'],'--output',config['output'],
            '--bx',config['bx'],'--by',config['by'],'--pad',config['padding'],'--streams',config['streams'],'--batch',batch,'--bank',ctx.bank(config['size']),'--warmup-seconds',plan['warmup_s']]


def seal(folder,trials):
    for t in trials:
        t['sha256']=sha(gzip_file(Path(folder)/t['file']));t['file']+='.gz'
    return trials


def trial(ctx,config,load,out,name,mode='replay',seconds=None,burst=False,batch=1):
    raw=Path(out)/f'{name}.csv'
    ctx.execute('replay','--mode',mode,*arguments(ctx,config,batch),'--sensors',load,'--seconds',seconds or ctx.plan['duration_s'],'--burst',int(burst),'--out',raw)
    summary=read_json(str(raw)+'.json')[0];Path(str(raw)+'.json').unlink()
    return seal(out,[summary])[0]


def search(ctx,label,config,ladder,cap,out):
    plan=ctx.plan
    ctx.execute('capacity','--label',label,*arguments(ctx,config),'--ladder',','.join(map(str,ladder)),'--cap',cap,'--repeats',plan['boundary_repeats'],
                '--max-trials',plan.get('max_trials_per_stage',40),'--seconds',plan['duration_s'],'--out',out,echo=True)
    result=read_json(Path(out)/'capacity.json')
    if not result['boundary_closed']: ctx.warnings.append(f'{label}: trial budget exhausted before the boundary closed')
    write_json(Path(out)/'trials.json',seal(out,read_json(Path(out)/'trials.json')));return result


def replay_check(ctx,config,loads,out):
    """Dummy consumer: scheduled, issued and dropped counts of the Host supply alone."""
    ctx.execute('replay-check',*arguments(ctx,config),'--loads',','.join(map(str,loads)),'--seconds',ctx.plan['host_audit_s'],'--out',out)
    rows=seal(out,read_json(Path(out)/'trials.json'));write_json(Path(out)/'replay_check.json',rows);return rows
