"""Evidence audit: completeness, denominators, identity, and the requirement ledger."""
from pathlib import Path
from plan import group_jobs
from runner import read_csv, read_json, sha, write_json
from stats import capacities
from trials import capacity, summarize


def session_audit(run,plan,binary_backend):
    run=Path(run);checks=[]
    def check(name,ok,detail=''): checks.append(dict(check=name,status='pass' if ok else 'fail',detail=str(detail)))
    runtimes=sorted(p.name for p in (run/'validation').iterdir()) if (run/'validation').exists() else []
    check('correctness ran in every runtime',bool(runtimes),runtimes)
    bad=0
    for rt in runtimes:
        rows=read_csv(run/'validation'/rt/'correctness.csv');bad+=sum(int(r['sum_mismatches'])+int(r['flag_mismatches'])+int(r['list_mismatches']) for r in rows)
        check(f'correctness rows {rt}',len(rows)>0,len(rows))
    check('zero sum, flag and list mismatches',bad==0,bad)
    for group in ('h1','h2','h3','integration'):
        path=run/group/'rounds.csv'
        ok=path.exists()
        check(f'{group} present',ok)
        if ok:
            rows=read_csv(path);jobs=group_jobs(group);want={(r,j['id']) for r in range(plan['rounds']) for j in jobs}
            check(f'{group} paired-round coverage',{(int(r['round']),r['job']) for r in rows}==want,len(rows))
            check(f'{group} hash',sha(path)==read_json(run/group/'suite.json')['rounds_sha256'])
    stages=capacities(run)
    for name in ('B0','B1','B2','B3','B4','S1','S2','S4'):
        check(f'capacity {name} present',name in stages)
    for name,s in stages.items():
        folder=run/'capacity'/(s.get('alias_of') or name)
        for t in read_json(folder/'trials.json'):
            ok=t['scheduled']==t['completed']+t['dropped']+t['failed'] and sha(folder/t['file'])==t['sha256']
            if not ok: check(f"{name} M={t['load']} denominator and hash",False,t['file'])
            # Python recomputes each C++ summary from the raw cohort.
            again=summarize(read_csv(folder/t['file']),sensors=t['load'],duration_s=t['seconds'],burst=t['burst'])
            if again['passed']!=t['passed'] or abs((again['p95_ms'] or 0)-(t['p95_ms'] or 0))>1e-6 or abs(again['miss_rate']-t['miss_rate'])>1e-9:
                check(f"{name} M={t['load']} denominator and hash",False,'summary differs from raw cohort: '+t['file'])
        again=capacity(read_json(folder/'trials.json'),plan.get('load_cap',plan['loads'][-1]),plan['boundary_repeats'])
        if (again['status'],again['value'])!=(s['capacity']['status'],s['capacity']['value']): check(f'{name} capacity recomputed',False,again)
    check('all denominators, cohort hashes and recomputed summaries',not any(c['check'].endswith('denominator and hash') or c['check'].endswith('capacity recomputed') for c in checks))
    check('capacity boundaries closed or censored',all(s['capacity']['status'] in ('maximum_tested_pass','lower_bound','no_confirmed_pass') for s in stages.values()),{k:s['capacity']['status'] for k,s in stages.items()})
    check('backend is CUDA',binary_backend=='cuda',binary_backend)
    timeline=run/'timeline'
    check('timelines present',timeline.exists() and len(list(timeline.glob('*.csv.gz')))>=4)
    fails=[c for c in checks if c['status']=='fail']
    result=dict(status='pass' if not fails else 'fixture' if binary_backend=='cpu_fixture' and all(c['check']=='backend is CUDA' for c in fails) else 'fail',checks=checks,failures=[c['check'] for c in fails])
    write_json(run/'audit.json',result);return result
