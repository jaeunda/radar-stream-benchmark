"""Deterministic pilot choices and the confirmation freeze; no later reselection."""
import math
from copy import deepcopy
from statistics import median
from plan import replay_config
from runner import read_csv, read_json


def load_group(folder):
    jobs={j['id']:j for j in read_json(folder/'jobs.json')}
    rows={}
    for r in read_csv(folder/'rounds.csv'): rows.setdefault(r['job'],[]).append(r)
    return jobs,rows


def pick(jobs,rows,suite,predicate,metric):
    groups=[(j,median(float(r[metric]) for r in rows[i])) for i,j in jobs.items() if j['suite']==suite and predicate(j)]
    if not groups: raise ValueError(f'Pilot lacks {suite} comparisons')
    return deepcopy(min(groups,key=lambda g:g[1])[0])


def select_stages(run):
    h1=load_group(run/'h1');integration=load_group(run/'integration')
    operating=lambda j:j['size']==256 and j['training']==4
    b0=dict(size=256,training=4,algorithm='direct',bx=16,by=16,padding=0,output='flags_cpu',streams=1)
    b1=pick(*h1,'E3',operating,'detection_ms')
    b2=pick(*integration,'integration',lambda j:j['output']=='flags_cpu','detection_ms')
    b3=pick(*integration,'integration',lambda j:all(j[k]==b2[k] for k in ('algorithm','bx','by','padding')),'host_ms')
    return dict(B0=b0,B1=replay_config(b1),B2=replay_config(b2),B3=replay_config(b3))


def choose_streams(capacities):
    """Fewest streams with the highest capacity; more streams need a strictly larger M*."""
    best=1;base=capacities['S1']
    if base['status'] not in ('maximum_tested_pass','lower_bound'): return best,'S1 has no confirmed capacity'
    for streams in (2,4):
        c=capacities[f'S{streams}']
        if c['status'] in ('maximum_tested_pass','lower_bound') and c['value']>capacities[f'S{best}']['value']: best=streams
    return best,'largest pilot M* with the fewest streams'


def ladder(pilot_value,cap):
    m=pilot_value or 1
    return sorted({1,4,*(min(cap,max(1,math.ceil(m*f))) for f in (.5,.75,1,1.25,1.5,2))})


def load_cap(values,coarse):
    """First coarse load at least twice the largest pilot capacity."""
    want=2*max([v for v in values if v] or [1])
    return next((m for m in coarse if m>=want),coarse[-1])


def freeze(plan,stages,capacities,calls,evidence_sha256,source_sha256,gpu_model,bank_sha256):
    cap=load_cap([c['value'] for c in capacities.values()],plan['loads'])
    frozen=deepcopy(plan)
    frozen.update(profile='confirm',frozen=True,seed=plan['confirm_seed'],rounds=plan['confirm_rounds'],duration_s=plan['confirm_duration_s'],
                  functional_frames=plan['confirm_functional_frames'],stages=stages,calls_by_job=calls,pilot_evidence_sha256=evidence_sha256,
                  source_tree_sha256=source_sha256,required_gpu_model=gpu_model,bank_sha256=bank_sha256,load_cap=cap,
                  ladders={k:ladder(capacities[k]['value'],cap) for k in capacities},pilot_capacity=capacities)
    return frozen
