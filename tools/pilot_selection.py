"""Deterministic pilot choices from raw timing records; no confirmation reselection."""
import csv
from copy import deepcopy
from statistics import median


def select_stages(records,root):
    candidates=[]
    for record in records:
        if record['mode']!='micro': continue
        c=record['configuration']
        if c['size']!=256 or c['training']!=4: continue
        rows=list(csv.DictReader((root/record['file']).read_text().splitlines()))
        candidates.append((c,rows))
    def pick(suite,predicate,metric):
        groups={}
        for c,rows in candidates:
            if c['suite']!=suite or not predicate(c): continue
            key=(c['algorithm'],c['bx'],c['by'],c['output'],c['padding'])
            group=groups.setdefault(key,[c,[]]);group[1].extend(float(r[metric]) for r in rows)
        if not groups: raise ValueError('Pilot lacks required comparisons')
        return deepcopy(min(groups.values(),key=lambda g:median(g[1]))[0])
    b0=dict(suite='capacity',size=256,training=4,algorithm='direct',bx=16,by=16,padding=0,output='flags_cpu',streams=1)
    b1=pick('E3',lambda c:True,'detection_ms')
    b2=pick('integration',lambda c:c['output']=='flags_cpu','detection_ms')
    b3=pick('integration',lambda c:all(c[k]==b2[k] for k in ('algorithm','bx','by','padding')),'host_ms')
    return dict(B0=b0,B1=b1,B2=b2,B3=b3,B4=deepcopy(b3))


def next_boundary_load(trials,cap):
    """Refine every observed pass->fail interval; retain nonmonotone raw points."""
    groups={m:[t for t in trials if t['load']==m] for m in {t['load'] for t in trials}}
    passed=sorted(m for m,g in groups.items() if all(t['passed'] for t in g))
    if not passed or max(passed)>=cap: return None
    low=max(passed)
    upper=min((m for m in groups if m>low),default=cap)
    if upper-low<=1: return None
    return (low+upper)//2
