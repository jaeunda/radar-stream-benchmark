"""Recompute replay metrics from raw scheduled-frame cohorts; never invent M*."""
import argparse
import csv
import json
import math
from pathlib import Path


def quantile(values,p):
    if not values: return None
    v=sorted(values); index=(len(v)-1)*p
    lo=math.floor(index); hi=math.ceil(index)
    return v[lo]+(v[hi]-v[lo])*(index-lo)


def summarize(rows,deadline_ms=10,sensors=None,duration_s=None):
    if not rows: raise ValueError('Empty cohort')
    ids={(int(r['sensor_id']),int(r['frame_id'])) for r in rows}
    if len(ids)!=len(rows): raise ValueError('Duplicate scheduled frame')
    if sensors is not None:
        period=50000000;duration_ns=int(duration_s*1e9)
        expected={(m,j):j*period+m*period//sensors for j in range(math.ceil(duration_ns/period))
                  for m in range(sensors) if j*period+m*period//sensors<duration_ns}
        if ids!=set(expected): raise ValueError('Scheduled cohort is incomplete')
        origin=min(int(r['scheduled_ns']) for r in rows)
        if any(int(r['scheduled_ns'])-origin!=expected[(int(r['sensor_id']),int(r['frame_id']))] for r in rows):
            raise ValueError('Scheduled arrival grid changed')
    statuses={r['status'] for r in rows}
    if not statuses <= {'completed','dropped','failed'}: raise ValueError('Unfinished cohort')
    latency=[(int(r['host_ready_ns'])-int(r['scheduled_ns']))/1e6 for r in rows if r['status']=='completed']
    issued=[(int(r['enqueued_ns'])-int(r['scheduled_ns']))/1e6 for r in rows]
    if any(x<0 for x in latency+issued): raise ValueError('Invalid timestamps')
    def miss(r): return r['status']!='completed' or (int(r['host_ready_ns'])-int(r['scheduled_ns']))/1e6>deadline_ms
    for r in rows:
        if r['status']=='completed' and not (int(r['scheduled_ns'])<=int(r['enqueued_ns'])<=int(r['dequeued_ns'])<=int(r['host_ready_ns'])):
            raise ValueError('Completed frame timestamps are out of order')
        if 'deadline_miss' in r and int(r['deadline_miss'])!=int(miss(r)):
            raise ValueError('Recorded deadline miss disagrees with timestamps/status')
    misses=sum(map(miss,rows)); p95=quantile(latency,.95)
    sensor_rates={str(m):sum(miss(r) for r in rows if int(r['sensor_id'])==m)/sum(int(r['sensor_id'])==m for r in rows) for m,_ in ids}
    first=min(int(r['scheduled_ns']) for r in rows)
    def window(a,b):
        group=[r for r in rows if a<=(int(r['scheduled_ns'])-first)/1e9<b and r['status']=='completed']
        return dict(completed=len(group),latency_p95_ms=quantile([(int(r['host_ready_ns'])-int(r['scheduled_ns']))/1e6 for r in group],.95),
                    queue_wait_p95_ms=quantile([(int(r['dequeued_ns'])-int(r['enqueued_ns']))/1e6 for r in group],.95))
    duration=(max(int(r['scheduled_ns']) for r in rows)-first)/1e9
    return dict(throughput_completed_fps=len(latency)/duration_s if duration_s else None,
                max_queue_depth=max((int(r.get('queue_depth',0)) for r in rows),default=0),
                scheduled=len(rows),completed=len(latency),dropped=sum(r['status']=='dropped' for r in rows),
                failed=sum(r['status']=='failed' for r in rows),miss_rate=misses/len(rows),p95_ms=p95,p99_ms=quantile(latency,.99),
                issuance_p50_ms=quantile(issued,.5),issuance_p95_ms=quantile(issued,.95),issuance_p99_ms=quantile(issued,.99),
                host_replay_limited=quantile(issued,.99)>1,per_sensor_miss_rate=sensor_rates,
                first_20s=window(0,20),last_20s=window(max(0,duration-20),duration+1),
                passed=p95 is not None and p95<=deadline_ms and misses/len(rows)<=.01)


def capacity(trials,cap,repeats=3):
    groups={m:[t for t in trials if t['load']==m] for m in {t['load'] for t in trials}}
    passed=[m for m,g in groups.items() if len(g)>=repeats and all(t['passed'] for t in g)]
    if not passed: return dict(status='no_confirmed_pass',value=None)
    best=max(passed)
    if best==cap: return dict(status='lower_bound',value=best)
    above=groups.get(best+1,[])
    if len(above)<repeats: return dict(status='adjacent_boundary_unconfirmed',value=best)
    return dict(status='maximum_tested_pass',value=best,
                nonmonotonic=any(m<best and not all(t['passed'] for t in g) for m,g in groups.items()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('frames',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(summarize(list(csv.DictReader(a.frames.read_text().splitlines()))),indent=2)+'\n')
