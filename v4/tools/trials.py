"""Recompute replay metrics from raw scheduled-frame cohorts; never invent M*."""
import math


def quantile(values,p):
    if not values: return None
    v=sorted(values); index=(len(v)-1)*p
    lo=math.floor(index); hi=math.ceil(index)
    return v[lo]+(v[hi]-v[lo])*(index-lo)


def summarize(rows,deadline_ms=10,sensors=None,duration_s=None,burst=False):
    if not rows: raise ValueError('Empty cohort')
    ids={(int(r['sensor_id']),int(r['frame_id'])) for r in rows}
    if len(ids)!=len(rows): raise ValueError('Duplicate scheduled frame')
    if sensors is not None:
        period=50000000;duration_ns=int(duration_s*1e9)
        phase=lambda m:0 if burst else m*period//sensors
        expected={(m,j):j*period+phase(m) for j in range(math.ceil(duration_ns/period)) for m in range(sensors) if j*period+phase(m)<duration_ns}
        if ids!=set(expected): raise ValueError('Scheduled cohort is incomplete')
        origin=min(int(r['scheduled_ns']) for r in rows)
        if any(int(r['scheduled_ns'])-origin!=expected[(int(r['sensor_id']),int(r['frame_id']))] for r in rows):
            raise ValueError('Scheduled arrival grid changed')
    statuses={r['status'] for r in rows}
    if not statuses<={'completed','dropped','failed'}: raise ValueError('Unfinished cohort')
    done=[r for r in rows if r['status']=='completed']
    latency=[(int(r['host_ready_ns'])-int(r['scheduled_ns']))/1e6 for r in done]
    issued=[(int(r['enqueued_ns'])-int(r['scheduled_ns']))/1e6 for r in rows if int(r['enqueued_ns'])]
    if any(x<0 for x in latency+issued): raise ValueError('Invalid timestamps')
    def miss(r): return r['status']!='completed' or (int(r['host_ready_ns'])-int(r['scheduled_ns']))/1e6>deadline_ms
    for r in done:
        if not int(r['scheduled_ns'])<=int(r['enqueued_ns'])<=int(r['dequeued_ns'])<=int(r['host_ready_ns']):
            raise ValueError('Completed frame timestamps are out of order')
    for r in rows:
        if 'deadline_miss' in r and int(r['deadline_miss'])!=int(miss(r)): raise ValueError('Recorded deadline miss disagrees with timestamps/status')
    misses=sum(map(miss,rows)); p95=quantile(latency,.95)
    per={}
    for r in rows:
        s=per.setdefault(r['sensor_id'],[0,0]);s[0]+=miss(r);s[1]+=1
    sensor_rates=[v[0]/v[1] for v in per.values()]
    first=min(int(r['scheduled_ns']) for r in rows)
    def window(a,b):
        group=[r for r in done if a<=(int(r['scheduled_ns'])-first)/1e9<b]
        return dict(completed=len(group),latency_p95_ms=quantile([(int(r['host_ready_ns'])-int(r['scheduled_ns']))/1e6 for r in group],.95),
                    queue_wait_p95_ms=quantile([(int(r['dequeued_ns'])-int(r['enqueued_ns']))/1e6 for r in group],.95))
    span=(max(int(r['scheduled_ns']) for r in rows)-first)/1e9
    batch=[int(r['batch_size']) for r in done if 'batch_size' in r]
    collect=[(int(r['batch_submit_ns'])-int(r['dequeued_ns']))/1e6 for r in done if 'batch_submit_ns' in r]
    return dict(throughput_completed_fps=len(latency)/duration_s if duration_s else None,
                max_queue_depth=max((int(r.get('queue_depth',0)) for r in rows),default=0),
                scheduled=len(rows),completed=len(latency),dropped=sum(r['status']=='dropped' for r in rows),
                failed=sum(r['status']=='failed' for r in rows),miss_rate=misses/len(rows),p50_ms=quantile(latency,.5),p95_ms=p95,p99_ms=quantile(latency,.99),
                issuance_p50_ms=quantile(issued,.5),issuance_p95_ms=quantile(issued,.95),issuance_p99_ms=quantile(issued,.99),
                host_replay_limited=(quantile(issued,.99) or 0)>1,worst_sensor_miss_rate=max(sensor_rates),
                first_20s=window(0,20),last_20s=window(max(0,span-20),span+1),
                mean_batch_size=sum(batch)/len(batch) if batch else None,partial_batches=sum(b<max(batch) for b in batch) if batch else 0,
                collection_wait_p95_ms=quantile(collect,.95),
                passed=p95 is not None and p95<=deadline_ms and misses/len(rows)<=.01)


def capacity(trials,cap,repeats=3):
    groups={m:[t for t in trials if t['load']==m] for m in {t['load'] for t in trials}}
    passed=[m for m,g in groups.items() if len(g)>=repeats and all(t['passed'] for t in g)]
    if not passed: return dict(status='no_confirmed_pass',value=None)
    best=max(passed)
    if best>=cap: return dict(status='lower_bound',value=best)
    above=groups.get(best+1,[])
    if len(above)<repeats: return dict(status='adjacent_boundary_unconfirmed',value=best)
    return dict(status='maximum_tested_pass',value=best,
                nonmonotonic=any(m<best and not all(t['passed'] for t in g) for m,g in groups.items()))
