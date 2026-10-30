"""Inline v3 figures from unchanged v2 evidence; never runs timed experiments.

Every figure exports PNG, SVG, plotted data, source hashes and explicit scope.
The notebook imports this file outside SOURCE to preserve v2 source identity.
"""
import csv
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Visualizer:
    def __init__(self, out, environment=None):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.environment = environment or {}
        self.index = []

    def read(self, path):
        path = Path(path)
        return list(csv.DictReader(path.read_text().splitlines()))

    def save(self, fig, name, data, sources=(), scope='CPU correctness; no performance measurement'):
        """Display exactly the figure exported, with portable source identities."""
        fig.tight_layout()
        for suffix in ('png', 'svg'):
            fig.savefig(self.out / f'{name}.{suffix}', dpi=160, bbox_inches='tight')
        (self.out / f'{name}.data.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        meta = dict(name=name, scope=scope, sources=[dict(path=str(p), sha256=sha(p)) for p in sources],
                    plotting_source_sha256=sha(Path(__file__)), gpu=self.environment.get('gpu'),
                    session=self.environment.get('session_id'), data_file=f'{name}.data.json')
        (self.out / f'{name}.meta.json').write_text(json.dumps(meta, indent=2) + '\n')
        self.index.append(meta)
        (self.out / 'index.json').write_text(json.dumps(self.index, indent=2) + '\n')
        try:
            from IPython.display import display
            display(fig)
        except ImportError:
            print('Saved figure:', self.out / f'{name}.png')
        finally:
            plt.close(fig)

    def concepts(self, config):
        c = json.loads(Path(config).read_text())
        g = c['cfar']['guard_radius']; r = g + c['cfar']['training_width']
        y, x = np.mgrid[-r:r+1, -r:r+1]
        window = np.full(x.shape, 2); window[(abs(x) <= g) & (abs(y) <= g)] = 1; window[r, r] = 0
        fig, ax = plt.subplots(figsize=(7, 6))
        from matplotlib.colors import ListedColormap
        im = ax.imshow(window, cmap=ListedColormap(['#dc2626', '#cbd5e1', '#2563eb']), vmin=-.5, vmax=2.5,
                       extent=(-r-.5, r+.5, r+.5, -r-.5))
        fig.colorbar(im, ax=ax, ticks=[0, 1, 2]).ax.set_yticklabels(['CUT', 'Guard', 'Training'])
        ax.set(xlabel='Column offset (bins)', ylabel='Row offset (bins)', title=f'CA-CFAR window: g={g}, t={r-g}; strict > threshold')
        self.save(fig, '01-cfar-window', dict(window=window.tolist(), guard=g, outer_radius=r), [config], 'Conceptual geometry from the actual configuration')
        fig, ax = plt.subplots(figsize=(12, 3)); ax.axis('off')
        labels = ['uint16 power map', 'Local training sum\nDirect / Shared / SAT64', 'Strict integer\nthreshold', 'Flags / stable compaction', 'Ordered Host list']
        for i, label in enumerate(labels):
            xx = i * 2.35
            ax.add_patch(Rectangle((xx, .5), 2.05, 1, facecolor='#dbeafe', edgecolor='#2563eb'))
            ax.text(xx+1.025, 1, label, ha='center', va='center', fontsize=9, wrap=True)
            if i < 4: ax.annotate('', (xx+2.35, 1), (xx+2.05, 1), arrowprops=dict(arrowstyle='->'))
        ax.set(xlim=(-.1, 11.6), ylim=(0, 2), title='Detection and return paths (conceptual; no measured timing)')
        self.save(fig, '02-pipeline', dict(stages=labels), [config], 'Conceptual pipeline; algorithms are alternatives')

    def build(self, log):
        import re
        text = Path(log).read_text()
        tests = re.findall(r'Test:\s+([^\n]+).*?Test (Passed|Failed)\.', text, re.S)
        if not tests:
            print('No individual CTest outcomes found; raw log retained.'); return
        names, states = zip(*tests)
        fig, ax = plt.subplots(figsize=(9, max(3, len(names)*.4)))
        ax.barh(names, [1]*len(names), color=['#059669' if s == 'Passed' else '#dc2626' for s in states])
        for i, state in enumerate(states): ax.text(.5, i, state, ha='center', va='center', color='white')
        ax.set(xticks=[], xlabel='Recorded CTest outcome (not a timing)', title='Build correctness gates')
        self.save(fig, '03-test-outcomes', dict(tests=list(names), outcomes=list(states)), [log], 'Actual CTest outcomes; no per-cell CUDA maps are recorded by these tests')

    @staticmethod
    def local_sums(power, g, t):
        h, w = power.shape; r = g+t
        sat = np.pad(power.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        yy, xx = np.mgrid[r:h-r, r:w-r]
        def box(radius):
            return sat[yy+radius+1, xx+radius+1]-sat[yy-radius, xx+radius+1]-sat[yy+radius+1, xx-radius]+sat[yy-radius, xx-radius]
        sums = np.zeros((h, w)); sums[r:h-r, r:w-r] = box(r)-box(g)
        valid = np.zeros((h, w), dtype=bool); valid[r:h-r, r:w-r] = True
        return sums, valid

    def maps(self, name, power, sums, flags, g, t, a, sources, truth=None, recorded=None, continuous=None):
        expected, valid = self.local_sums(power, g, t)
        # Quantized sums/threshold comparisons are exact in this range (<2**53).
        oracle = valid & (power.astype(np.uint64)*np.uint64(2**32) > np.uint64(a)*expected.astype(np.uint64))
        threshold = sums*a/2**32
        margin = np.where(valid, power-threshold, np.nan)
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        label = name if recorded is None else f"Condition {recorded['condition']}: {recorded['suite']}, t={t}, Pfa={recorded['pfa']}, SNR={recorded['snr_db']} dB; frame {recorded['frame']}"
        fig.suptitle(label)
        images = [power, np.where(valid, sums, np.nan), np.where(valid, threshold, np.nan), margin, flags, flags.astype(int)-oracle.astype(int)]
        titles = ['Input power (uint16 units)', 'Training sum (uint16 units)', 'Fixed-point threshold (uint16 units)',
                  'CUT minus threshold (uint16 units)', 'Detection mask'+('; truth is a red cross' if truth is not None else ''), 'Recorded flag minus independent oracle']
        for ax, values, title in zip(axes.flat, images, titles):
            limits = dict(vmin=-1,vmax=1) if 'flag minus' in title else dict(vmin=0,vmax=1) if title.startswith('Detection mask') else {}
            im = ax.imshow(values, origin='lower', cmap='coolwarm' if 'minus' in title else 'viridis', **limits)
            fig.colorbar(im, ax=ax, shrink=.75); ax.set(title=title, xlabel='Column (bins)', ylabel='Row (bins)')
        yy, xx = np.where(flags)
        axes[0, 0].scatter(xx, yy, s=35, facecolors='none', edgecolors='red', label=f'{len(xx)} candidates')
        if truth is not None:
            for ax in (axes[0, 0], axes[1, 1]): ax.scatter([truth[1]], [truth[0]], marker='x', color='red', s=80)
        axes[0, 0].legend(loc='upper right')
        data = dict(power=power.tolist(), training_sum=sums.tolist(), valid=valid.astype(int).tolist(),
                    flags=flags.astype(int).tolist(), oracle_flags=oracle.astype(int).tolist(), coefficient=a,
                    guard=g, training=t, truth_yx=truth, oracle_sum_difference=(sums-expected).tolist(), recorded_counts=recorded)
        self.save(fig, name+'-maps', data, sources)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes[0].hist(power.ravel(), bins=64); axes[0].set(xlabel='Power (uint16 units)', ylabel='Cells', title='Power distribution')
        row = truth[0] if truth is not None else power.shape[0]//2
        axes[1].plot(power[row], label='CUT'); axes[1].plot(np.where(valid[row], threshold[row], np.nan), label='threshold')
        axes[1].set(xlabel='Column (bins)', ylabel='Power (uint16 units)', title=f'Row {row} profile'); axes[1].legend()
        indices = np.flatnonzero(flags)
        axes[2].scatter(np.arange(len(indices)), indices, s=10)
        axes[2].set(xlabel='Candidate order', ylabel='Linear bin index', title=f'Ordered list ({len(indices)} candidates)')
        self.save(fig, name+'-profiles', dict(row=row, candidates=indices.tolist(), sum_mismatches=int(np.count_nonzero(sums-expected))), sources)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, values, title in zip(axes, [valid, sums-expected], ['Valid CUT region (excluded border is zero)', 'Recorded training sum minus independent oracle']):
            im = ax.imshow(values, origin='lower', cmap='coolwarm'); fig.colorbar(im, ax=ax)
            ax.set(title=title, xlabel='Column (bins)', ylabel='Row (bins)')
        self.save(fig, name+'-sum-agreement', dict(valid=valid.astype(int).tolist(), sum_difference=(sums-expected).tolist()), sources)
        if continuous is not None:
            quant_error = power/128-continuous
            cont_sums, _ = self.local_sums(continuous, g, t)
            # Continuous v2 oracle uses the unrounded design coefficient, not A/2**32.
            pfa = float(recorded['pfa']); n = (2*(g+t)+1)**2-(2*g+1)**2
            coef = np.expm1(-np.log(pfa)/n)
            cont_flags = valid & (continuous > coef*cont_sums)
            clipped = np.floor(continuous*128+.5)>65535
            fig, axes = plt.subplots(2, 2, figsize=(12, 9))
            fig.suptitle(label)
            for ax, values, title in zip(axes.flat, [quant_error, cont_flags.astype(int), flags.astype(int)-cont_flags.astype(int), clipped],
                                         ['Quantized / 128 minus continuous', 'Continuous detection mask', 'Quantized minus continuous flags', 'Clipped cells before uint16 saturation']):
                im=ax.imshow(values, origin='lower', cmap='coolwarm'); fig.colorbar(im, ax=ax)
                ax.set(title=title, xlabel='Column (bins)', ylabel='Row (bins)')
            self.save(fig, name+'-quantization', dict(continuous=continuous.tolist(), quantization_error=quant_error.tolist(),
                continuous_flags=cont_flags.astype(int).tolist(), disagreement_cells=int(np.count_nonzero(flags!=cont_flags)),
                clipped_cells=int(np.count_nonzero(clipped)), clipping_mask=clipped.astype(int).tolist()), sources)

    def scene(self, folder):
        folder = Path(folder); c = json.loads((folder/'config.json').read_text())
        shape = c['input']['height'], c['input']['width']; f = c['cfar']
        power = np.fromfile(folder/'scene.bin', dtype='<u2').reshape(shape)
        rows = self.read(folder/'reference.csv')
        sums = np.array([int(r['training_sum']) for r in rows]).reshape(shape)
        flags = np.array([int(r['flag']) for r in rows]).reshape(shape)
        self.maps('04-smoke', power, sums, flags, f['guard_radius'], f['training_width'], f['coefficient'],
                  [folder/p for p in ('scene.bin', 'reference.csv', 'config.json')])

    def functional(self, folder, binary):
        import subprocess
        folder = Path(folder); rows = self.read(folder/'frames.csv')
        manifest = json.loads((folder/'manifest.json').read_text()); size=manifest['size']
        summary = json.loads((folder/'summary.json').read_text())
        sources = [folder/p for p in ('frames.csv', 'summary.json', 'manifest.json')]
        conditions = sorted({int(r['condition']) for r in rows})
        for suite in ('pfa', 'pd'):
            group = [r for r in rows if r['suite']==suite]; ids=sorted({int(r['condition']) for r in group})
            first = {i: next(r for r in group if int(r['condition'])==i) for i in ids}
            fig, ax = plt.subplots(figsize=(10, 5))
            for kind, offset in (('continuous', -.06), ('quantized', .06)):
                points=[next(s for s in summary if s['condition']==i and s['kind']==kind) for i in ids]
                xs=[float(first[i]['snr_db']) if suite=='pd' else i for i in ids]
                means=[s['mean'] for s in points]
                ax.errorbar(np.array(xs)+offset, means, yerr=[[max(0,s['mean']-s['ci95'][0]) for s in points],
                    [max(0,s['ci95'][1]-s['mean']) for s in points]], fmt='o-' if suite=='pd' else 'o', label=kind+' frame bootstrap 95%')
                if suite=='pd':
                    n=manifest['frames_per_condition']; z=1.95996398454; p=np.array(means); den=1+z*z/n
                    center=(p+z*z/(2*n))/den; half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
                    ax.vlines(np.array(xs)+offset, np.maximum(0,center-half), np.minimum(1,center+half), alpha=.4, label=kind+' Wilson 95%')
            if suite=='pfa':
                ax.scatter(ids, [float(first[i]['pfa']) for i in ids], marker='x', color='black', label='Design Pfa')
                ax.set_yscale('log'); ax.set_xticks(ids, [f"t={first[i]['training']}\nPfa={first[i]['pfa']}" for i in ids])
            ax.set(xlabel='SNR (dB)' if suite=='pd' else 'Condition', ylabel='Probability', title=f'{suite.upper()}: independent frames; CPU evidence')
            ax.legend(fontsize=8)
            self.save(fig, '05-'+suite, dict(summary=[s for s in summary if s['condition'] in ids], conditions=first), sources)
        metrics=[('continuous_count','Continuous candidates'),('quantized_count','Quantized candidates'),
                 ('candidate_disagreement','Different decisions'),('clipping_count','Clipped cells')]
        fig, axes=plt.subplots(2,2,figsize=(14,8))
        for ax,(key,label) in zip(axes.flat,metrics):
            ax.boxplot([[int(r[key]) for r in rows if int(r['condition'])==i] for i in conditions], showfliers=True)
            ax.set_xticks(range(1,len(conditions)+1), conditions)
            ax.set(xlabel='Condition',ylabel=label,title=label+' per independent frame')
        self.save(fig,'06-functional-distributions',dict(rows=rows),sources)
        # One deterministic retained frame for every condition, including every SNR.
        sampledir=self.out/'sample-reference'; sampledir.mkdir(exist_ok=True)
        for i in conditions:
            row=next(r for r in rows if int(r['condition'])==i); stem=f"{i:02d}-{int(row['frame']):04d}"
            qpath=folder/'inputs'/(stem+'.u16'); ppath=folder/'inputs'/(stem+'.f64')
            if sha(qpath)!=row['quantized_sha256'] or sha(ppath)!=row['continuous_sha256']:
                raise ValueError('Retained functional frame hash mismatch')
            result=sampledir/(stem+'.csv')
            subprocess.run(list(map(str,[binary,'reference',size,size,2,row['training'],row['coefficient'],qpath,result])),check=True)
            actual=self.read(result); power=np.fromfile(qpath,dtype='<u2').reshape(size,size)
            sums=np.array([int(r['training_sum']) for r in actual]).reshape(size,size)
            flags=np.array([int(r['flag']) for r in actual]).reshape(size,size)
            if int(flags.sum())!=int(row['quantized_count']): raise ValueError('Sample count differs from retained frame')
            self.maps(f'07-condition-{i:02d}',power,sums,flags,2,int(row['training']),int(row['coefficient']),
                      [qpath,ppath,result,folder/'frames.csv'],truth=(size//2,size//2) if row['suite']=='pd' else None,
                      recorded=row,continuous=np.fromfile(ppath,dtype='<f8').reshape(size,size))

    def cuda_validation(self, folder):
        folder=Path(folder); manifest=json.loads((folder/'manifest.json').read_text()); records=manifest['records']
        values=[]; labels=[]; sources=[folder/'manifest.json']
        for record in records:
            path=folder/record['file']
            if sha(path)!=record['sha256']: raise ValueError('CUDA validation hash mismatch')
            rows=self.read(path); sources.append(path)
            values.append(sum(int(r['mismatches']) for r in rows))
            labels.append(f"c{record['condition']} {record['algorithm']} {record['output']}")
        fig, ax=plt.subplots(figsize=(14, max(4,len(labels)*.18)))
        ax.barh(labels,values);ax.set(xlabel='CPU/GPU mismatches (zero is agreement)',title='All retained functional CUDA validation paths')
        self.save(fig,'08-cuda-agreement',dict(records=records,mismatches=values),sources,'CUDA correctness counts; the runner does not retain GPU per-cell maps')

    def session(self, folder):
        folder=Path(folder); manifest=json.loads((folder/'manifest.json').read_text()); records=json.loads((folder/'records.json').read_text())
        sources=[folder/'manifest.json',folder/'records.json']; micro={}; replay=[]; resources=[]
        scope=f"GPU session {manifest['session']}; {manifest['gpu']}; performance_valid={manifest['performance_valid']}"
        for record in records:
            path=folder/record['file']
            if sha(path)!=record['sha256']: raise ValueError('Session record hash mismatch')
            rows=self.read(path)
            if record.get('resources') and record['mode']=='micro':
                resource=folder/record['resources']['file']
                if sha(resource)!=record['resources']['sha256']: raise ValueError('Kernel resource hash mismatch')
                resources.append(dict(configuration=record['configuration'], values=json.loads(resource.read_text()), source=resource))
            if record['mode']=='micro':
                c=record['configuration']; key=json.dumps(c,sort_keys=True)
                entry=micro.setdefault(key,dict(configuration=c,rows=[],sources=[]));entry['rows'].extend(rows);entry['sources'].append(path)
            elif record['mode'] in ('replay','timeline','replay_host'):
                replay.append((record,path,rows))
        # Every suite, size, layout, block, padding and algorithm is retained as its own labelled configuration.
        suites=sorted({d['configuration']['suite'] for d in micro.values()})
        for suite in suites:
            groups=[d for d in micro.values() if d['configuration']['suite']==suite]
            for size in sorted({d['configuration']['size'] for d in groups}):
                chosen=[d for d in groups if d['configuration']['size']==size]
                labels=[', '.join(f'{k}={v}' for k,v in d['configuration'].items() if k not in ('suite','size')) for d in chosen]
                for metric in ('host_ms','h2d_ms','detection_ms','return_ms','bytes','requested_density','actual_density','saturated','candidates'):
                    available=[(label,d) for label,d in zip(labels,chosen) if all(metric in r for r in d['rows'])]
                    if not available: continue
                    fig,ax=plt.subplots(figsize=(14,max(4,len(available)*.33)))
                    orientation = dict(orientation='horizontal') if 'orientation' in inspect.signature(ax.boxplot).parameters else dict(vert=False)
                    ax.boxplot([[float(r[metric]) for r in d['rows']] for _,d in available],**orientation)
                    ax.set_yticks(range(1,len(available)+1),[l for l,_ in available],fontsize=8)
                    ax.set(xlabel=metric, title=f'{suite}, {size} x {size}: raw round distributions')
                    self.save(fig,f'09-{suite}-{size}-{metric}',dict(configurations=[dict(configuration=d['configuration'],rows=d['rows']) for _,d in available]),
                              sources+[p for _,d in available for p in d['sources']],scope)
        trial_data={}
        if resources:
            # Resources repeat across rounds; retain one row per configuration.
            unique={json.dumps(r['configuration'],sort_keys=True):r for r in resources}
            selected=list(unique.values())
            for metric in ('registers','static_shared_bytes','dynamic_shared_bytes','active_blocks_per_sm','device_bytes_per_slot','pinned_bytes_per_slot'):
                fig,ax=plt.subplots(figsize=(14,max(4,len(selected)*.25)))
                labels=[', '.join(f'{k}={v}' for k,v in r['configuration'].items()) for r in selected]
                ax.barh(labels,[r['values'][metric] for r in selected]);ax.set(xlabel=metric,title='Recorded kernel and allocation resources')
                self.save(fig,'09-resources-'+metric,dict(configurations=[dict(configuration=r['configuration'],values=r['values']) for r in selected]),
                          sources+[r['source'] for r in selected],scope+'; occupancy is a resource estimate, not measured utilization')
        for record,path,rows in replay:
            complete=[r for r in rows if r['status']=='completed']
            stage=path.stem.split('-')[0]
            if record['mode']=='replay':
                from summarize_trials import summarize
                trial_data.setdefault(stage,[]).append(dict(load=record['load'],**summarize(rows,sensors=record['load'],duration_s=record['extent'])))
            fig,axes=plt.subplots(2,2,figsize=(13,8)); origin=min(int(r['scheduled_ns']) for r in rows)
            lat=[(int(r['host_ready_ns'])-int(r['scheduled_ns']))/1e6 for r in complete]
            axes[0,0].hist(lat,bins=50);axes[0,0].axvline(10,color='red',linestyle='--');axes[0,0].set(xlabel='Completed latency (ms)',ylabel='Frames')
            if lat:
                axes[0,1].plot(np.sort(lat),np.arange(1,len(lat)+1)/len(lat));axes[0,1].axvline(10,color='red',linestyle='--')
            axes[0,1].set(xlabel='Completed latency (ms)',ylabel='Empirical CDF')
            axes[1,0].plot([(int(r['scheduled_ns'])-origin)/1e6 for r in rows],[int(r['queue_depth']) for r in rows],'.',ms=2)
            axes[1,0].set(xlabel='Host scheduled time (relative ms)',ylabel='Queue depth')
            statuses=['completed','dropped','failed'];axes[1,1].bar(statuses,[sum(r['status']==s for r in rows) for s in statuses]);axes[1,1].set(ylabel='Scheduled frames')
            self.save(fig,'10-'+path.stem+'-latency',dict(rows=rows),sources+[path],scope)
            sensors=sorted({int(r['sensor_id']) for r in rows})
            rates=[sum(r['status']!='completed' or (int(r['host_ready_ns'])-int(r['scheduled_ns']))/1e6>10 for r in rows if int(r['sensor_id'])==s)/sum(int(r['sensor_id'])==s for r in rows) for s in sensors]
            fig,axes=plt.subplots(1,3,figsize=(15,4))
            axes[0].bar(sensors,rates);axes[0].axhline(.01,color='red',linestyle='--');axes[0].set(xlabel='Sensor ID',ylabel='All-scheduled miss rate')
            issued=[(int(r['enqueued_ns'])-int(r['scheduled_ns']))/1e6 for r in rows]
            waiting=[(int(r['dequeued_ns'])-int(r['enqueued_ns']))/1e6 for r in complete]
            axes[1].hist(issued,bins=40);axes[1].set(xlabel='Host issuance delay (ms)',ylabel='Scheduled frames')
            axes[2].hist(waiting,bins=40);axes[2].set(xlabel='Queue residence before service (ms)',ylabel='Completed frames')
            self.save(fig,'10-'+path.stem+'-scheduling',dict(sensor_ids=sensors,miss_rates=rates,issuance_ms=issued,queue_residence_ms=waiting),sources+[path],scope)
            if record['mode'] != 'timeline':
                continue  # GPU event times are only recorded by diagnostic timeline runs.
            fig,axes=plt.subplots(2,1,figsize=(13,7))
            sample=complete[:80]
            if sample:
                go=min(float(r['gpu_start_ms']) for r in sample)
                for row in sample:
                    slot=int(row['slot']); times=[float(row[k])-go for k in ('gpu_start_ms','gpu_uploaded_ms','gpu_detected_ms','gpu_finished_ms')]
                    for start,end,color in zip(times,times[1:],['#64748b','#2563eb','#059669']):
                        axes[0].broken_barh([(start,max(0,end-start))],(slot-.3,.6),facecolors=color)
                    axes[1].plot([(int(row['scheduled_ns'])-origin)/1e6,(int(row['host_ready_ns'])-origin)/1e6],[slot,slot],color='#64748b')
            axes[0].set(xlabel='GPU event clock (relative ms); upload gray / detection blue / return green',ylabel='Slot')
            axes[1].set(xlabel='Host steady clock (relative ms); scheduled to ready',ylabel='Slot')
            self.save(fig,'11-'+path.stem+'-timeline',dict(selection='First 80 completed frames',rows=sample),sources+[path],scope+'; separate clock origins; illustrative subset')
        if trial_data:
            fig,axes=plt.subplots(2,3,figsize=(16,9))
            for stage,trials in sorted(trial_data.items()):
                for ax,key in zip(axes.flat,('p95_ms','miss_rate','throughput_completed_fps','dropped','max_queue_depth','issuance_p99_ms')):
                    points=[t for t in trials if t[key] is not None]
                    ax.scatter([t['load'] for t in points],[t[key] for t in points],label=stage)
                    ax.set(xlabel='Input streams',ylabel=key)
            axes[0,0].axhline(10,color='red',linestyle='--');axes[0,1].axhline(.01,color='red',linestyle='--');axes[0,0].legend()
            self.save(fig,'12-capacity-trials',trial_data,sources+[p for r,p,_ in replay if r['mode']=='replay'],scope+'; every repeat shown; no capacity interpolated')
        for size,bank in manifest.get('banks',{}).items():
            path=folder/f'bank-{size}.bin';size=int(size)
            if sha(path)!=bank['sha256']: raise ValueError('Session input bank hash mismatch')
            power=np.fromfile(path,dtype='<u2',count=size*size).reshape(size,size)
            fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(power,origin='lower');fig.colorbar(im,ax=ax,label='Power (uint16 units)')
            for target in bank['targets']: ax.scatter(target['x'],target['y'],marker='x',color='red');ax.annotate(f"{target['snr_db']} dB",(target['x'],target['y']),color='red')
            ax.set(xlabel='Column (bins)',ylabel='Row (bins)',title=f'Actual retained {size} x {size} bank: first frame and target truth')
            self.save(fig,f'13-bank-{size}',dict(power=power.tolist(),targets=bank['targets'],selection='First retained frame'),[path,folder/'manifest.json'],scope)
