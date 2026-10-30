"""Every figure comes from raw evidence and carries source hashes; no data, no panel."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from function_stats import detect_quantized
from plan import coefficient
from runner import read_csv, read_json, sha, write_json
from stats import all_jobs, capacities, find, overlap, series

INK,MUTED='#1F2937','#6B7280'
COLORS=dict(direct='#64748B',shared='#2563EB',sat64='#059669')
MARKS=dict(direct='o',shared='s',sat64='^')
STYLES=dict(direct='-',shared='--',sat64=':')
DEADLINE='#DC2626'
FIXED=dict(B0='#64748B',B4='#2563EB')
plt.rcParams.update({'font.size':13,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':MUTED,'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,
                     'axes.grid':True,'grid.color':'#E5E7EB','grid.linewidth':.8,'axes.axisbelow':True,'lines.linewidth':2,'lines.markersize':8,'legend.frameon':False,'figure.dpi':110})


class Figures:
    def __init__(self,sessions,out,identity,formats=('png','svg','pdf'),show=None,banks=None):
        self.sessions=[Path(s) for s in sessions];self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True);self.identity=identity
        self.formats=formats;self.show=show or (lambda fig:None);self.index=[];self.missing=[];self.banks=banks;self.run=self.sessions[-1]

    def save(self,fig,name,scope,sources,samples,caption):
        fig.text(.01,.005,f"{self.identity.get('run','')}  {self.identity.get('gpu','')}",color=MUTED,fontsize=8)
        fig.tight_layout(rect=(0,.02,1,1))
        for suffix in (self.formats if name.startswith('fig') else ('png','svg')): fig.savefig(self.out/f'{name}.{suffix}',dpi=200,bbox_inches='tight',facecolor='white')
        write_json(self.out/f'{name}.meta.json',dict(name=name,caption=caption,scope=scope,sample_count=samples,sources=[dict(path=str(Path(p).name),sha256=sha(p)) for p in sources],
                                                     plotting_source_sha256=sha(__file__),**self.identity))
        self.index.append(dict(name=name,caption=caption));self.show(fig);plt.close(fig)

    def skip(self,name,reason): self.missing.append(dict(name=name,reason=reason))

    def draw(self,name):
        """Runs outside every timed interval; a plotting error is reported, not fatal."""
        try: getattr(self,name)()
        except Exception as error:
            plt.close('all');self.skip(name,f'{type(error).__name__}: {error}')

    def fig01_scene(self):
        run=self.function_run()
        if not run: return self.skip('fig01_scene','functional evidence missing')
        raw=run/'function'/'inputs'/'multi-isolated-0.u16'
        q=np.fromfile(raw,dtype='<u2').reshape(256,256);flags=detect_quantized(q,4,coefficient(1e-4,4))
        fig,ax=plt.subplots(figsize=(7,6))
        image=ax.imshow(10*np.log10(q.astype(float)/128+1e-3),cmap='Greys_r',vmin=-20,vmax=30,origin='upper');fig.colorbar(image,label='10·log10(P + 1e-3) [dB]',fraction=.046)
        ys,xs=np.nonzero(flags);ax.scatter(xs,ys,s=120,facecolors='none',edgecolors='#2563EB',linewidths=2,label=f'Detected candidates ({len(xs)})')
        truth=[(64,64),(64,192),(192,64),(192,192)];ax.scatter([t[1] for t in truth],[t[0] for t in truth],marker='+',s=160,c='#059669',label='Injected targets')
        ax.add_patch(plt.Rectangle((6,6),243,243,fill=False,ec=DEADLINE,ls='--',lw=1.5));ax.set_xlabel('Doppler bin');ax.set_ylabel('Range bin');ax.grid(False)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.1),ncol=2)
        self.save(fig,'fig01_scene','synthetic scene, integer contract',[raw],1,'One retained scene; dashed box is the valid CUT region.')

    def function_run(self): return next((s for s in reversed(self.sessions) if (s/'function'/'pfa.csv').exists()),None)

    def fig02_pfa(self):
        run=self.function_run()
        if not run: return self.skip('fig02_pfa','functional evidence missing')
        path=run/'function'/'pfa.csv';rows=read_csv(path);fig,ax=plt.subplots(figsize=(8,6))
        for kind,marker,color,shift in (('continuous','o','#2563EB',.94),('quantized','s','#059669',1.06)):
            g=[r for r in rows if r['kind']==kind];x=[float(r['design_pfa'])*shift*(1+.03*(int(r['training'])-8)/8) for r in g];y=[float(r['pfa']) for r in g]
            ax.errorbar(x,y,yerr=[[v-float(r['ci_low']) for v,r in zip(y,g)],[float(r['ci_high'])-v for v,r in zip(y,g)]],fmt=marker,color=color,label=kind.capitalize(),capsize=3)
        line=[6e-5,2e-3];ax.plot(line,line,'k--',lw=1.5,label='Design value (y = x)');ax.set_xscale('log');ax.set_yscale('log')
        ax.set_xlabel('Design Pfa (points offset for legibility)');ax.set_ylabel('Measured Pfa, frame bootstrap 95% CI');ax.legend()
        self.save(fig,'fig02_pfa','independent frames',[path],int(rows[0]['frames']),'Measured against design Pfa for each radius.')

    def fig03_pd(self):
        run=self.function_run()
        if not run: return self.skip('fig03_pd','functional evidence missing')
        path=run/'function'/'pd.csv';rows=read_csv(path);fig,ax=plt.subplots(figsize=(8,5.4))
        single=[r for r in rows if r['condition'].startswith('pd-')]
        for kind,marker,color,style in (('continuous','o','#2563EB','-'),('quantized','s','#059669','--')):
            g=sorted((r for r in single if r['kind']==kind),key=lambda r:int(r['snr_db']));x=[int(r['snr_db']) for r in g];y=[float(r['pd']) for r in g]
            ax.errorbar(x,y,yerr=[[max(0,v-float(r['wilson_low'])) for v,r in zip(y,g)],[max(0,float(r['wilson_high'])-v) for v,r in zip(y,g)]],fmt=marker+style,color=color,capsize=3,label=f'Single target, {kind}')
        near=[r for r in rows if r['condition'] in ('near-training','near-guard','hetero-target') and r['kind']=='quantized' and r['target']=='0']
        for r,marker in zip(near,('D','v','X')): ax.scatter([float(r['snr_db'])],[float(r['pd'])],marker=marker,s=90,color='#64748B',zorder=3,label=r['condition'])
        ax.set_xlabel('Injected SNR (dB)');ax.set_ylabel('Exact-bin detection probability (Wilson 95% CI)');ax.set_ylim(-.03,1.03);ax.legend(fontsize=10,loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2)
        self.save(fig,'fig03_pd','independent frames',[path],int(rows[0]['frames']),'Pd by SNR with near-target and step-background cases.')

    def fig04_baseline_stages(self):
        run=self.sessions[0];jobs,rows=all_jobs(run);j=find(jobs,suite='integration',algorithm='direct',bx=16,by=16,output='flags_cpu')
        if not j: return self.skip('fig04_baseline_stages','integration rounds missing')
        parts=[('H2D','h2d_ms','#64748B'),('Detection','detection_ms','#2563EB'),('Return','return_ms','#059669')];fig,ax=plt.subplots(figsize=(9,2.8));left=0
        for name,key,color in parts:
            value=float(np.median([float(r[key]) for r in rows[j['id']]]));ax.barh([0],[value],left=left,color=color,edgecolor='white',linewidth=2,label=f'{name} {value:.3f} ms');left+=value
        ax.set_yticks([]);ax.set_xlabel('B0 single-stream GPU Event interval, median (ms)');ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.35));ax.grid(False,axis='y')
        self.save(fig,'fig04_baseline_stages','paired microbenchmark, one stream',[run/'integration'/'rounds.csv'],len(rows[j['id']]),'Event-clock stages of B0; Host wait is not included.')

    def fig05_blocks(self):
        shapes=((8,32),(16,16),(32,8));sources=[];fig,ax=plt.subplots(figsize=(8,5));any_data=False
        for i,run in enumerate(self.sessions):
            if not (run/'h1'/'rounds.csv').exists(): continue
            jobs,rows=all_jobs(run);sources.append(run/'h1'/'rounds.csv')
            for k,(bx,by) in enumerate(shapes):
                j=find(jobs,suite='E3',size=256,bx=bx,by=by)
                if not j: continue
                v=np.array(list(series(rows,j,'detection_ms').values()));med=np.median(v);lo,hi=np.quantile(v,[.025,.975]);any_data=True
                ax.errorbar([k+(i-(len(self.sessions)-1)/2)*.12],[med],yerr=[[med-lo],[hi-med]],fmt='o^s'[i%3],color='#2563EB',capsize=3,label=f'Session {i+1}' if k==0 else None)
        if not any_data: plt.close(fig);return self.skip('fig05_blocks','h1 rounds missing')
        ax.set_xticks(range(3));ax.set_xticklabels([f'({a},{b})' for a,b in shapes]);ax.set_xlabel('Block shape, 256 threads, 256², r = 6');ax.set_ylabel('Direct detection time (ms), median, 2.5–97.5%');ax.legend()
        self.save(fig,'fig05_blocks','paired microbenchmark',sources,len(self.sessions),'Direct detection time by equal-thread block shape.')

    def fig06_local_sum(self):
        run=self.sessions[-1]
        if not (run/'h2'/'rounds.csv').exists(): return self.skip('fig06_local_sum','h2 rounds missing')
        jobs,rows=all_jobs(run);fig,axes=plt.subplots(1,2,figsize=(12,5))
        for ax,size in zip(axes,(256,512)):
            for p in ('direct','shared','sat64'):
                xs,ys,lo,hi=[],[],[],[]
                for t in (1,4,8,16):
                    v=np.array(list(series(rows,find(jobs,suite='E4',size=size,training=t,algorithm=p),'detection_ms').values()));xs.append(t+2);ys.append(np.median(v));a,b=np.quantile(v,[.025,.975]);lo.append(ys[-1]-a);hi.append(b-ys[-1])
                ax.errorbar(xs,ys,yerr=[lo,hi],color=COLORS[p],marker=MARKS[p],ls=STYLES[p],capsize=3,label={'sat64':'SAT64 (full preparation)'}.get(p,p.capitalize()))
            ax.set_xlabel(f'Outer radius r, {size}²');ax.set_ylabel('Total detection GPU time (ms)');ax.set_yscale('log');ax.set_xticks([3,6,10,18]);ax.legend()
        self.save(fig,'fig06_local_sum','paired microbenchmark; SAT includes scans and transpose',[run/'h2'/'rounds.csv'],len(next(iter(rows.values()))),'Observed points only; crossing intervals are read between tested radii.')

    def fig07_compaction(self):
        run=self.sessions[-1]
        if not (run/'h3'/'rounds.csv').exists(): return self.skip('fig07_compaction','h3 rounds missing')
        jobs,rows=all_jobs(run);fig,axes=plt.subplots(1,2,figsize=(12,5));resources={r['job']:r for r in read_csv(run/'h3'/'rounds.csv.resources.csv')}
        for output,color,marker,style in (('flags_cpu','#64748B','o','-'),('compact','#2563EB','s','--')):
            xs,ys,bs=[],[],[]
            for d in (.0001,.001,.01,.05,.25,1):
                j=find(jobs,suite='E5_density',size=256,density=d,layout='random',output=output);xs.append(max(float(resources[j['id']]['actual_density']),1e-6))
                ys.append(float(np.median(list(series(rows,j,'host_ms').values()))));bs.append(float(np.median([float(r['d2h_bytes']) for r in rows[j['id']]])))
            axes[0].plot(xs,ys,color=color,marker=marker,ls=style,label=output);axes[1].plot(xs,bs,color=color,marker=marker,ls=style,label=output)
        real=find(jobs,suite='E5_actual_scene',size=256,output='compact')
        if real:
            density=float(np.median([int(r['candidates'])/int(r['calls']) for r in rows[real['id']]]))/65536
            for ax in axes: ax.axvline(max(density,1e-6),color=MUTED,ls=':',label='Synthetic scene density')
        for ax,label in zip(axes,('Host list ready (ms)','D2H bytes')): ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Actual flag density (artificial flags)');ax.set_ylabel(label);ax.legend()
        self.save(fig,'fig07_compaction','output-stage microbenchmark',[run/'h3'/'rounds.csv'],len(next(iter(rows.values()))),'Includes count round trip and CPU list construction.')

    def fig08_overlap(self):
        run=self.sessions[-1];paths=[run/'timeline'/f'staggered-s{s}.csv.gz' for s in (1,2)]
        if not all(p.exists() for p in paths): return self.skip('fig08_overlap','timeline runs missing')
        fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=False)
        for ax,path,s in zip(axes,paths,(1,2)):
            rows=[r for r in read_csv(path) if r['status']=='completed'][:60]
            if not rows: continue
            origin=min(float(r['gpu_start_ms']) for r in rows)
            for r in rows:
                a,b,c,d=[float(r[k])-origin for k in ('gpu_start_ms','gpu_uploaded_ms','gpu_detected_ms','gpu_finished_ms')];slot=int(r['slot'])
                for x0,x1,color in ((a,b,'#64748B'),(b,c,'#2563EB'),(c,d,'#059669')): ax.broken_barh([(x0,max(0,x1-x0))],(slot-.35,.7),facecolors=color)
            ax.set_ylabel(f'{s} stream slot');ax.set_yticks(range(s));ax.grid(False,axis='y')
        axes[1].set_xlabel('GPU Event clock, ms from first frame (H2D gray, detection blue, return green)')
        self.save(fig,'fig08_overlap','diagnostic run on a GPU Event clock, not the capacity result',paths,60,'Measured intervals; Host waits are not on this clock.')

    def fig09_capacity(self):
        run=self.sessions[-1];stages=capacities(run)
        if 'B0' not in stages or 'B4' not in stages: return self.skip('fig09_capacity','capacity stages missing')
        fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True);sources=[]
        for stage,marker,style in (('B0','o','-'),('B4','s','--')):
            folder=run/'capacity'/(stages[stage].get('alias_of') or stage);sources.append(folder/'trials.json');trials=read_json(folder/'trials.json');loads=sorted({t['load'] for t in trials})
            for ax,key,limit in zip(axes,('p95_ms','miss_rate'),(None,None)):
                ys=[max((t[key] for t in trials if t['load']==m and t[key] is not None),default=np.nan) for m in loads]
                ax.plot(loads,ys,color=FIXED[stage],marker=marker,ls=style,label=f'{stage} (worst repeat)')
        axes[0].axhline(10,color=DEADLINE,ls='--',label='10 ms deadline');axes[1].axhline(.01,color=DEADLINE,ls='--',label='1% limit')
        axes[0].set_ylabel('Completed-frame p95 (ms)');axes[1].set_ylabel('Miss rate, all scheduled');axes[1].set_xlabel('Input streams M');axes[0].set_xscale('log',base=2);axes[0].set_yscale('log');axes[1].set_yscale('symlog',linthresh=.001);axes[1].set_ylim(bottom=0)
        for ax in axes: ax.legend()
        self.save(fig,'fig09_capacity','scheduled cohorts; drops count as misses',sources,len(sources),'Latency and miss rate for each tested load.')

    def fig10_ablation(self):
        usable=[(i,capacities(r)) for i,r in enumerate(self.sessions)];usable=[u for u in usable if 'B0' in u[1]]
        if not usable: return self.skip('fig10_ablation','capacity stages missing')
        fig,ax=plt.subplots(figsize=(9,5));width=.8/len(usable);names=('B0','B1','B2','B3','B4')
        for n,(i,stages) in enumerate(usable):
            for k,stage in enumerate(names):
                c=stages.get(stage,{}).get('capacity',{});x=k+(n-(len(usable)-1)/2)*width
                if c.get('value') is None: ax.text(x,0,'n/a',ha='center',va='bottom',color=MUTED,fontsize=9);continue
                open_bar=c['status']!='maximum_tested_pass'
                ax.bar([x],[c['value']],width*.9,color='white' if open_bar else '#2563EB',edgecolor='#2563EB',linewidth=2,hatch='//' if open_bar else None,label=f'Session {i+1}' if False else None)
                ax.text(x,c['value'],('≥' if c['status']=='lower_bound' else '')+str(c['value']),ha='center',va='bottom',color=INK,fontsize=10)
        ax.set_xticks(range(5));ax.set_xticklabels(names);ax.set_ylabel('M* (streams), bars per session');ax.grid(False,axis='x')
        ax.margins(y=.14);ax.set_ylim(bottom=0);ax.text(0,1.02,'Hatched bars: boundary not closed; the value is a bound',transform=ax.transAxes,color=MUTED,fontsize=10)
        self.save(fig,'fig10_ablation','confirmed capacity; hatched values are bounds',[r/'capacity'/'stages.json' for i,r in enumerate(self.sessions) if (r/'capacity'/'stages.json').exists()],len(usable),'B0–B4 capacity per session.')

    # Per-suite figures, shown beside the suite that produced them.
    def evidence(self,*parts):
        path=self.run.joinpath(*parts)
        if not path.exists(): raise FileNotFoundError('/'.join(parts))
        return path

    def medians(self,job,rows,metric): return float(np.median([float(r[metric]) for r in rows[job['id']]]))

    def inputs(self):
        paths=sorted(Path(self.banks).glob('bank-*.bin'),key=lambda p:int(p.stem.split('-')[1]));fig,axes=plt.subplots(1,len(paths),figsize=(4*len(paths),4.3))
        for ax,path in zip(np.atleast_1d(axes),paths):
            meta=read_json(path.with_suffix('.json'));n=meta['height'];frame=np.fromfile(path,dtype='<u2',count=n*n).reshape(n,n)
            ax.imshow(10*np.log10(frame/128+1e-3),cmap='Greys_r',vmin=-20,vmax=30);ax.grid(False)
            for t in meta['targets']: ax.scatter([t['x']],[t['y']],s=110,facecolors='none',edgecolors='#2563EB',linewidths=1.6)
            ax.set_title(f"{n}², {meta['frames']} frames, clipped {meta['clipping_count']}",fontsize=11);ax.set_xlabel('Doppler bin');ax.set_ylabel('Range bin')
        self.save(fig,'s01-input-banks','first frame of each immutable bank, circles mark injected targets',paths,len(paths),'Input banks in dB with target truth.')

    def correctness(self):
        paths=sorted((self.run/'validation').glob('*/correctness.csv'));rows=read_csv(paths[-1]);names=sorted({r['case'] for r in rows})
        columns=sorted({(r['algorithm'],r['output']) for r in rows});wrong=np.zeros((len(names),len(columns)));count=np.zeros((len(names),len(columns)))
        for r in rows:
            i,j=names.index(r['case']),columns.index((r['algorithm'],r['output']));wrong[i,j]+=int(r['sum_mismatches'])+int(r['flag_mismatches'])+int(r['list_mismatches']);count[i,j]+=1
        fig,axes=plt.subplots(1,2,figsize=(14,max(5,.3*len(names))),gridspec_kw=dict(width_ratios=[3,2]))
        axes[0].imshow(wrong,cmap='Reds',vmin=0,vmax=max(1,wrong.max()),aspect='auto');axes[0].grid(False)
        for i in range(len(names)):
            for j in range(len(columns)): axes[0].text(j,i,f'{wrong[i,j]:.0f}',ha='center',va='center',fontsize=8,color=INK)
        axes[0].set_xticks(range(len(columns)));axes[0].set_xticklabels([f'{a}\n{b}' for a,b in columns],fontsize=8);axes[0].set_yticks(range(len(names)));axes[0].set_yticklabels(names,fontsize=8);axes[0].set_title('Mismatched cells per case and path',fontsize=12)
        candidates=[np.median([int(r['expected_candidates']) for r in rows if r['case']==n]) for n in names]
        axes[1].barh(range(len(names)),[c+.5 for c in candidates],color='#2563EB');axes[1].set_xscale('log');axes[1].set_yticks([]);axes[1].invert_yaxis();axes[1].set_xlabel('Expected candidates + 0.5');axes[1].set_title('Positive coverage',fontsize=12);axes[1].grid(False,axis='y')
        self.save(fig,'s02-correctness','every case, path, shape, padding and batch',paths,len(rows),'E0 mismatches and positive coverage.')

    def supply(self):
        path=self.evidence('replay','replay_check.json');rows=read_json(path);x=[r['load'] for r in rows];fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        for key,color,marker,style in (('issuance_p50_ms','#64748B','o','-'),('issuance_p95_ms','#2563EB','s','--'),('issuance_p99_ms','#059669','^',':')):
            axes[0].plot(x,[max(r[key],1e-4) for r in rows],color=color,marker=marker,ls=style,label=key.split('_')[1])
        axes[0].axhline(1,color=DEADLINE,ls='--',label='1 ms target');axes[0].set_xscale('log',base=2);axes[0].set_yscale('log');axes[0].set_xlabel('Input streams M');axes[0].set_ylabel('Issue delay (ms)');axes[0].legend()
        axes[1].plot(x,[r['throughput_completed_fps'] for r in rows],color='#2563EB',marker='o',label='Issued and consumed');axes[1].plot(x,[20*m for m in x],color=MUTED,ls=':',label='Scheduled 20·M');axes[1].set_xscale('log',base=2);axes[1].set_yscale('log');axes[1].set_xlabel('Input streams M');axes[1].set_ylabel('Frames per second');axes[1].legend()
        self.save(fig,'s03-host-supply','dummy consumer; no device work',[path],len(rows),'Host replay capability apart from the GPU.')

    def function_pfa(self):
        path=self.evidence('function','pfa.csv');rows=read_csv(path);fig,axes=plt.subplots(1,2,figsize=(12,4.6),sharey=True)
        for ax,design in zip(axes,(1e-3,1e-4)):
            for kind,marker,color,shift in (('continuous','o','#2563EB',-.08),('quantized','s','#059669',.08)):
                g=[r for r in rows if float(r['design_pfa'])==design and r['kind']==kind];x=[i+shift for i in range(len(g))];y=[float(r['design_ratio']) for r in g]
                ax.errorbar(x,y,yerr=[[v-float(r['ci_low'])/design for v,r in zip(y,g)],[float(r['ci_high'])/design-v for v,r in zip(y,g)]],fmt=marker,color=color,capsize=3,label=kind.capitalize())
            ax.axhspan(.85,1.15,color='#E5E7EB',zorder=0,label='±15% tolerance');ax.axhline(1,color=INK,ls='--',lw=1.2);ax.set_xticks(range(4));ax.set_xticklabels(['r=3','r=6','r=10','r=18']);ax.set_title(f'Design Pfa {design:g}',fontsize=12);ax.set_xlabel('Outer radius')
        axes[0].set_ylabel('Measured / design Pfa');axes[0].legend()
        self.save(fig,'s04-pfa-by-radius','frame bootstrap 95% intervals',[path],int(rows[0]['frames']),'Pfa ratio by radius, continuous and quantized.')

    def function_counts(self):
        path=self.evidence('function','frames.csv');rows=read_csv(path);pfa=[r for r in rows if r['suite']=='pfa'];fig,axes=plt.subplots(1,3,figsize=(15,4.5))
        c,q=[np.array([int(r[k]) for r in pfa]) for k in ('continuous_count','quantized_count')];axes[0].scatter(c,q,s=14,color='#2563EB',alpha=.5);top=max(c.max(),q.max())+1;axes[0].plot([0,top],[0,top],color=INK,ls='--',lw=1.2);axes[0].set_xlabel('Continuous candidates per frame');axes[0].set_ylabel('Quantized candidates per frame')
        axes[1].hist([int(r['candidate_disagreement']) for r in rows],bins=20,color='#2563EB',edgecolor='white');axes[1].set_xlabel('Cells differing per frame, continuous vs integer');axes[1].set_ylabel('Frames')
        names=list(dict.fromkeys(r['condition'] for r in rows));clip=[sum(int(r['clipping_count']) for r in rows if r['condition']==n) for n in names];axes[2].barh(range(len(names)),clip,color='#2563EB');axes[2].set_yticks(range(len(names)));axes[2].set_yticklabels(names,fontsize=8);axes[2].invert_yaxis();axes[2].set_xlim(left=0,right=max(1,max(clip)*1.05));axes[2].set_xlabel('Clipped cells, all frames');axes[2].grid(False,axis='y')
        self.save(fig,'s05-quantization','all independent frames',[path],len(rows),'Quantization effect and clipping.')

    def function_targets(self):
        path=self.evidence('function','pd.csv');rows=[r for r in read_csv(path) if r['kind']=='quantized' and not r['condition'].startswith('pd-')];labels=[f"{r['condition']} #{r['target']} ({float(r['snr_db']):.0f} dB)" for r in rows]
        fig,ax=plt.subplots(figsize=(10,.42*len(rows)+1.6));values=[float(r['pd'] or r['flag_rate']) for r in rows]
        for i,(r,v) in enumerate(zip(rows,values)):
            inside=r['in_valid_region']=='1';ax.plot([v],[i],'o' if inside else 'x',color='#2563EB' if inside else MUTED,ms=10)
            if inside: ax.plot([float(r['wilson_low']),float(r['wilson_high'])],[i,i],color='#2563EB')
        ax.set_yticks(range(len(rows)));ax.set_yticklabels(labels,fontsize=10);ax.invert_yaxis();ax.set_xlim(-.03,1.03);ax.set_xlabel('Exact-bin detection probability, Wilson 95% CI (× = outside the valid region, flag rate)')
        self.save(fig,'s06-target-scenes','multiple, near, border and step-background scenes',[path],int(rows[0]['frames']),'Detection by target in composite scenes.')

    def function_hetero(self):
        path=self.evidence('function','hetero.csv');rows=[r for r in read_csv(path) if r['kind']=='quantized'];regions=('low_interior','edge_low','edge_high','high_interior');fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
        for ax,name in zip(axes,('hetero-step','hetero-target')):
            g=[next(r for r in rows if r['condition']==name and r['region']==k) for k in regions];y=[float(r['false_alarm_rate']) for r in g]
            ax.errorbar(range(4),[max(v,1e-7) for v in y],yerr=[[v-float(r['ci_low']) for v,r in zip(y,g)],[float(r['ci_high'])-v for v,r in zip(y,g)]],fmt='o',color='#2563EB',capsize=3);ax.axhline(1e-4,color=INK,ls='--',lw=1.2,label='Design 1e-4');ax.set_yscale('log');ax.set_xticks(range(4));ax.set_xticklabels([k.replace('_','\n') for k in regions]);ax.set_title(name,fontsize=12);ax.legend()
        axes[0].set_ylabel('False alarm rate by region')
        self.save(fig,'s07-background-step','tenfold mean step at column 128',[path],len(rows),'CA-CFAR assumption violation near a background edge.')

    def function_maps(self):
        folder=self.evidence('function','inputs');frames=read_csv(self.run/'function'/'frames.csv');names=list(dict.fromkeys(r['condition'] for r in frames));cols=5;rows=int(np.ceil(len(names)/cols));fig,axes=plt.subplots(rows,cols,figsize=(3.2*cols,3.3*rows));sources=[]
        for ax,name in zip(axes.ravel(),names):
            first=next(r for r in frames if r['condition']==name);path=folder/f'{name}-0.u16';q=np.fromfile(path,dtype='<u2').reshape(256,256);sources.append(path)
            flags=detect_quantized(q,int(first['training']),int(first['coefficient']));ax.imshow(10*np.log10(q/128+1e-3),cmap='Greys_r',vmin=-20,vmax=30);ys,xs=np.nonzero(flags);ax.scatter(xs,ys,s=26,facecolors='none',edgecolors='#2563EB',linewidths=1);ax.set_title(f'{name} ({len(xs)})',fontsize=9);ax.set_xticks([]);ax.set_yticks([]);ax.grid(False)
        for ax in axes.ravel()[len(names):]: ax.axis('off')
        self.save(fig,'s08-condition-maps','first retained frame of each condition; circles are integer detections',sources[:4],len(names),'Every functional condition.')

    def function_paths(self):
        path=self.evidence('function','cuda-paths.csv');rows=read_csv(path);names=list(dict.fromkeys(r['condition'] for r in rows));columns=list(dict.fromkeys((r['algorithm'],r['output']) for r in rows));m=np.zeros((len(names),len(columns)))
        for r in rows: m[names.index(r['condition']),columns.index((r['algorithm'],r['output']))]=int(r['sum_mismatches'])+int(r['flag_mismatches'])+int(r['list_mismatches'])
        fig,ax=plt.subplots(figsize=(10,.34*len(names)+2));ax.imshow(m,cmap='Reds',vmin=0,vmax=max(1,m.max()),aspect='auto');ax.grid(False)
        for i in range(len(names)):
            for j in range(len(columns)): ax.text(j,i,f'{m[i,j]:.0f}',ha='center',va='center',fontsize=8,color=INK)
        ax.set_xticks(range(len(columns)));ax.set_xticklabels([f'{a}\n{b}' for a,b in columns],fontsize=8);ax.set_yticks(range(len(names)));ax.set_yticklabels(names,fontsize=8)
        self.save(fig,'s09-device-agreement','frames where any device path disagreed with the reference',[path],int(rows[0]['frames']),'All device paths on all functional frames.')

    def h1_detail(self):
        path=self.evidence('h1','rounds.csv');jobs,rows=all_jobs(self.run);res={r['job']:r for r in read_csv(self.run/'h1'/'rounds.csv.resources.csv')};fig,axes=plt.subplots(1,4,figsize=(17,4.6),gridspec_kw=dict(width_ratios=[2,2,1.2,1.2]))
        for ax,size in zip(axes[:2],(256,512)):
            group=[j for j in jobs.values() if j['size']==size and j['suite'] in ('E3','E3_aux')];group.sort(key=lambda j:j['bx'])
            for k,j in enumerate(group):
                v=list(series(rows,j,'detection_ms').values());ax.scatter([k]*len(v),v,s=16,color='#2563EB',alpha=.45);ax.scatter([k],[np.median(v)],s=110,marker='_',color=INK)
            ax.set_xticks(range(len(group)));ax.set_xticklabels([f"({j['bx']},{j['by']})\n{j['bx']*j['by']} threads" for j in group],fontsize=9);ax.set_ylabel('Direct detection (ms)');ax.set_title(f'{size}², r=6, every round',fontsize=12)
        group=sorted((j for j in jobs.values() if j['size']==256 and j['suite'] in ('E3','E3_aux')),key=lambda j:j['bx']);labels=[f"({j['bx']},{j['by']})" for j in group]
        for ax,key,title in zip(axes[2:],('registers','active_blocks_per_sm'),('Registers per thread','Active blocks per SM')):
            ax.barh(labels,[float(res[j['id']][key]) for j in group],color='#2563EB');ax.set_title(title,fontsize=12);ax.grid(False,axis='y')
        self.save(fig,'s10-block-detail','equal-thread shapes plus the 128-thread auxiliary; occupancy is calculated',[path],len(next(iter(rows.values()))),'Round distributions and kernel resources.')

    def h2_grid(self):
        path=self.evidence('h2','rounds.csv');jobs,rows=all_jobs(self.run);fig,axes=plt.subplots(2,4,figsize=(17,8),sharex=True)
        for col,size in enumerate((128,256,512,1024)):
            for p in ('direct','shared','sat64'):
                j=[find(jobs,suite='E4',size=size,training=t,algorithm=p) for t in (1,4,8,16)];r=[t+2 for t in (1,4,8,16)]
                axes[0,col].plot(r,[self.medians(i,rows,'detection_ms') for i in j],color=COLORS[p],marker=MARKS[p],ls=STYLES[p],label=p)
                axes[1,col].plot(r,[self.medians(i,rows,'detection_ms')*1e6/(size-2*(i['training']+2))**2 for i in j],color=COLORS[p],marker=MARKS[p],ls=STYLES[p])
            axes[0,col].set_title(f'{size}²',fontsize=12);axes[0,col].set_yscale('log');axes[1,col].set_yscale('log');axes[1,col].set_xlabel('Outer radius r');axes[1,col].set_xticks([3,6,10,18])
        axes[0,0].set_ylabel('Detection GPU time (ms)');axes[1,0].set_ylabel('ns per valid CUT');axes[0,0].legend()
        self.save(fig,'s11-local-sum-grid','every size and radius; SAT includes preparation',[path],len(next(iter(rows.values()))),'Frame time and time per valid CUT.')

    def h2_ratio(self):
        path=self.evidence('h2','rounds.csv');jobs,rows=all_jobs(self.run);sizes,ts=(128,256,512,1024),(1,4,8,16);fig,axes=plt.subplots(1,3,figsize=(16,4.8))
        for ax,p,title in zip(axes[:2],('sat64','shared'),('SAT64 / Direct','Shared / Direct')):
            m=np.array([[self.medians(find(jobs,suite='E4',size=s,training=t,algorithm=p),rows,'detection_ms')/self.medians(find(jobs,suite='E4',size=s,training=t,algorithm='direct'),rows,'detection_ms') for t in ts] for s in sizes])
            ax.imshow(np.log2(m),cmap='RdBu_r',norm=TwoSlopeNorm(0,-4,4),aspect='auto');ax.grid(False)
            for i in range(4):
                for j in range(4): ax.text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',fontsize=10,color=INK)
            ax.set_xticks(range(4));ax.set_xticklabels([f'r={t+2}' for t in ts]);ax.set_yticks(range(4));ax.set_yticklabels([f'{s}²' for s in sizes]);ax.set_title(title+' time (below 1 is faster)',fontsize=12)
        paths=('direct','shared','sat64');m=np.array([[int(np.argmin([self.medians(find(jobs,suite='E4',size=s,training=t,algorithm=p),rows,'detection_ms') for p in paths])) for t in ts] for s in sizes])
        for i in range(4):
            for j in range(4): axes[2].text(j,i,paths[m[i,j]],ha='center',va='center',fontsize=10,color='white',bbox=dict(fc=COLORS[paths[m[i,j]]],ec='none',pad=4))
        axes[2].set_xlim(-.5,3.5);axes[2].set_ylim(3.5,-.5);axes[2].set_xticks(range(4));axes[2].set_xticklabels([f'r={t+2}' for t in ts]);axes[2].set_yticks(range(4));axes[2].set_yticklabels([f'{s}²' for s in sizes]);axes[2].set_title('Fastest measured path',fontsize=12);axes[2].grid(False)
        self.save(fig,'s12-path-ratios','medians of paired rounds',[path],len(next(iter(rows.values()))),'Relative path cost across the design space.')

    def h2_stages(self):
        path=self.evidence('h2','rounds.csv');jobs,rows=all_jobs(self.run);fig,axes=plt.subplots(1,3,figsize=(16,4.8));parts=(('Row scan','sat_rows_ms','#2563EB'),('Transpose','sat_transpose_ms','#059669'),('Second scan','sat_scan_ms','#D97706'),('Query','sat_query_ms','#64748B'))
        items=[j for j in jobs.values() if j['suite']=='E4_stages'];items.sort(key=lambda j:(j['size'],j['training']));left=np.zeros(len(items));y=range(len(items))
        for name,key,color in parts:
            v=np.array([self.medians(j,rows,key) for j in items]);axes[0].barh(y,v,left=left,color=color,edgecolor='white',label=name);left+=v
        axes[0].set_yticks(y);axes[0].set_yticklabels([f"{j['size']}² r={j['training']+2}" for j in items],fontsize=8);axes[0].invert_yaxis();axes[0].set_xscale('log');axes[0].set_xlabel('SAT64 stage (ms, cumulative)');axes[0].legend(fontsize=9);axes[0].grid(False,axis='y')
        for size,marker in ((256,'o'),(512,'s'),(1024,'^')):
            r,v=[],[]
            for t in (1,4,8,16):
                a,b=find(jobs,suite='E8_sat32',size=size,training=t),find(jobs,suite='E4',size=size,training=t,algorithm='sat64');r.append(t+2);v.append(self.medians(a,rows,'detection_ms')/self.medians(b,rows,'detection_ms'))
            axes[1].plot(r,v,marker=marker,color='#2563EB',label=f'{size}²')
        axes[1].axhline(1,color=INK,ls='--',lw=1.2);axes[1].set_xlabel('Outer radius r');axes[1].set_ylabel('SAT32-mod / SAT64 time');axes[1].legend()
        pads=[j for j in jobs.values() if j['suite']=='padding'];pads.sort(key=lambda j:(j['algorithm'],j['padding']));axes[2].bar(range(len(pads)),[self.medians(j,rows,'detection_ms') for j in pads],color=[COLORS[j['algorithm']] for j in pads]);axes[2].set_xticks(range(len(pads)));axes[2].set_xticklabels([f"{j['algorithm']}\npad {j['padding']}" for j in pads]);axes[2].set_ylabel('Detection time (ms)');axes[2].grid(False,axis='x')
        self.save(fig,'s13-sat-and-padding','stage events run in separate jobs; padding is r=6',[path],len(next(iter(rows.values()))),'SAT stages, SAT32-mod and padding.')

    def h3_grid(self):
        path=self.evidence('h3','rounds.csv');jobs,rows=all_jobs(self.run);res={r['job']:r for r in read_csv(self.run/'h3'/'rounds.csv.resources.csv')};fig,axes=plt.subplots(2,3,figsize=(16,8.5),sharex=True)
        for col,size in enumerate((256,512,1024)):
            for layout,row in (('random',0),('clustered',1)):
                for output,color,marker,style in (('flags_cpu','#64748B','o','-'),('compact','#2563EB','s','--')):
                    x,y=[],[]
                    for d in (.0001,.001,.01,.05,.25,1):
                        j=find(jobs,suite='E5_density',size=size,density=d,layout=layout,output=output);x.append(max(float(res[j['id']]['actual_density']),1e-6));y.append(self.medians(j,rows,'host_ms'))
                    axes[row,col].plot(x,y,color=color,marker=marker,ls=style,label=output)
                axes[row,col].set_xscale('log');axes[row,col].set_yscale('log');axes[row,col].set_title(f'{size}², {layout}',fontsize=12)
            axes[1,col].set_xlabel('Actual flag density')
        axes[0,0].set_ylabel('Host list ready (ms)');axes[1,0].set_ylabel('Host list ready (ms)');axes[0,0].legend()
        self.save(fig,'s14-return-grid','artificial flags on every size and layout',[path],len(next(iter(rows.values()))),'Return time by density, size and layout.')

    def h3_stages(self):
        path=self.evidence('h3','rounds.csv');jobs,rows=all_jobs(self.run);fig,axes=plt.subplots(1,2,figsize=(14,4.8));densities=(.0001,.001,.01,.05,.25,1);left=np.zeros(6);labels=[f'{d:g}' for d in densities]
        for name,key,color in (('Scan and scatter','compact_ms','#2563EB'),('Count D2H','count_d2h_ms','#059669'),('List D2H','list_d2h_ms','#D97706')):
            v=np.array([self.medians(find(jobs,suite='E5_density',size=256,density=d,layout='random',output='compact'),rows,key) for d in densities]);axes[0].bar(labels,v,bottom=left,color=color,edgecolor='white',label=name);left+=v
        axes[0].set_xlabel('Requested density, 256²');axes[0].set_ylabel('Compact GPU stages (ms)');axes[0].legend();axes[0].grid(False,axis='x')
        share=[self.medians(find(jobs,suite='E5_density',size=256,density=d,layout='random',output='compact'),rows,'count_wait_ms')/self.medians(find(jobs,suite='E5_density',size=256,density=d,layout='random',output='compact'),rows,'host_ms') for d in densities]
        axes[1].plot(labels,share,color='#2563EB',marker='o');axes[1].set_ylim(0,1.05);axes[1].set_xlabel('Requested density, 256²');axes[1].set_ylabel('Share of Host time before count is observed')
        self.save(fig,'s15-compact-stages','Event stages and Host count observation',[path],len(next(iter(rows.values()))),'Where Compact spends its time.')

    def integration_matrix(self):
        path=self.evidence('integration','rounds.csv');jobs,rows=all_jobs(self.run);algorithms,shapes=('direct','shared','sat64'),((16,16),(32,8),(8,32));fig,axes=plt.subplots(1,2,figsize=(13,4.6))
        for ax,output in zip(axes,('flags_cpu','compact')):
            m=np.array([[self.medians(find(jobs,suite='integration',algorithm=a,bx=b[0],by=b[1],output=output),rows,'host_ms') for b in shapes] for a in algorithms]);ax.imshow(m,cmap='Blues',aspect='auto');ax.grid(False)
            for i in range(3):
                for j in range(3): ax.text(j,i,f'{m[i,j]:.3f}',ha='center',va='center',fontsize=11,color='white' if m[i,j]>m.mean() else INK)
            ax.set_xticks(range(3));ax.set_xticklabels([str(b) for b in shapes]);ax.set_yticks(range(3));ax.set_yticklabels(algorithms);ax.set_title(f'{output}: Host time (ms)',fontsize=12)
        self.save(fig,'s16-selection-matrix','pilot selection space at 256², r=6',[path],len(next(iter(rows.values()))),'Every candidate configuration in the operating point.')

    def stage_trials(self):
        result={}
        for name,s in capacities(self.run).items():
            result[name]=(self.run/'capacity'/(s.get('alias_of') or name),read_json(self.run/'capacity'/(s.get('alias_of') or name)/'trials.json'),s)
        return result

    def capacity_curves(self):
        data=self.stage_trials();names=[n for n in ('B0','B1','B2','B3','S2','S4','B4') if n in data];fig,axes=plt.subplots(2,len(names),figsize=(3.2*len(names),6.5),sharex=True,sharey='row')
        for col,name in enumerate(names):
            folder,trials,s=data[name];loads=sorted({t['load'] for t in trials})
            for key,color,style,label in (('p50_ms','#64748B','-','p50'),('p95_ms','#2563EB','--','p95'),('p99_ms','#059669',':','p99')):
                axes[0,col].plot(loads,[max((t[key] or np.nan for t in trials if t['load']==m),default=np.nan) for m in loads],color=color,ls=style,marker='o',ms=4,label=label)
            for t in trials: axes[1,col].scatter([t['load']],[t['miss_rate']],s=22,color='#2563EB' if t['passed'] else DEADLINE,marker='o' if t['passed'] else 'x')
            axes[0,col].axhline(10,color=DEADLINE,ls='--');axes[1,col].axhline(.01,color=DEADLINE,ls='--');axes[0,col].set_xscale('log',base=2);axes[0,col].set_yscale('log');axes[1,col].set_yscale('symlog',linthresh=.001);axes[1,col].set_ylim(bottom=0);axes[0,col].set_title(f"{name}: M*={s['capacity']['value']}",fontsize=11);axes[1,col].set_xlabel('M')
        axes[0,0].set_ylabel('Latency (ms)');axes[1,0].set_ylabel('Miss rate, each trial');axes[0,0].legend(fontsize=9)
        self.save(fig,'s17-capacity-curves','every executed trial; × marks a failed trial',[self.run/'capacity'/'stages.json'],sum(len(v[1]) for v in data.values()),'Latency and misses for each stage.')

    def capacity_load(self):
        data=self.stage_trials();names=[n for n in ('B0','B4') if n in data];fig,axes=plt.subplots(1,4,figsize=(18,4.6))
        for name,marker,style in zip(names,'os',('-','--')):
            folder,trials,s=data[name];color=FIXED[name];t=sorted(trials,key=lambda v:v['load']);x=[v['load'] for v in t]
            axes[0].plot(x,[v['throughput_completed_fps'] for v in t],color=color,marker=marker,ls=style,label=name);axes[1].plot(x,[v['max_queue_depth'] for v in t],color=color,marker=marker,ls=style,label=name)
            axes[2].plot(x,[v['dropped']/v['scheduled'] for v in t],color=color,marker=marker,ls=style,label=name);axes[3].plot(x,[v['worst_sensor_miss_rate'] for v in t],color=color,marker=marker,ls=style,label=name)
        x=sorted({v['load'] for n in names for v in data[n][1]});axes[0].plot(x,[20*m for m in x],color=MUTED,ls=':',label='Scheduled 20·M')
        for ax,label in zip(axes,('Completed frames per second','Largest queue depth','Dropped share','Worst stream miss rate')): ax.set_xscale('log',base=2);ax.set_xlabel('Input streams M');ax.set_ylabel(label);ax.legend(fontsize=9)
        self.save(fig,'s18-load-response','each executed trial',[data[n][0]/'trials.json' for n in names],sum(len(data[n][1]) for n in names),'Throughput, queue, drops and fairness.')

    def capacity_boundary(self):
        data=self.stage_trials();name='B4' if 'B4' in data else 'B0';folder,trials,s=data[name];value=s['capacity']['value'];fig,axes=plt.subplots(1,3,figsize=(17,4.8));loads=[m for m in (value,(value or 0)+1) if m];sources=[]
        for load,color,style in zip(loads,('#2563EB',DEADLINE),('-','--')):
            t=next((v for v in reversed(trials) if v['load']==load),None)
            if not t: continue
            rows=[r for r in read_csv(folder/t['file'])];sources.append(folder/t['file']);done=[r for r in rows if r['status']=='completed'];l=np.sort([(int(r['host_ready_ns'])-int(r['scheduled_ns']))/1e6 for r in done]);t0=min(int(r['scheduled_ns']) for r in rows)
            axes[0].plot(l,np.arange(1,len(l)+1)/max(1,len(rows)),color=color,ls=style,label=f'M={load}');axes[1].scatter([(int(r['scheduled_ns'])-t0)/1e9 for r in done],[(int(r['host_ready_ns'])-int(r['scheduled_ns']))/1e6 for r in done],s=4,color=color,alpha=.4,label=f'M={load}')
            axes[2].plot(*zip(*sorted(((int(r['scheduled_ns'])-t0)/1e9,int(r['queue_depth'])) for r in rows)),color=color,ls=style,lw=1,label=f'M={load}')
        axes[0].axvline(10,color=DEADLINE,ls=':');axes[0].set_xscale('log');axes[0].set_xlabel('Latency (ms)');axes[0].set_ylabel('Share of all scheduled frames');axes[1].axhline(10,color=DEADLINE,ls=':');axes[1].set_yscale('log');axes[1].set_xlabel('Scheduled time in cohort (s)');axes[1].set_ylabel('Latency (ms)');axes[2].set_xlabel('Scheduled time in cohort (s)');axes[2].set_ylabel('Queue depth at arrival')
        for ax in axes: ax.legend(fontsize=9)
        self.save(fig,f's19-boundary-{name}','last repeat at the pass load and next load',sources,len(sources),'Inside the boundary: CDF, backlog over time, queue.')

    def timeline_all(self):
        folder=self.evidence('timeline');names=[f'{k}-s{s}' for k in ('staggered','burst') for s in (1,2,4)];fig,axes=plt.subplots(3,2,figsize=(15,9));sources=[]
        for ax,name in zip(axes.T.ravel(),names):
            path=folder/f'{name}.csv.gz';sources.append(path);rows=[r for r in read_csv(path) if r['status']=='completed' and float(r['gpu_finished_ms'])>0][:80]
            if not rows: ax.set_title(f'{name}: no completed frames',fontsize=10);continue
            origin=min(float(r['gpu_start_ms']) for r in rows)
            for r in rows:
                a,b,c,d=[float(r[k])-origin for k in ('gpu_start_ms','gpu_uploaded_ms','gpu_detected_ms','gpu_finished_ms')];slot=int(r['slot'])
                for x0,x1,color in ((a,b,'#64748B'),(b,c,'#2563EB'),(c,d,'#059669')): ax.broken_barh([(x0,max(0,x1-x0))],(slot-.35,.7),facecolors=color)
            over=overlap(path);ax.set_title(f"{name}: overlap {over['overlap_fraction']*100:.1f}% of busy time",fontsize=10);ax.set_ylabel('Slot');ax.grid(False,axis='y')
        for ax in axes[-1]: ax.set_xlabel('GPU Event clock (ms)')
        self.save(fig,'s20-timelines','diagnostic runs; H2D gray, detection blue, return green',sources,len(names),'Measured overlap with 1, 2 and 4 streams.')

    def aux_trials(self):
        path=self.evidence('aux','trials.json');return path,read_json(path)

    def aux_burst(self):
        path,rows=self.aux_trials();fig,ax=plt.subplots(figsize=(8,4.8))
        for stage,marker,style in (('B0','o','-'),('B4','s','--')):
            g=sorted((r for r in rows if r['experiment']=='burst' and r['stage']==stage),key=lambda r:r['load']);ax.plot([r['load'] for r in g],[r['p95_ms'] or np.nan for r in g],color=FIXED[stage],marker=marker,ls=style,label=f'{stage}, burst p95')
        ax.axhline(10,color=DEADLINE,ls='--',label='10 ms deadline');ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xlabel('Simultaneous streams M');ax.set_ylabel('Completed-frame p95 (ms)');ax.legend()
        self.save(fig,'s21-burst','auxiliary; never enters the primary verdict',[path],len(rows),'Simultaneous arrivals.')

    def aux_batch(self):
        path,rows=self.aux_trials();g=[r for r in rows if r['experiment']=='batch'];loads=sorted({r['load'] for r in g});fig,axes=plt.subplots(1,3,figsize=(16,4.6))
        for load,marker,style,color in zip(loads,'os^',('-','--',':'),('#64748B','#2563EB','#059669')):
            s=sorted((r for r in g if r['load']==load),key=lambda r:r['batch']);k=[r['batch'] for r in s]
            axes[0].plot(k,[r['p95_ms'] or np.nan for r in s],color=color,marker=marker,ls=style,label=f'M={load}');axes[1].plot(k,[r['collection_wait_p95_ms'] or 0 for r in s],color=color,marker=marker,ls=style,label=f'M={load}');axes[2].plot(k,[r['mean_batch_size'] or np.nan for r in s],color=color,marker=marker,ls=style,label=f'M={load}')
        for ax,label in zip(axes,('p95 latency (ms)','Collection wait p95 (ms)','Mean frames per batch')): ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8]);ax.set_xticklabels(['1','2','4','8']);ax.set_xlabel('Batch size k');ax.set_ylabel(label);ax.legend(fontsize=9)
        axes[0].axhline(10,color=DEADLINE,ls='--')
        self.save(fig,'s22-batch','auxiliary; a partial batch leaves after 1 ms',[path],len(g),'Batch latency, wait and fill.')

    def telemetry(self):
        path=self.evidence('telemetry.csv');rows=[l.strip().split(',') for l in path.read_text().splitlines() if l.strip()];fig,axes=plt.subplots(1,3,figsize=(16,4.4));x=range(len(rows))
        def value(r,i):
            try: return float(r[i].strip().split()[0])
            except (ValueError,IndexError): return np.nan
        for ax,index,label in zip(axes,(4,6,7),('SM clock (MHz)','Temperature (°C)','Power (W)')):
            ax.plot(x,[value(r,index) for r in rows],color='#2563EB',marker='o',ms=4);ax.set_xlabel('Suite boundary');ax.set_ylabel(label)
        self.save(fig,'s23-gpu-telemetry','read between suites, not during timing',[path],len(rows),'GPU state across the session.')

    def verdict_forest(self):
        names=(('H1','H1 block shape'),('H2_large_radius','H2 SAT64 at r=18'),('H3','H3 Compact at 0.1%'));results=[read_json(s/'summary'/'session_verdicts.json') for s in self.sessions];fig,axes=plt.subplots(1,2,figsize=(14,4.6));sources=[s/'summary'/'session_verdicts.json' for s in self.sessions]
        for i,(key,label) in enumerate(names):
            for n,r in enumerate(results):
                v=r['verdicts'].get(key,{})
                if 'median_reduction' not in v: continue
                y=i+(n-(len(results)-1)/2)*.2;axes[0].plot(v['ci95'],[y,y],color='#2563EB');axes[0].scatter([v['median_reduction']],[y],color='#2563EB',marker='o^s'[n%3],s=60,zorder=3)
        axes[0].axvline(.1,color=DEADLINE,ls='--',label='10% criterion');axes[0].axvline(0,color=INK,lw=1);axes[0].set_yticks(range(3));axes[0].set_yticklabels([l for _,l in names]);axes[0].invert_yaxis();axes[0].set_xlabel('Paired reduction Δ, bootstrap 95% CI');axes[0].legend()
        for i,(key,label,limit) in enumerate((('H4','H4 M*(S2)/M*(S1)',1.1),('H-main','H-main M*(B4)/M*(B0)',1.5))):
            for n,r in enumerate(results):
                v=r['verdicts'].get(key,{})
                if 'ratio' not in v: continue
                axes[1].scatter([v['ratio']],[i+(n-(len(results)-1)/2)*.2],color='white' if v.get('lower_bound') else '#2563EB',edgecolors='#2563EB',linewidths=2,marker='o^s'[n%3],s=70)
            axes[1].plot([limit,limit],[i-.35,i+.35],color=DEADLINE,ls='--')
        axes[1].set_yticks(range(2));axes[1].set_yticklabels(['H4','H-main']);axes[1].invert_yaxis();axes[1].set_xlabel('Capacity ratio (open marker: lower bound)')
        self.save(fig,'s24-verdicts','one marker per session; dashed lines are criteria',sources,len(results),'Every hypothesis against its criterion.')

    def session_capacity(self):
        tables=[capacities(s) for s in self.sessions];names=('B0','B1','B2','B3','S2','S4','B4');fig,ax=plt.subplots(figsize=(10,4.6))
        for n,table in enumerate(tables):
            for k,name in enumerate(names):
                c=table.get(name,{}).get('capacity',{})
                if c.get('value') is None: continue
                ax.scatter([k+(n-(len(tables)-1)/2)*.18],[c['value']],color='#2563EB' if c['status']=='maximum_tested_pass' else 'white',edgecolors='#2563EB',linewidths=2,marker='o^s'[n%3],s=70,label=f'Session {n+1}' if k==0 else None)
        ax.set_xticks(range(len(names)));ax.set_xticklabels(names);ax.set_ylabel('M*, open marker is a bound');ax.legend()
        self.save(fig,'s25-capacity-by-session','same GPU model, frozen plan',[s/'capacity'/'stages.json' for s in self.sessions],len(tables),'Capacity agreement between sessions.')

    MAIN=('fig01_scene','fig02_pfa','fig03_pd','fig04_baseline_stages','fig05_blocks','fig06_local_sum','fig07_compaction','fig08_overlap','fig09_capacity','fig10_ablation')

    def all(self,extra=()):
        for name in self.MAIN+tuple(extra): self.draw(name)
        index=self.out/'index.json';old=read_json(index) if index.exists() else dict(figures=[],missing=[])
        names={i['name'] for i in self.index};figures=[i for i in old['figures'] if i['name'] not in names]+self.index
        write_json(index,dict(figures=figures,missing=self.missing));return self
