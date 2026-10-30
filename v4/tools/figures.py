"""Figures 01–10 from raw evidence, each with source hashes; no data, no panel."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from functional import detect_quantized
from plan import coefficient
from runner import read_csv, read_json, sha, write_json
from stats import all_jobs, capacities, find, series

INK,MUTED='#1F2937','#6B7280'
COLORS=dict(direct='#64748B',shared='#2563EB',sat64='#059669')
MARKS=dict(direct='o',shared='s',sat64='^')
STYLES=dict(direct='-',shared='--',sat64=':')
DEADLINE='#DC2626'
FIXED=dict(B0='#64748B',B4='#2563EB')
plt.rcParams.update({'font.size':13,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':MUTED,'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,
                     'axes.grid':True,'grid.color':'#E5E7EB','grid.linewidth':.8,'axes.axisbelow':True,'lines.linewidth':2,'lines.markersize':8,'legend.frameon':False,'figure.dpi':110})


class Figures:
    def __init__(self,sessions,out,identity,formats=('png','svg','pdf'),show=None):
        self.sessions=[Path(s) for s in sessions];self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True);self.identity=identity
        self.formats=formats;self.show=show or (lambda fig:None);self.index=[];self.missing=[]

    def save(self,fig,name,scope,sources,samples,caption):
        fig.text(.01,.005,f"{self.identity.get('run','')}  {self.identity.get('gpu','')}",color=MUTED,fontsize=8)
        fig.tight_layout(rect=(0,.02,1,1))
        for suffix in self.formats: fig.savefig(self.out/f'{name}.{suffix}',dpi=200,bbox_inches='tight',facecolor='white')
        write_json(self.out/f'{name}.meta.json',dict(name=name,caption=caption,scope=scope,sample_count=samples,sources=[dict(path=str(Path(p).name),sha256=sha(p)) for p in sources],
                                                     plotting_source_sha256=sha(__file__),**self.identity))
        self.index.append(dict(name=name,caption=caption));self.show(fig);plt.close(fig)

    def skip(self,name,reason): self.missing.append(dict(name=name,reason=reason))

    def fig01_scene(self):
        run=self.function_run()
        if not run: return self.skip('fig01_scene','functional evidence missing')
        raw=run/'function'/'inputs'/'multi-isolated-0000.u16'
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

    def all(self):
        for fn in (self.fig01_scene,self.fig02_pfa,self.fig03_pd,self.fig04_baseline_stages,self.fig05_blocks,self.fig06_local_sum,self.fig07_compaction,self.fig08_overlap,self.fig09_capacity,self.fig10_ablation): fn()
        write_json(self.out/'index.json',dict(figures=self.index,missing=self.missing));return self
