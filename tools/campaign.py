"""Campaign state machine: one Run all per runtime until the study closes.

pilot -> (human approves the freeze hash) -> confirm-1 -> confirm-2 -> confirm-3 -> closure.
Durable state lives outside the runtime. A suite is reused only when it finished; a
partial suite is discarded, never continued. Rehearsal output can never become evidence.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import capacity as capacity_tools
import function_stats
import microsuite
from audit import session_audit
from plan import GROUPS, group_jobs, load_plan, matrix, replay_config, validate_plan
from requirements import ledger as requirement_ledger
from runner import Context, read_csv, read_json, sha, write_json
from selection import choose_streams, freeze, select_stages

CONFIRM=('confirm-1','confirm-2','confirm-3')
STAGES=('pilot',)+CONFIRM
STREAM_LABELS=('B3','S1','S2','S4')
ABLATION_LABELS=('B0','B1','B2')


class StopCampaign(Exception):
    """A deliberate stop that needs a person: not a failure of the experiment."""


def now(): return datetime.now(timezone.utc).isoformat()


def runtime_id():
    marker=Path(os.environ.get('RSB_RUNTIME_MARKER','/var/tmp/rsb-runtime-id'))
    if not marker.exists():
        marker.parent.mkdir(parents=True,exist_ok=True);marker.write_text(uuid.uuid4().hex[:12])
    return marker.read_text().strip()


def tree_hash(root):
    root=Path(root)
    return {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}


class Campaign:
    def __init__(self,source,state,work,backend,tree_sha256,approve=None,profile='auto',allow_partial=False,plan_name='v4-pilot.json',display=None):
        self.source,self.state,self.work=Path(source),Path(state),Path(work);self.backend=backend;self.tree=tree_sha256
        self.approve,self.profile,self.allow_partial,self.plan_name=approve,profile,allow_partial,plan_name
        self.display=display or (lambda fig:None);self.state.mkdir(parents=True,exist_ok=True);self.work.mkdir(parents=True,exist_ok=True)
        self.runtime=runtime_id();self.stage=None;self.gates=set();self.warnings=[];self.figs=None
        self.log=self.work/'notebook.log'

    # Durable ledger.
    @property
    def ledger_path(self): return self.state/'campaign.json'

    def load(self):
        if self.ledger_path.exists(): return read_json(self.ledger_path)
        return dict(schema=4,created=now(),source_tree_sha256=self.tree,backend=self.backend,stages={},freeze={},closure=None)

    def save(self,ledger):
        write_json(self.ledger_path,ledger);os.sync()

    def stage_dir(self,stage=None): return self.state/(stage or self.stage)

    def next_stage(self,ledger):
        for stage in STAGES:
            if ledger['stages'].get(stage,{}).get('status')!='complete':
                if stage in CONFIRM and self.allow_partial and ledger['stages'].get(stage,{}).get('status') is None and stage!='confirm-1': return 'close'
                return stage
        return 'close' if not ledger.get('closure') or ledger['closure']['status']!='closed' else 'closed'

    def begin(self,gpu_model):
        ledger=self.load()
        if ledger['source_tree_sha256']!=self.tree:
            raise RuntimeError('This notebook embeds different source from the campaign. Use the original notebook or a new CAMPAIGN_ID.')
        if ledger['backend']!=self.backend:
            raise RuntimeError(f"Campaign backend is {ledger['backend']}; rehearsal and CUDA state never mix. Use a new CAMPAIGN_ID.")
        self.stage=self.next_stage(ledger) if self.profile=='auto' else self.profile
        self.gpu_model=gpu_model or ledger.get('gpu_model')
        if self.stage in ('close','closed'):
            print('Stage:',self.stage);return self.stage
        if self.backend=='cuda' and not self.gpu_model:
            raise RuntimeError('This stage measures a GPU. Select Runtime → Change runtime type → GPU, then Run all.')
        self.plan_path=self.source/'configs'/self.plan_name
        if self.stage in CONFIRM: self.enter_confirmation(ledger)
        else: self.plan=load_plan(self.plan_path);self.bank_dir=self.work/'banks'
        record=ledger['stages'].setdefault(self.stage,dict(status='running',started=now(),runtimes=[]))
        if self.runtime not in record['runtimes']: record['runtimes'].append(self.runtime)
        self.save(ledger)
        self.run=self.work/'run'/self.stage;self.run.mkdir(parents=True,exist_ok=True)
        self.session_seed=self.plan['seed']+STAGES.index(self.stage)
        self.ctx=Context(self.binary_path,self.plan,self.bank_dir,self.work/f'{self.stage}-experiment.log',self.session_seed)
        print(f'Stage: {self.stage}; runtime {self.runtime}; plan {self.plan["profile"]}, rounds {self.plan["rounds"]}, cohort {self.plan["duration_s"]} s')
        return self.stage

    def enter_confirmation(self,ledger):
        info=ledger['freeze'];candidate=self.state/'frozen'/'confirm-plan.json'
        if not info.get('candidate_sha256') or not candidate.exists(): raise StopCampaign('No freeze candidate exists; the pilot has not finished.')
        if self.approve!=info['candidate_sha256']:
            raise StopCampaign('Review the pilot, then set APPROVE_FREEZE = "'+info['candidate_sha256']+'" in the settings cell and Run all in a new runtime.')
        if sha(candidate)!=info['candidate_sha256']: raise RuntimeError('Frozen plan changed after review')
        info['approved_at']=info.get('approved_at') or now()
        others=[r for s in CONFIRM if s!=self.stage for r in ledger['stages'].get(s,{}).get('runtimes',[])]
        if self.runtime in others:
            raise StopCampaign('This runtime already ran another confirmation session. Runtime → Disconnect and delete runtime, reconnect, then Run all.')
        self.plan=load_plan(candidate);self.plan_path=candidate
        if self.plan['source_tree_sha256']!=self.tree: raise RuntimeError('Source differs from the frozen pilot build')
        if self.plan['required_gpu_model']!=self.gpu_model:
            raise StopCampaign(f"This runtime has {self.gpu_model!r}; the frozen plan requires {self.plan['required_gpu_model']!r}. Disconnect and reconnect until that model is assigned. Other models are never pooled.")
        self.bank_dir=self.work/'banks';self.bank_dir.mkdir(exist_ok=True)
        for size,digest in self.plan['bank_sha256'].items():
            local=self.bank_dir/f'bank-{size}.bin';shutil.copy2(self.state/'frozen'/'banks'/local.name,local)
            shutil.copy2(self.state/'frozen'/'banks'/f'bank-{size}.json',self.bank_dir)
            if sha(local)!=digest: raise RuntimeError('Confirmation input bank differs from frozen bytes')

    @property
    def active(self): return self.stage in STAGES

    @property
    def is_pilot(self): return self.stage=='pilot'

    @property
    def binary_path(self): return self.build_dir/'radar_bench'

    @property
    def build_dir(self): return self.work/'build'/self.runtime

    # Exact-exit command execution.
    def shell(self,*args,cwd=None):
        args=[str(a) for a in args];chunks=[]
        with self.log.open('a') as stream:
            stream.write('+ '+' '.join(args)+'\n')
            with subprocess.Popen(args,cwd=cwd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as process:
                for line in process.stdout: stream.write(line);chunks.append(line)
                status=process.wait()
        output=''.join(chunks)
        if status:
            print(output[-3000:]);raise subprocess.CalledProcessError(status,args,output=output)
        return output

    def build(self):
        if not self.active or 'build' in self.gates: return
        flags=['-DRSB_ENABLE_CUDA=ON','-DCMAKE_CUDA_ARCHITECTURES=native'] if self.backend=='cuda' else ['-DRSB_FIXTURE_BACKEND=ON']
        self.shell('cmake','-S',self.source,'-B',self.build_dir,'-G','Ninja','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',f'-DPython3_EXECUTABLE={sys.executable}',*flags)
        self.build_output=self.shell('cmake','--build',self.build_dir,'--parallel',str(os.cpu_count() or 2))
        self.gates.add('build');print('Build complete:',self.binary_path)

    def environment(self):
        if not self.active: return
        name=f'environment/{self.runtime}'
        def body(out):
            subprocess.run([str(self.binary_path),'env','--out',str(out/'device.json')],check=True)
            device=read_json(out/'device.json')
            if device['backend']!=self.backend: raise RuntimeError('Built backend differs from the requested backend')
            env=dict(runtime=self.runtime,utc=now(),python=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),device=device,gpu_model=self.gpu_model,
                     binary_sha256={b:sha(self.build_dir/b) for b in ('radar_bench','test_pipeline','test_cuda','test_replay','test_reference','test_synthetic')},
                     tools={t:self.shell(t,'--version').strip().splitlines()[0] for t in ('cmake','ninja','c++')+(('nvcc',) if self.backend=='cuda' else ())})
            cache=(self.build_dir/'CMakeCache.txt').read_text().splitlines()
            env['compile_flags']=[l for l in cache if l.startswith(('CMAKE_CUDA_FLAGS','CMAKE_CXX_FLAGS','CMAKE_BUILD_TYPE','CMAKE_CUDA_ARCHITECTURES'))]
            for package in ('numpy','pandas','matplotlib'):
                env.setdefault('python_packages',{})[package]=__import__(package).__version__
            if self.backend=='cuda':
                (out/'nvidia-smi.txt').write_text(self.shell('nvidia-smi'))
            write_json(out/'environment.json',env)
            (out/'build.log').write_text(self.build_output);shutil.copy2(self.build_dir/'compile_commands.json',out/'compile_commands.json')
        self.suite(name,body,reuse=False)
        print('Device:',read_json(self.run/name/'device.json'))

    def ctest(self):
        if not self.active: return
        self.shell('ctest','--test-dir',self.build_dir,'--output-on-failure','--no-tests=error')
        listing=self.shell('ctest','--test-dir',self.build_dir,'-N')
        if 'backend_pipeline' not in listing or 'backend_direct' not in listing: raise RuntimeError('Device tests are absent')
        shutil.copy2(self.build_dir/'Testing'/'Temporary'/'LastTest.log',self.run/'environment'/self.runtime/'ctest.log')
        self.checkpoint(f'environment/{self.runtime}');self.gates.add('ctest');print('CTest passed, including device suites')

    # Suites: reuse only complete ones.
    def telemetry(self,name,when):
        if self.backend!='cuda': return
        probe=subprocess.run(['nvidia-smi','--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu','--format=csv,noheader'],text=True,capture_output=True)
        with (self.run/'telemetry.csv').open('a') as f: f.write(f'{now()},{self.runtime},{name},{when},{probe.stdout.strip()}\n')

    def archive(self,name): return self.stage_dir()/'suites'/(name.replace('/','__')+'.tar.gz')

    def checkpoint(self,name):
        target=self.archive(name);target.parent.mkdir(parents=True,exist_ok=True);temp=target.with_suffix('.tmp')
        with tarfile.open(temp,'w:gz') as t: t.add(self.run/name,arcname=name)
        temp.replace(target);os.sync()

    def suite(self,name,fn,reuse=True):
        final=self.run/name
        if final.exists(): return True
        archive=self.archive(name)
        if reuse and archive.exists():
            with tarfile.open(archive) as t: t.extractall(self.run,filter='data')
            print(f'{name}: reused the finished suite');return True
        partial=final.with_name(final.name+'.partial');shutil.rmtree(partial,ignore_errors=True);partial.parent.mkdir(parents=True,exist_ok=True);partial.mkdir()
        start=time.time();self.telemetry(name,'start');fn(partial);self.telemetry(name,'end')
        write_json(partial/'suite-run.json',dict(runtime=self.runtime,started_ago_s=time.time()-start,finished=now(),warnings=list(self.ctx.warnings)))
        self.warnings+=self.ctx.warnings;self.ctx.warnings=[]
        partial.replace(final);self.checkpoint(name);print(f'{name}: finished in {time.time()-start:.0f} s');return True

    def require(self,*gates):
        missing=[g for g in gates if g not in self.gates]
        if missing: raise RuntimeError(f'Gates not passed: {missing}')

    def generate_banks(self,folder,seed):
        sizes=','.join(f'{k}:{v}' for k,v in self.plan['bank_frames'].items())
        if sum(int(k)**2*2*v for k,v in self.plan['bank_frames'].items())>256*2**20: raise ValueError('Input banks exceed the 256 MiB budget')
        self.ctx.execute('generate','--out',folder,'--sizes',sizes,'--seed',seed)
        return {k:sha(Path(folder)/f'bank-{k}.bin') for k in self.plan['bank_frames']}

    def banks(self):
        if not self.active: return
        self.require('ctest')
        if self.is_pilot:
            self.suite('banks',lambda out:self.generate_banks(out,self.plan['seed']));self.bank_dir=self.run/'banks';self.ctx.banks=self.bank_dir
        else:
            (self.run/'banks-frozen.json').write_text(json.dumps(self.plan['bank_sha256'],indent=2))
        print('Input banks:',{p.name:p.stat().st_size for p in sorted(self.bank_dir.glob('*.bin'))})

    def correctness(self):
        if not self.active: return
        self.require('ctest')
        self.suite(f'validation/{self.runtime}',lambda out:self.ctx.execute('validate','--out',out/'correctness.csv','--failures',out/'failure'),reuse=False)
        rows=read_csv(self.run/'validation'/self.runtime/'correctness.csv');self.gates.add('correctness')
        print(f"E0 passed: {len(rows)} path/case rows, {sum(int(r['candidates']) for r in rows):,} candidates compared, zero mismatches")

    def smoke(self):
        if not self.is_pilot: return
        self.require('correctness')
        def body(out):
            pick=[next(j for j in matrix() if j['suite']==s and all(j[k]==v for k,v in w.items())) for s,w in
                  (('E3',dict(size=256)),('E4',dict(size=256,algorithm='shared')),('E4',dict(size=256,algorithm='sat64')),('E5_density',dict(size=256,output='compact')),('E5_actual_scene',dict(size=256)))]
            microsuite.execute(self.ctx,out,'smoke',pick,{j['id']:2 for j in pick},2)
            config=dict(size=256,training=4,algorithm='direct',bx=16,by=16,padding=0,output='flags_cpu',streams=1)
            write_json(out/'smoke-replay.json',capacity_tools.trial(self.ctx,config,1,out,'smoke-replay',seconds=min(1,self.plan['duration_s'])))
        self.suite('smoke',body)

    def replay_check(self):
        if not self.active: return
        self.require('correctness')
        config=dict(size=256,training=4,algorithm='direct',bx=16,by=16,padding=0,output='flags_cpu',streams=1)
        cap=self.plan.get('load_cap',self.plan['loads'][-1])
        self.suite('replay',lambda out:capacity_tools.replay_check(self.ctx,config,[m for m in self.plan['loads'] if m<=cap],out))
        limited=[r['load'] for r in read_json(self.run/'replay'/'replay_check.json') if r['host_replay_limited']]
        print('Replay-only issuance over 1 ms p99 at M =',limited or 'none')

    def functional(self):
        if not (self.is_pilot or self.stage=='confirm-1'): print('Functional evidence belongs to pilot and confirm-1');return
        self.require('correctness')
        def body(out):
            (out/'inputs').mkdir();self.ctx.execute('function','--out',out,'--frames',self.plan['functional_frames'],'--seed',self.plan['seed'],'--keep',8)
            function_stats.finish(out,self.plan['seed'],8)
        self.suite('function',body)
        print(json.dumps({k:v for k,v in read_json(self.run/'function'/'manifest.json').items() if k in ('frames_per_condition','conditions','continuous_within_tolerance','max_candidate_disagreement','total_clipped_cells','all_cuda_paths_match','numpy_rechecked_frames')}))

    def micro(self,group):
        if not self.active: return
        self.require('correctness')
        def body(out):
            frozen={j['id']:self.plan['calls_by_job'][j['id']] for j in group_jobs(group)} if self.stage in CONFIRM else None
            microsuite.run(self.ctx,group,out,frozen)
        self.suite(group,body)

    def select(self):
        if not self.active: return
        self.stages=select_stages(self.run) if self.is_pilot else {k:v for k,v in self.plan['stages'].items() if k!='B4'}
        write_json(self.run/'selected-stages.json',self.stages);print('Selected:',json.dumps(self.stages))

    def search(self,label,config,alias=None):
        name=f'capacity/{label}'
        if alias: return
        ladder=self.plan['loads'] if self.is_pilot else self.plan['ladders'][label]
        cap=self.plan.get('load_cap',self.plan['loads'][-1])
        write=lambda out:capacity_tools.search(self.ctx,label,config,ladder,cap,out)
        self.suite(name,write)

    def capacity_streams(self):
        if not self.active: return
        self.require('correctness')
        b3=self.stages['B3'];self.search('B3',b3)
        self.search('S2',dict(b3,streams=2));self.search('S4',dict(b3,streams=4))

    def capacity_stages(self):
        if not self.active: return
        self.require('correctness')
        done={}
        for label in ('B0','B1','B2'):
            config=self.stages[label];key=json.dumps(config,sort_keys=True);alias=None
            if key==json.dumps(self.stages['B3'],sort_keys=True): alias='B3'
            alias=alias or done.get(key);self.search(label,config,alias);done.setdefault(key,label)
        self.index_capacity()

    def index_capacity(self):
        stages={};b3=self.stages['B3']
        def entry(label,config,folder=None):
            folder=folder or label
            stages[label]=dict(config=config,capacity=read_json(self.run/'capacity'/folder/'capacity.json'),alias_of=None if folder==label else folder)
        entry('B3',b3)
        for label in ('B0','B1','B2'):
            config=self.stages[label]
            folder=next((f for f in stages if stages[f]['config']==config and not stages[f]['alias_of']),label);entry(label,config,folder)
        entry('S1',b3,'B3');entry('S2',dict(b3,streams=2));entry('S4',dict(b3,streams=4))
        if self.is_pilot:
            streams,why=choose_streams({k:stages[k]['capacity'] for k in ('S1','S2','S4')})
            write_json(self.run/'selected-streams.json',dict(streams=streams,reason=why))
        else: streams=self.plan['stages']['B4']['streams']
        entry('B4',dict(b3,streams=streams),{1:'B3',2:'S2',4:'S4'}[streams])
        write_json(self.run/'capacity'/'stages.json',stages);self.capacity_index=stages
        print('Capacity:',{k:(s['capacity']['status'],s['capacity']['value']) for k,s in stages.items()})

    def timeline(self):
        if not self.active: return
        self.require('correctness')
        stages=self.capacity_index
        load=self.plan.get('timeline_load') or max(stages['S2']['capacity']['value'] or 8,8)
        seconds=min(1,self.plan['duration_s'])
        def body(out):
            for s in (1,2,4):
                config=dict(self.stages['B3'],streams=s)
                capacity_tools.trial(self.ctx,config,load,out,f'staggered-s{s}',mode='timeline',seconds=seconds)
                capacity_tools.trial(self.ctx,config,8,out,f'burst-s{s}',mode='timeline',seconds=seconds,burst=True)
        self.suite('timeline',body)

    def auxiliary(self):
        if not (self.is_pilot or self.stage=='confirm-1'): print('E8 auxiliaries belong to pilot and confirm-1');return
        self.require('correctness')
        stages=self.capacity_index;b0,b4=stages['B0'],stages['B4']
        m0,m4=b0['capacity']['value'] or 4,b4['capacity']['value'] or 4
        def body(out):
            rows=[]
            for label,s in (('B0',b0),('B4',b4)):
                for load in sorted({4,m0,m4}):
                    t=capacity_tools.trial(self.ctx,s['config'],load,out,f'burst-{label}-m{load}',burst=True);t.update(experiment='burst',stage=label);rows.append(t)
            for k in (1,2,4,8):
                for load in sorted({1,max(1,m4//2),m4}):
                    t=capacity_tools.trial(self.ctx,b4['config'],load,out,f'batch-k{k}-m{load}',batch=k);t.update(experiment='batch',stage='B4');rows.append(t)
            write_json(out/'trials.json',rows)
        self.suite('aux',body)

    def statistics(self):
        if not self.active: return None
        import stats
        result=stats.session_summary(self.run);print(json.dumps({k:v.get('status') for k,v in result['verdicts'].items()},indent=1));return result

    def audit(self):
        if not self.active: return None
        result=session_audit(self.run,self.plan,self.backend)
        print('Session audit:',result['status'],result['failures'])
        if result['status']=='fail': raise RuntimeError(f"Session audit failed: {result['failures']}")
        return result

    def figure_set(self,sessions=None,out=None):
        from figures import Figures
        return Figures(sessions or [self.run],out or self.run/'figures',dict(run=self.stage,gpu=self.gpu_model or self.backend,source_tree=self.tree),show=self.display,banks=getattr(self,'bank_dir',None))

    def figure(self,*names):
        """Plotting runs between suites, and a plotting failure never costs a measurement."""
        if not self.active: return
        figures=self.figure_set()
        for name in names: figures.draw(name)
        absent=[i['name'] for i in figures.missing if 'FileNotFoundError' in i['reason'] or 'evidence missing' in i['reason']]
        if absent: print('No evidence in this stage for:',', '.join(absent))
        for item in figures.missing:
            if item['name'] not in absent: print('Not plotted:',item)

    def figures(self):
        if not self.active: return
        result=self.figure_set().all(('telemetry','verdict_forest','session_capacity'));print('Figures:',len(result.index),'missing:',result.missing)

    def session_manifest(self,ledger):
        write_json(self.run/'config.resolved.json',self.plan)
        env=[read_json(p) for p in sorted((self.run/'environment').glob('*/environment.json'))]
        banks={p.stem:read_json(p) for p in sorted(self.bank_dir.glob('bank-*.json'))}
        record=dict(stage=self.stage,profile=self.plan['profile'],status='complete',started=ledger['stages'][self.stage]['started'],finished=now(),runtimes=ledger['stages'][self.stage]['runtimes'],
                    gpu_model=self.gpu_model,backend=self.backend,performance_valid=self.backend=='cuda',source_tree_sha256=self.tree,session_seed=self.session_seed,
                    plan_sha256=sha(self.plan_path),environment=env,input_banks=banks,warnings=self.warnings)
        write_json(self.run/'manifest.json',record)

    def bundle(self,folder,target,arcname=''):
        target=Path(target);temp=target.with_suffix('.tmp');checks={str(p.relative_to(folder)):sha(p) for p in sorted(Path(folder).rglob('*')) if p.is_file()}
        write_json(Path(folder)/'checksums.json',checks)
        with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(Path(folder).rglob('*')):
                if p.is_file(): z.write(p,str(Path(arcname)/p.relative_to(folder)))
        temp.replace(target);(target.parent/(target.name+'.sha256')).write_text(f'{sha(target)}  {target.name}\n');os.sync();return target

    def finish_session(self):
        if not self.active: return None
        # A resumed session keeps the correctness and environment records of its earlier runtimes.
        for archive in sorted((self.stage_dir()/'suites').glob('*.tar.gz')):
            if not (self.run/archive.name[:-7].replace('__','/')).exists():
                with tarfile.open(archive) as t: t.extractall(self.run,filter='data')
        ledger=self.load();self.session_manifest(ledger);shutil.copy2(self.log,self.run/'notebook.log');shutil.copy2(self.ctx.log,self.run/'experiment.log') if self.ctx.log.exists() else None
        evidence=self.bundle(self.run,self.stage_dir()/'evidence.zip')
        ledger['stages'][self.stage].update(status='complete',finished=now(),gpu_model=self.gpu_model,evidence_sha256=sha(evidence),plan_sha256=sha(self.plan_path))
        ledger.setdefault('gpu_model',self.gpu_model);self.save(ledger);print('Evidence:',evidence);return evidence

    def freeze(self):
        """Freeze candidate for review. Nothing promotes it to confirmation automatically."""
        if not self.is_pilot: return None
        ledger=self.load();stages=self.capacity_index;folder=self.state/'frozen';(folder/'banks').mkdir(parents=True,exist_ok=True)
        hashes=self.generate_banks(folder/'banks',self.plan['confirm_seed'])
        chosen=dict(self.stages,B4=stages['B4']['config'])
        calls={}
        for group in GROUPS: calls.update(read_json(self.run/group/'calls.json'))
        labels=('B0','B1','B2','B3','S1','S2','S4');pilot={k:stages[k]['capacity'] for k in labels}
        frozen=freeze(self.plan,chosen,pilot,calls,sha(self.stage_dir()/'evidence.zip'),self.tree,self.gpu_model,hashes)
        frozen['timeline_load']=max(pilot['S2']['value'] or 8,8);validate_plan(frozen)
        path=folder/'confirm-plan.json';write_json(path,frozen)
        review=dict(frozen_plan_sha256=sha(path),stages=chosen,pilot_capacity=pilot,load_cap=frozen['load_cap'],gpu_model=self.gpu_model,warnings=self.warnings,
                    pfa=read_csv(self.run/'function'/'pfa.csv'),functional=read_json(self.run/'function'/'manifest.json'),
                    streams=read_json(self.run/'selected-streams.json'))
        write_json(self.stage_dir()/'pilot-review.json',review)
        ledger['freeze']=dict(candidate_sha256=sha(path),written=now());self.save(ledger)
        print('Selected:',json.dumps(chosen,indent=1));print('Pilot M*:',{k:(v['status'],v['value']) for k,v in pilot.items()});print('Load cap:',frozen['load_cap'])
        print(f'\nReview the pilot. To approve, set in the settings cell:\nAPPROVE_FREEZE = "{sha(path)}"')
        return sha(path)

    def next_step(self):
        ledger=self.load();following=self.next_stage(ledger)
        return dict(stage=self.stage,next=following)

    # Campaign closure: runs in the confirm-3 runtime, or alone without a GPU.
    def ready_to_close(self):
        return self.next_stage(self.load())=='close'

    def close(self):
        import stats
        from figures import Figures
        ledger=self.load();final=self.state/'final';final.mkdir(exist_ok=True);work=self.work/'final';shutil.rmtree(work,ignore_errors=True);work.mkdir()
        done=[s for s in CONFIRM if ledger['stages'].get(s,{}).get('status')=='complete']
        if not done: raise RuntimeError('No completed confirmation session')
        dirs=[]
        for stage in ('pilot',)+tuple(done):
            target=work/'sessions'/stage;target.mkdir(parents=True)
            with zipfile.ZipFile(self.stage_dir(stage)/'evidence.zip') as z: z.extractall(target)
            checks=read_json(target/'checksums.json')
            if any(sha(target/name)!=digest for name,digest in checks.items()): raise RuntimeError(f'{stage} evidence failed its checksums')
            if stage!='pilot': dirs.append(target)
        for path in (self.state/'frozen'/'confirm-plan.json',self.stage_dir('pilot')/'pilot-review.json'): shutil.copy2(path,work/path.name)
        summary_dir=work/'summary';summary_dir.mkdir()
        summary=stats.campaign_summary(dirs,summary_dir);gpu=ledger['gpu_model']
        conclusion=stats.conclusion(summary,gpu);(summary_dir/'conclusion.txt').write_text(conclusion+'\n')
        for name in ('timing_summary.csv','capacity_summary.csv'):
            for d in dirs: shutil.copy2(d/'summary'/name,summary_dir/f'{d.name}-{name}')
        figures=Figures(dirs,work/'figures',dict(run='confirmation '+'+'.join(d.name for d in dirs),gpu=gpu,source_tree=self.tree),show=self.display).all(('verdict_forest','session_capacity'))
        mismatches=dict(sums=0,flags=0,lists=0)
        for d in dirs:
            for path in (d/'validation').glob('*/correctness.csv'):
                for r in read_csv(path):
                    mismatches['sums']+=int(r['sum_mismatches']);mismatches['flags']+=int(r['flag_mismatches']);mismatches['lists']+=int(r['list_mismatches'])
        stages_table=read_json(dirs[-1]/'capacity'/'stages.json');chosen={k:stages_table[k]['config'] for k in ('B0','B1','B2','B3','B4')}
        deck=work/'radar-stream-final-deck.pptx'
        try:
            import deck as deck_tools
            deck_tools.build(deck,work/'figures',summary,conclusion,dict(gpu=gpu,run='confirmation'),mismatches,chosen);deck_ok=True
        except ImportError as error: deck_ok=False;print('Deck not built:',error)
        audits=[read_json(d/'audit.json') for d in dirs]
        runtimes=[set(ledger['stages'][s]['runtimes']) for s in done]
        distinct=all(a.isdisjoint(b) for i,a in enumerate(runtimes) for b in runtimes[i+1:])
        models={ledger['stages'][s]['gpu_model'] for s in done};first=dirs[0]
        fn=read_json(first/'function'/'manifest.json') if (first/'function'/'manifest.json').exists() else {}
        rehearsal=self.backend!='cuda'
        verdicts=summary['verdicts'];none_missing=all(v['status']!='incomplete' for v in verdicts.values())
        facts=dict(correctness=sum(mismatches.values())==0,functional=fn.get('status')=='passed' and (fn.get('complete_design_sample') or rehearsal),frozen_banks=True,
                   frozen=bool(ledger['freeze'].get('approved_at')),micro=all((d/g/'rounds.csv').exists() for d in dirs for g in GROUPS),backend_tests=all(any((d/'environment').glob('*/ctest.log')) for d in dirs),
                   aux=(first/'aux'/'trials.json').exists(),verdicts=none_missing,three_sessions=len(done)==3 and len(models)==1 and distinct,
                   capacity=all((d/'capacity'/'stages.json').exists() for d in dirs),timeline=all(len(list((d/'timeline').glob('*.csv.gz')))>=6 for d in dirs),
                   denominators=all(a['status'] in ('pass','fixture') for a in audits),replay_check=all((d/'replay'/'replay_check.json').exists() for d in dirs),
                   manifest=all((d/'manifest.json').exists() for d in dirs),audit=all(a['status']=='pass' for a in audits) or rehearsal,deck=deck_ok,figures=not figures.missing)
        rows=requirement_ledger(facts)
        write_json(work/'requirements-audit.json',rows)
        incomplete=[r['id'] for r in rows if r['status']=='incomplete']
        owner=[r['id'] for r in rows if r['status']=='owner_decision']
        status='rehearsal' if rehearsal else 'closed' if not incomplete and len(done)==3 else 'open'
        closure=dict(status=status,utc=now(),sessions=done,gpu_model=gpu,verdicts={k:v['status'] for k,v in verdicts.items()},conclusion=conclusion,incomplete_requirements=incomplete,
                     owner_decisions=owner,optional_not_performed=[r['id'] for r in rows if r['status']=='optional_not_performed'],facts=facts,figures_missing=figures.missing,source_tree_sha256=self.tree)
        write_json(work/'closure.json',closure)
        bundle=self.bundle(work,final/'radar-stream-final-evidence.zip')
        ledger['closure']=dict(closure,evidence_sha256=sha(bundle));self.save(ledger)
        print('Closure:',status);print(conclusion)
        if incomplete: print('Incomplete requirements:',incomplete)
        if owner: print('Owner decisions outstanding:',owner)
        return closure

