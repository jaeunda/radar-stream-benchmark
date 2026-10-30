"""Exercise pilot/freeze/confirmation orchestration with explicitly fake unit fixtures.

Everything remains in TemporaryDirectory; fixture timings are never result evidence.
"""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import experiments

class Orchestration(unittest.TestCase):
    def test_pilot_boundary_and_frozen_confirmation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);binary=root/'radar_experiment';binary.write_text('unit fixture')
            (root/'radar_return').write_text('unit fixture')
            plan=json.loads((Path(__file__).resolve().parents[1]/'configs/v2-pilot.json').read_text())
            plan.update(rounds=1,bank_frames=1,loads=[1,4,8],duration_s=.1)
            plan_path=root/'pilot.json';plan_path.write_text(json.dumps(plan))
            def bank(path,size,seed,frames):
                path.write_text(f'fixture:{size}:{seed}')
                return dict(sha256=experiments.sha(path),frames=frames,clipping_count=0)
            def run(cmd,**kwargs):
                if cmd[0]=='ctest':return subprocess.CompletedProcess(cmd,0,'unit fixture gates')
                if Path(cmd[0]).name=='radar_return':
                    dest=Path(cmd[-1]);calls=int(cmd[5]);compact=cmd[4]=='compact'
                    dest.write_text('round,calls,host_ms,return_ms,candidates,bytes\n'+f'0,{calls},{.15 if compact else .3},.1,10,44\n')
                else:
                    mode=cmd[1];dest=Path(cmd[14]);load=int(cmd[15]);extent=float(cmd[16])
                    if mode=='micro':
                        detect={'direct':.3,'shared':.2,'sat64':.1}[cmd[7]]
                        host=detect+(.05 if cmd[8]=='compact' else .1)
                        dest.write_text('round,calls,host_ms,h2d_ms,detection_ms,return_ms,candidates\n'+f'0,{load},{host},.01,{detect},.01,10\n')
                    else:
                        fields=['sensor_id','frame_id','slot','scheduled_ns','enqueued_ns','dequeued_ns','host_ready_ns','queue_depth','status','deadline_miss']
                        with dest.open('w') as f:
                            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
                            for i in range(round(extent*20)*load):
                                sensor,frame=i%load,i//load
                                scheduled=frame*50000000+sensor*50000000//load
                                late=load>4 and mode!='replay_host'
                                writer.writerow(dict(sensor_id=sensor,frame_id=frame,slot=0,scheduled_ns=scheduled,enqueued_ns=scheduled+100,
                                    dequeued_ns=scheduled+200,host_ready_ns=scheduled+(20000000 if late else 1000000),
                                    queue_depth=1,status='completed',deadline_miss=int(late)))
                return subprocess.CompletedProcess(cmd,0,'explicit unit fixture')
            def output(cmd,**kwargs):
                return 'fixture GPU, fixture uuid, fixture driver, 1000' if cmd[0]=='nvidia-smi' else 'cuda_pipeline cuda_direct'
            args=SimpleNamespace(plan=plan_path,binary=binary,out=root/'pilot',session='fixture')
            with patch.object(experiments,'bank',side_effect=bank),patch.object(experiments.subprocess,'run',side_effect=run),patch.object(experiments.subprocess,'check_output',side_effect=output):
                experiments.run(args)
                caps=json.loads((args.out/'capacity.json').read_text())
                self.assertEqual(caps['B0']['value'],4)
                self.assertEqual(caps['B0']['status'],'maximum_tested_pass')
                frozen=args.out/'confirm-plan.json';cfg=json.loads(frozen.read_text())
                self.assertTrue(cfg['frozen']);self.assertEqual(cfg['ablation']['B4']['streams'],1)
                self.assertEqual(cfg['ablation']['B2']['algorithm'],'sat64')
                experiments.validate_plan(cfg)
                self.assertEqual(cfg['required_gpu_model'],'fixture GPU')
                # Source/bank/model checks run before confirmation's measurement stage.
                cfg['bank_sha256']['256']='corrupt';frozen.write_text(json.dumps(cfg))
                args.plan=frozen;args.out=root/'confirm'
                with self.assertRaisesRegex(RuntimeError,'input bank'):
                    experiments.run(args)

if __name__=='__main__':unittest.main()
