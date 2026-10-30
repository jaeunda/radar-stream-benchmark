"""V3 regression: unchanged v2 execution and plots derived from retained evidence.

Synthetic GPU fixtures exist only in temporary directories and never claim results.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))


class NotebookContract(unittest.TestCase):
    def test_saved_v2_source_and_execution_are_preserved(self):
        from make_validation_v3_notebook import build
        v2=json.loads((ROOT/'notebooks/radar_stream_validation_v2.ipynb').read_text())
        v3=build(); original={c['id']:c for c in v2['cells']}; current={c['id']:c for c in v3['cells']}
        for name in ('source-payload','source','validation-v2-overlay','prerequisites','build','validation'):
            self.assertEqual(current[name],original[name],name)
        self.assertEqual(v3,json.loads((ROOT/'notebooks/radar_stream_validation_v3.ipynb').read_text()))
        for cell in v3['cells']:
            if cell['cell_type']=='code':compile(''.join(cell['source']),cell['id'],'exec')
        # The same commands and arguments, in the same order, without the report call.
        import ast
        def calls(text):
            nodes=[n for n in ast.walk(ast.parse(text)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='run']
            return [ast.dump(n) for n in sorted(nodes,key=lambda n:n.lineno)]
        experiments=''.join(original['v2-experiments']['source']).split('if RUN_REPORT and')[0]
        actual='\n'.join(''.join(current[n]['source']) for n in ('v3-functional-experiment','v3-functional-cuda-experiment','v3-gpu-experiments'))
        self.assertEqual(calls(experiments),calls(actual))
        for cell in v3['cells']:
            if cell['cell_type']=='code':
                self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='run'
                                     and any(isinstance(a,ast.Starred) and isinstance(a.value,ast.Name) and a.value.id=='report' for a in n.args)
                                     for n in ast.walk(ast.parse(''.join(cell['source'])))))
        settings=''.join(current['settings']['source'])
        self.assertIn('RUN_FUNCTIONAL = False',settings);self.assertIn('RUN_PILOT = False',settings)
        self.assertLess(v3['cells'].index(current['v3-gpu-figures']),v3['cells'].index(current['export']))


@unittest.skipUnless(importlib.util.find_spec('matplotlib'),'optional plotting dependencies required')
class EvidenceFigures(unittest.TestCase):
    def setUp(self):
        import matplotlib
        matplotlib.use('Agg')
        from visualize_v3 import Visualizer
        self.Visualizer=Visualizer

    def tearDown(self):
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_exact_oracle_positive_border_and_export(self):
        import numpy as np
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);v=self.Visualizer(root)
            power=np.ones((9,11),dtype=np.uint16);power[4,5]=100;power[0,0]=1000
            sums,valid=v.local_sums(power,1,1)
            expected=np.zeros(power.shape)
            for y in range(2,7):
                for x in range(2,9):
                    expected[y,x]=sum(int(power[yy,xx]) for yy in range(y-2,y+3) for xx in range(x-2,x+3)
                                       if abs(yy-y)>1 or abs(xx-x)>1)
            np.testing.assert_array_equal(sums,expected)
            flags=valid & (power>expected)
            self.assertTrue(flags[4,5]);self.assertFalse(flags[0,0])
            source=root/'raw.bin';source.write_bytes(power.tobytes())
            v.maps('fixture',power,sums,flags,1,1,2**32,[source])
            self.assertEqual(len(v.index),3)
            for item in v.index:
                for suffix in ('png','svg','data.json','meta.json'):self.assertTrue((root/(item['name']+'.'+suffix)).exists())
                meta=json.loads((root/(item['name']+'.meta.json')).read_text())
                self.assertEqual(meta['sources'][0]['sha256'],hashlib.sha256(source.read_bytes()).hexdigest())
            data=json.loads((root/'fixture-maps.data.json').read_text())
            self.assertEqual(data['flags'],data['oracle_flags'])
            self.assertFalse(plt.get_fignums())

    def test_all_functional_conditions_with_actual_reference(self):
        from functional import run
        binary=ROOT/'build/cpu/radar_bench'
        if not binary.exists(): self.skipTest('Build CPU reference first')
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); folder=root/'functional'
            run(binary,folder,frames=2,size=40)
            v=self.Visualizer(root/'figures');collected={}
            def capture(fig,name,data,*args,**kwargs):
                collected[name]=data;plt.close(fig)
            with patch.object(v,'save',side_effect=capture):v.functional(folder,binary)
            self.assertIn('05-pfa',collected);self.assertIn('05-pd',collected)
            for i in range(14):
                stem=f'07-condition-{i:02d}'
                self.assertIn(stem+'-quantization',collected)
                self.assertEqual(collected[stem+'-maps']['flags'],collected[stem+'-maps']['oracle_flags'])
            self.assertEqual(len(collected),59)
            # A retained input changed after collection must never become a figure.
            (folder/'inputs/00-0000.u16').write_bytes(b'corrupt')
            with patch.object(v,'save',side_effect=capture),self.assertRaisesRegex(ValueError,'hash mismatch'):v.functional(folder,binary)

    def test_gpu_fixture_preserves_rounds_and_separates_timeline(self):
        import matplotlib.pyplot as plt
        from visualize_v3 import sha
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);records=[]
            def record(name,mode,content,configuration,**kwargs):
                path=root/name;path.write_text(content)
                records.append(dict(file=name,sha256=sha(path),mode=mode,configuration=configuration,load=1,extent=.1,**kwargs))
            config=dict(suite='E4',size=128,training=4,algorithm='direct',output='flags_cpu',bx=16,by=16,padding=0,streams=1)
            for i,value in enumerate((1.,3.)):
                record(f'micro-r{i:03d}-c000.csv','micro',f'round,calls,host_ms,h2d_ms,detection_ms,return_ms,candidates\n0,10,{value},.1,.2,.3,5\n',config)
            resource=root/'resources.json'
            resource.write_text(json.dumps(dict(registers=32,static_shared_bytes=0,dynamic_shared_bytes=1024,
                                                active_blocks_per_sm=2,device_bytes_per_slot=4096,pinned_bytes_per_slot=4096)))
            records[0]['resources']=dict(file=resource.name,sha256=sha(resource))
            header='sensor_id,frame_id,slot,scheduled_ns,enqueued_ns,dequeued_ns,host_ready_ns,queue_depth,status,deadline_miss,gpu_start_ms,gpu_uploaded_ms,gpu_detected_ms,gpu_finished_ms\n'
            body='0,0,0,0,10,20,1000000,1,completed,0,0,0,0,0\n0,1,0,50000000,50000010,50000020,51000000,1,completed,0,0,0,0,0\n'
            record('B0-m1-r0.csv','replay',header+body,config)
            record('timeline-s1.csv','timeline',header+body.replace(',0,0,0,0\n',',1,2,3,4\n'),config)
            manifest=dict(session='synthetic-test',gpu='synthetic-test',performance_valid=False)
            (root/'manifest.json').write_text(json.dumps(manifest));(root/'records.json').write_text(json.dumps(records))
            v=self.Visualizer(root/'figures');collected={}
            def capture(fig,name,data,*args,**kwargs):collected[name]=data;plt.close(fig)
            with patch.object(v,'save',side_effect=capture):v.session(root)
            values=collected['09-E4-128-host_ms']['configurations'][0]['rows']
            self.assertEqual([float(r['host_ms']) for r in values],[1.,3.])
            self.assertNotIn('11-B0-m1-r0-timeline',collected)
            self.assertIn('11-timeline-s1-timeline',collected)
            self.assertEqual(len(collected['12-capacity-trials']['B0']),1)
            self.assertIn('09-resources-registers',collected)
            (root/'micro-r000-c000.csv').write_text('corrupt')
            with patch.object(v,'save',side_effect=capture),self.assertRaisesRegex(ValueError,'hash mismatch'):v.session(root)

    def test_cuda_counts_use_recorded_evidence(self):
        from visualize_v3 import sha
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);raw=root/'c00-direct-flags_cpu.csv'
            raw.write_text('frame,candidates,mismatches\n0,3,0\n1,2,0\n')
            records=[dict(condition=0,algorithm='direct',output='flags_cpu',frames=2,file=raw.name,sha256=sha(raw))]
            (root/'manifest.json').write_text(json.dumps(dict(status='passed',records=records)))
            v=self.Visualizer(root/'figures');collected={}
            def capture(fig,name,data,*args,**kwargs):collected[name]=data;plt.close(fig)
            with patch.object(v,'save',side_effect=capture):v.cuda_validation(root)
            self.assertEqual(collected['08-cuda-agreement']['mismatches'],[0])
            raw.write_text('corrupt')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):v.cuda_validation(root)


if __name__=='__main__':unittest.main()
