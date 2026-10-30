"""Optional Matplotlib report regression using temporary, explicitly synthetic fixtures."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))

@unittest.skipUnless(importlib.util.find_spec('matplotlib'),'optional matplotlib is not installed')
class Reporting(unittest.TestCase):
    def test_preregistered_points_and_missing_capacity(self):
        from report_v2 import generate
        from experiments import matrix
        selected=[c for c in matrix() if
                  (c['suite']=='E3' and c['size']==256 and c['bx'] in (16,32)) or
                  (c['suite']=='E4' and c['size']==512 and c['training'] in (1,16) and c['algorithm'] in ('direct','sat64')) or
                  (c['suite']=='E5_density' and c['size']==256 and c['density']==.001 and c['layout']=='random')]
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)/'synthetic-unit-fixture';folder.mkdir();records=[]
            for r in range(30):
                for i,c in enumerate(selected):
                    # H1 20%, H2 30%; H2 SAT/direct ratio falls 2.0 -> 0.7.
                    value=.8 if c['suite']=='E3' and c['bx']==32 else 1.
                    if c['suite']=='E4' and c['algorithm']=='sat64':value=.7 if c['training']==16 else 2.
                    if c['suite']=='E5_density' and c['output']=='compact':value=.8
                    p=folder/f'micro-r{r:03d}-c{i:03d}.csv'
                    p.write_text('round,calls,host_ms,detection_ms\n'+f'0,100,{value},{value}\n')
                    records.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),mode='micro',configuration=c,load=100,extent=1))
            (folder/'records.json').write_text(json.dumps(records))
            plan=dict(profile='confirm',rounds=30,matrix=selected,loads=[1,4],boundary_repeats=3)
            (folder/'plan.json').write_text(json.dumps(plan))
            manifest=dict(session='synthetic-unit-fixture',gpu='synthetic unit fixture',plan_sha256='fixture',performance_valid=True)
            (folder/'manifest.json').write_text(json.dumps(manifest))
            out=Path(temp)/'report';generate(SimpleNamespace(functional=None,sessions=[folder],out=out))
            result=json.loads((out/'analysis.json').read_text());v=result['sessions'][0]['verdicts']
            self.assertAlmostEqual(v['H1']['median_reduction'],.2)
            self.assertAlmostEqual(v['H2_primary']['median_reduction'],.3)
            self.assertTrue(v['H2_primary']['ratio_decreases'])
            self.assertEqual(v['H4']['status'],'unmeasured')
            self.assertFalse(result['three_session_gate']);self.assertFalse(result['v2_complete'])
            self.assertEqual((out/'presentation.html').read_text().count('<section>'),10)
            self.assertTrue(list(out.glob('*.meta.json')))

if __name__=='__main__':unittest.main()
