import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from functional import sums, interval
from summarize_trials import summarize,capacity
from experiments import validate_plan, matrix
from pilot_selection import next_boundary_load

class Experiments(unittest.TestCase):
    def test_continuous_sums_against_direct(self):
        p=[float((i*17)%101) for i in range(65*97)]
        for r in (2,3,6,10,18):
            actual=sums(p,65,97,r)
            for y,x in ((r,r),(32,48),(64-r,96-r)):
                expected=sum(p[yy*97+xx] for yy in range(y-r,y+r+1) for xx in range(x-r,x+r+1))
                self.assertEqual(actual[y*97+x],expected)
    def test_drop_in_denominator(self):
        rows=[dict(sensor_id=0,frame_id=i,scheduled_ns=i*50000000,enqueued_ns=i*50000000+1000,
                   dequeued_ns=i*50000000+2000,host_ready_ns=i*50000000+1000000,status='completed') for i in range(100)]
        rows[0]['status']='dropped';rows[1]['status']='failed'
        result=summarize(rows)
        self.assertEqual(result['miss_rate'],.02)
        self.assertEqual(result['p95_ms'],1)
        self.assertFalse(result['passed'])
    def test_omitted_cohort_is_rejected(self):
        rows=[dict(sensor_id=0,frame_id=0,scheduled_ns=0,enqueued_ns=100,
                   dequeued_ns=200,host_ready_ns=1000000,status='completed')]
        with self.assertRaisesRegex(ValueError,'incomplete'):
            summarize(rows,sensors=2,duration_s=.05)
    def test_capacity_bounds_and_repeats(self):
        t=[dict(load=8,passed=True)]*3
        self.assertEqual(capacity(t,8)['status'],'lower_bound')
        self.assertEqual(capacity(t,16)['status'],'adjacent_boundary_unconfirmed')
        self.assertEqual(capacity(t[:1],8)['status'],'no_confirmed_pass')
        t += [dict(load=9,passed=False)]*3
        self.assertEqual(capacity(t,16)['status'],'maximum_tested_pass')
    def test_frame_bootstrap_constant(self):
        self.assertEqual(interval([.25]*10),[.25,.25])
    def test_matrix_and_boundary_refinement(self):
        configs=matrix()
        self.assertEqual(len([c for c in configs if c['suite']=='E4']),48)
        self.assertEqual(len([c for c in configs if c['suite']=='E5_density']),84)
        t=[dict(load=4,passed=True),dict(load=8,passed=False)]
        self.assertEqual(next_boundary_load(t,8),6)
        t += [dict(load=6,passed=False),dict(load=5,passed=False)]
        self.assertIsNone(next_boundary_load(t,8))
    def test_unfrozen_confirmation_rejected(self):
        import math
        coefficients={str(t):math.floor(math.expm1(-math.log(1e-4)/((2*(2+t)+1)**2-25))*2**32+.5) for t in (1,4,8,16)}
        with self.assertRaisesRegex(ValueError,'frozen'):
            validate_plan(dict(profile='confirm',rounds=30,calls=100,bank_frames=16,loads=[1,4],coefficients=coefficients))

if __name__=='__main__': unittest.main()
