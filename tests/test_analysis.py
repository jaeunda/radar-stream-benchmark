"""Pure-Python contracts of v4 analysis. All fixtures are synthetic and stay in memory."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from plan import coefficient, matrix, validate_plan
from selection import choose_streams, ladder, load_cap
from trials import capacity, summarize


def row(sensor,frame,offset=0,status='completed',ready=1000000):
    at=frame*50000000+offset
    return dict(sensor_id=sensor,frame_id=frame,scheduled_ns=at,enqueued_ns=at+1000,dequeued_ns=at+2000,host_ready_ns=at+ready,status=status)


class Analysis(unittest.TestCase):
    def test_coefficient_matches_operating_point(self):
        self.assertEqual(coefficient(1e-4,4),283684733)
    def test_drops_enter_the_denominator(self):
        rows=[row(0,i) for i in range(100)];rows[0]['status']='dropped';rows[1]['status']='failed'
        s=summarize(rows);self.assertEqual(s['miss_rate'],.02);self.assertFalse(s['passed'])
    def test_omitted_cohort_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'incomplete'): summarize([row(0,0)],sensors=2,duration_s=.05)
    def test_burst_grid(self):
        s=summarize([row(0,0),row(1,0)],sensors=2,duration_s=.05,burst=True);self.assertEqual(s['scheduled'],2)
    def test_capacity_states(self):
        t=[dict(load=8,passed=True)]*3
        self.assertEqual(capacity(t,8)['status'],'lower_bound')
        self.assertEqual(capacity(t,16)['status'],'adjacent_boundary_unconfirmed')
        self.assertEqual(capacity(t[:1],8)['status'],'no_confirmed_pass')
        t+=[dict(load=9,passed=False)]*3
        self.assertEqual(capacity(t,16)['status'],'maximum_tested_pass')
        self.assertTrue(capacity(t+[dict(load=4,passed=False)],16)['nonmonotonic'])
    def test_matrix_covers_design(self):
        jobs=matrix()
        self.assertEqual(len([j for j in jobs if j['suite']=='E4']),48)
        self.assertEqual(len([j for j in jobs if j['suite']=='E5_density']),84)
        self.assertEqual(len({j['id'] for j in jobs}),len(jobs))
        self.assertTrue(all(j['bx']*j['by']==256 for j in jobs if j['suite']=='E3'))
    def test_stream_choice_needs_strict_gain(self):
        c=lambda v:dict(status='maximum_tested_pass',value=v)
        self.assertEqual(choose_streams(dict(S1=c(10),S2=c(10),S4=c(10)))[0],1)
        self.assertEqual(choose_streams(dict(S1=c(10),S2=c(14),S4=c(14)))[0],2)
        self.assertEqual(choose_streams(dict(S1=c(10),S2=c(14),S4=c(20)))[0],4)
    def test_ladder_and_cap(self):
        self.assertEqual(load_cap([40,70],[1,2,4,8,16,32,64,128,256,512,1024]),256)
        self.assertEqual(ladder(40,256),[1,4,20,30,40,50,60,80])
    def test_unfrozen_confirmation_rejected(self):
        plan=dict(profile='confirm',seed=1,pfa=1e-4,rounds=30,calls_min=1,bank_frames={},duration_s=60,warmup_s=3,boundary_repeats=3,loads=[1,4])
        with self.assertRaisesRegex(ValueError,'frozen'): validate_plan(plan)
if __name__=='__main__': unittest.main()
