import unittest
import numpy as np
from game import *
from generate_map import generate,profile
from solver import solve

class RulesTest(unittest.TestCase):
    def test_map(self):
        b,data=load_map(); self.assertEqual(ACTION_COUNT,8415); self.assertEqual(replay(b,data['solution']),170)
        self.assertEqual(profile(b,data['solution']),data['profile'])
    def test_canonical(self):
        b=np.zeros((ROWS,COLS),dtype=np.int8); b[2,2]=4; b[2,5]=6
        a=valid_actions(b); self.assertEqual(len(a),1)
        self.assertEqual(human_action(b,0,0,4,8),a[0]); nxt,r=apply(b,a[0]); self.assertEqual(r,2); self.assertFalse(nxt.any()); self.assertEqual(b.sum(),10)
    def test_mask_matches_bruteforce(self):
        b,_=load_map(); rng=np.random.default_rng(19)
        for _ in range(3):
            b[rng.random(b.shape)<.3]=0; actual=set(map(int,valid_actions(b))); expected=set()
            for r,c,y,x in RECTS:
                a=human_action(b,int(r),int(c),int(y),int(x))
                if a is not None:expected.add(a)
            self.assertEqual(actual,expected)
    def test_trap(self):
        b,data=load_map(); t=data['trap']
        for r in data['solution'][:t['witness_prefix']]:b,_=apply(b,RECT_INDEX[tuple(r)])
        self.assertTrue(canonical_mask(b)[RECT_INDEX[tuple(t['action'])]])
        b,_=apply(b,RECT_INDEX[tuple(t['action'])]); self.assertEqual(solve(b,limit=0)['status'],'UNSOLVABLE')
    def test_new_seed(self):
        b,steps=generate(101); self.assertEqual(replay(b,steps),170)

if __name__=='__main__':unittest.main()
