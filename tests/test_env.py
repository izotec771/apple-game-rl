import unittest
try:
    import gymnasium
except ImportError:
    gymnasium=None

@unittest.skipUnless(gymnasium is not None,'Gymnasium not installed')
class EnvTest(unittest.TestCase):
    def test_witness(self):
        from env import AppleEnv
        from game import load_map,RECT_INDEX
        e=AppleEnv(); o,_=e.reset(); self.assertTrue(e.observation_space.contains(o)); total=0
        _,data=load_map()
        for i,r in enumerate(data['solution']):
            a=RECT_INDEX[tuple(r)]; self.assertTrue(e.action_masks()[a]); o,reward,done,trunc,info=e.step(a); total+=reward
            self.assertEqual(done,i==len(data['solution'])-1); self.assertFalse(trunc)
        self.assertEqual(total,170); self.assertTrue(info['cleared']); e.close()
