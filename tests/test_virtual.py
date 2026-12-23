import unittest

from basalt_sim.virtual import runtime_profile, decode_report


class VirtualTests(unittest.TestCase):
    def setUp(self):
        self.memory = dict(cpu=8,main=32,side=16)
        self.devices = {k:dict(capacity_mib=n+1,rate=1) for k,n in self.memory.items()}
        self.devices['link'] = dict(gb_s=10)
        self.profile = dict(version=1,devices=self.devices)

    def test_headroom(self):
        self.assertEqual(runtime_profile(self.profile,self.memory)['free_mib'],dict(cpu=1,main=1,side=1))
        self.devices['main']['capacity_mib'] = 31
        with self.assertRaises(ValueError):
            runtime_profile(self.profile,self.memory)

    def test_bad_rate(self):
        for v in [float('nan'),0,-5,True,1e100]:
            self.devices['side']['rate'] = v
            with self.assertRaises(ValueError):
                runtime_profile(self.profile,self.memory)

    def test_unhandled_hardware(self):
        self.devices['link']['rate'] = 3
        with self.assertRaises(ValueError):
            runtime_profile(self.profile,self.memory)

    def test_decode(self):
        result = dict(finish='length',windows=3,generated=6,decode_ms=50)
        report = dict(windows=3,layers=84,launches=dict(embed_streams=3))
        self.assertEqual(decode_report(result,report)['estimated_decode_tps'],100)
        report['layers'] -= 1
        with self.assertRaises(ValueError):
            decode_report(result,report)
