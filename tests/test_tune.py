from itertools import product
from pathlib import Path
import tempfile
import unittest

from basalt_sim.search import cpu_choice
from basalt_sim.tune import critical_axis, search, top_k
from basalt_sim.tape import HEADER,STEP,ROUTE,read_tape,replay_tape
from basalt_sim.batch import rank_batch
from basalt_sim.frozen import frozen_profile
from basalt_sim.tune import profile
import json


class TapeTest(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file=Path(tmp.name)/'tape'
        self.step=STEP.pack(6,1,0,1,0,17,0,0,0,101,0,0,0)
        self.routes=b''.join(ROUTE.pack(i,1,*range(40),*([.1]*40)) for i in range(28))
        self.raw=HEADER.pack(1,28)+self.step+self.routes
        self.file.write_bytes(self.raw)

    def test_roundtrip(self):
        meta=replay_tape(self.file)
        self.assertEqual(meta['references'],280)
        record=read_tape(self.file,meta['sha256'])['steps'][0]
        self.assertEqual(record['input'],[17])
        self.assertEqual(record['output'],[101])
        self.assertEqual(record['routes'][-1]['experts'],list(range(10)))

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            read_tape(self.file,'bad')
        for bad in (self.raw[:-1],self.raw+b'X',HEADER.pack(1,28)+self.step+self.routes[::-1],
                    HEADER.pack(2,56)+self.step*2+self.routes*2):
            self.file.write_bytes(bad)
            with self.assertRaises(ValueError):
                read_tape(self.file)

    def test_phase_boundary(self):
        second=STEP.pack(9,1,0,1,0,72,0,0,0,43,0,0,0)
        self.file.write_bytes(HEADER.pack(2,112)+self.step+second+self.routes*4)
        meta=replay_tape(self.file)
        self.assertEqual((meta["forced_reads"],meta["events"]),(2,112))
        with self.assertRaisesRegex(ValueError,"token count"):
            frozen_profile(None,None,None,None,self.file,[dict(signature=meta["sha256"],jetons=3)])
        self.file.write_bytes(HEADER.pack(2,56)+self.step+second+self.routes*2)
        with self.assertRaisesRegex(ValueError,"route order"):
            read_tape(self.file)

    def test_anchor(self):
        second=STEP.pack(7,1,0,1,0,72,0,0,0,43,0,0,0)
        self.file.write_bytes(HEADER.pack(2,56)+self.step+second+self.routes*2)
        with self.assertRaisesRegex(ValueError,"anchor"):
            read_tape(self.file)


class TuneTest(unittest.TestCase):
    def test_portable_example(self):
        from examples.tuning import demo
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'profile'
            demo(root)
            def read(name):
                return json.loads((root/(name+'.json')).read_bytes())
            base=(root,read("metadata"),read("hardware"),read("settings"))
            a=search(profile(*base),read("bank"))
            b=search(frozen_profile(*base,root/"tape.bin",read("record")),read("bank"))
            self.assertEqual(a["combinations"],32)
            self.assertEqual(a["screened"]["variants"]["down128"],"ref")
            self.assertAlmostEqual(a["screened"]["tok_s"],b["screened"]["tok_s"])
            self.assertEqual(b["tape"]["dots"],28)

    def test_heap(self):
        axes=[[(3,'a'),(1,'b')],[(-1,'x'),(0,'y'),(-2,'z')],[(2,'i'),(3,'j')]]
        full=sorted(sum(x[0] for x in part) for part in product(*axes))
        self.assertEqual([x[0] for x in top_k(axes,7)],full[:7])
        self.assertEqual(len(list(top_k(axes,20))),len(full))

    def test_cpu_choice(self):
        base="case 1:zen::down128<3,false>(w,x,y,lo);"
        self.assertEqual(cpu_choice(base,base.replace("3,false","8, true")),"p8e1")
        with self.assertRaises(ValueError):
            cpu_choice(base,base+" changed")

    def test_joint(self):
        # Four events cover hidden, exposed, no projection and negative slack.
        events=[(36352,500,40,100,200,1,0),(36352,100,10,200,100,0,1),
                (0,25,30,40,0,1,1),(36352,200,0,0,200,0,0)]
        p=dict(fixed=2000,events=events,rate=dict(main=1,cpu=1),scale=.9,
               workers=1,cache={},tokens=2,counts={})
        def opt(t,c=None):
            return dict(train=t,check=c or t)
        bank=dict(dot=dict(base="base",widths=[2,4],options=dict(base=opt([1,1]),fast=opt([.5,.7]))),
                  down128=dict(base="base",widths=[400,401],options=dict(base=opt([0,0]),
                                      fast=opt([-.01,-.02],[.01,.02]))))
        for f in ("latent_combine","mtp_concat","embed_streams"):
            bank[f]=dict(base="base",widths=[1,2,3,4],options=dict(base=opt([0]*4)))
            p["counts"][f]=[1]*4
        for ns,(dot,cpu) in critical_axis(p,bank,"train",40):
            ratio=bank["dot"]["options"][dot]["train"][0]
            hot,cold=bank["down128"]["options"][cpu]["train"]
            expected=2000+sum(max(a,b+x*ratio+max(0,t+1000*(h*hot+c*cold)))
                                 for size,a,b,t,x,h,c in events)
            self.assertAlmostEqual(ns,expected*.9)
        out=search(p,bank)
        self.assertEqual(out['combinations'],4)
        self.assertEqual(out['top'][0]['variants']['down128'],'fast')
        self.assertEqual(out['screened']['variants']['down128'],'base')
        self.assertEqual(out['screened']['variants']['dot'],'fast')
        bank["dot"]["options"]["extra-a"]=opt([.1,.2])
        ranked=rank_batch(p,bank,[dict(split=False)],5,40)
        self.assertIsNone(ranked["top"][0]["check_gain_pct"])
        self.assertEqual(ranked["screened"],out["screened"])
        bank["dot"]["widths"][-1]=10**9
        with self.assertRaisesRegex(ValueError,"pair count"):
            search(p,bank)
