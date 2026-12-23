from pathlib import Path
import tempfile
import unittest
from basalt_sim.catalog import definitions, sources
from basalt_sim.machine import describe, occupancy, compare, select

ASM="""
    /*0000*/   LDG.E R4, [R0] ;
    /*0010*/   FFMA R4, R4, R3, R2 ;
    /*0020*/   @P1 BRA 0x10 ;
    /*0030*/   STG.E [R0], R4 ;
    /*0040*/   EXIT ;
    /*0050*/   NOP ;
"""
DEVICE=dict(threads_per_sm=1536,registers_per_sm=65536,shared_per_sm=102400,
            blocks_per_sm=16,sms=8,clock_ghz=2,warp_issue_per_cycle=4,gb_s=128,launch_us=1)
LAUNCH=dict(threads=256,blocks=8,bytes=128000)
GRAPH=dict(tag='test',hardware=dict(version=1,devices=dict(main={})),
           trace=dict(version=1,cases=dict(case=dict(windows=1,tokens=1,
                 ops=[dict(id='x',tag='test',device='main',us=4)]))))


class MachineTest(unittest.TestCase):
    def setUp(self):
        self.a=dict(arch='sm_120a',symbol='f',code='c',binary='x',reg=64,shared=2048,**describe(ASM,True))
        self.b=dict(self.a,symbol='g',code='d',binary='y')

    def test_discovery(self):
        s="""// __global__ void not_real(){}
        /* __global__ void ignored() {} */
        __global__ void foo();
        __global__ __launch_bounds__(F(2, G(1))) void __cluster_dims__(1,1,1) foo(int x) {}
        __global__ void bar();
        """
        self.assertEqual(list(definitions(s)),[dict(name="foo",line=4)])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'x.cuh').write_text('#include "y.h"\n'+s)
            (root/'y.h').write_text('#include "x.cuh"')
            (root/'a.cu').write_text('#include "y.h"')
            self.assertEqual(sources(root)['definitions'][0]['units'],['a.cu'])

    def test_symbols(self):
        entries={'k1':dict(name='foo',label='foo<int>()'),'k2':dict(name='foo',label='foo<long>()')}
        self.assertEqual(select(entries,'foo<int>()'),'k1')
        with self.assertRaises(ValueError):select(entries,'foo')

    def test_instruction_counts(self):
        self.assertEqual(self.a['instructions'],5)
        self.assertEqual(self.a['back_edges'],[[16,32]])
        r=describe(ASM,True,{'0':1,'16':5,'32':5,'48':1,'64':1})
        self.assertEqual(r['instructions'],13)
        self.assertEqual(r['classes']['memory'],2)
        with self.assertRaises(ValueError):describe(ASM,True,{'8':1})
        native=describe("  10: vmovups (%rax),%ymm2\n  14: jne 10 <loop>\n",False)
        self.assertEqual(native['back_edges'],[[16,20]])

    def test_occupancy(self):
        self.assertEqual(occupancy(self.a,DEVICE,LAUNCH)['blocks_per_sm'],4)
        self.assertEqual(occupancy(self.a,DEVICE,dict(LAUNCH,dynamic_shared=50000))['blocks_per_sm'],1)
        with self.assertRaises(ValueError):occupancy(self.a,DEVICE,dict(LAUNCH,threads=2048))

    def test_scenario(self):
        scenario=dict(device=DEVICE,reference=LAUNCH,candidate=dict(LAUNCH,bytes=64000))
        result=compare(self.a,self.b,scenario)
        self.assertEqual(result['method'],'static_scenario')
        self.assertAlmostEqual(result['reference_cost']['us'],2)
        with self.assertRaisesRegex(ValueError,'graph projection'):
            compare(self.a,self.b,dict(scenario,graph=GRAPH))
        with self.assertRaises(ValueError):compare(self.a,dict(self.b,arch="sm_89"))
        scenario.update(reference=dict(LAUNCH,code='c'),candidate=dict(LAUNCH,code='d'),graph=GRAPH)
        a,b=[dict(x,counts='profile') for x in (self.a,self.b)]
        self.assertAlmostEqual(compare(a,b,scenario)['projection']['gain_pct'],0)
        with self.assertRaisesRegex(ValueError,'different machine code'):
            compare(a,dict(b,code='e'),scenario)

    def test_timing(self):
        scenario=dict(reference=dict(binary='x',symbol='f',samples_us=[5,4,3]),
                      candidate=dict(binary='y',symbol='g',samples_us=[1,2,3]),graph=GRAPH)
        result=compare(self.a,self.b,scenario)
        self.assertEqual(result['factor'],2)
        self.assertAlmostEqual(result['projection']['gain_pct'],100)
        scenario['candidate']['binary']='z'
        with self.assertRaises(ValueError):compare(self.a,self.b,scenario)
        with self.assertRaises(ValueError):compare(self.a,self.b,dict(scenario,candidate=LAUNCH))
