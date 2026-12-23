"""Synthetic SM120a code and paired timing tests."""
import unittest
from basalt_sim.ops import analyze, estimate, extract, project, workload


class OpsTest(unittest.TestCase):
    def setUp(self):
        self.features = dict(regs=32,static=150,loads=16,stores=2,math=10,branches=4,
                             loops=2,streaming=0,shuffles=10,barriers=6)
        self.base = dict(family="mtp_concat",contract="c",nvcc="v",sass="base",features=self.features)
        self.new = dict(self.base,sass="new",features=dict(self.features,math=15))
        self.model = dict(kind="sm120a-ops-v1",gpu="test",reference=self.base,reference_us=[2.]*4,
                          samples=[dict(sass=str(i),delta_us=[i*.1]*4,features=dict(self.features,math=10+10*i))
                                   for i in range(3)])

    def test_interpolation(self):
        self.assertEqual(estimate(self.model,self.base)[:2],("identical_sass",[0.]*4))
        self.assertEqual(estimate(self.model,dict(self.new,sass="1"))[:2],("measured_sass",[.1]*4))
        method,times,_=estimate(self.model,self.new)
        self.assertEqual(method,"estimated_sass")
        self.assertAlmostEqual(times[0],.05)
        for obj in [dict(self.new,nvcc='other'),dict(self.new,contract='other'),
                    dict(self.new,features=dict(self.features,regs=90))]:
            with self.assertRaises(ValueError):
                estimate(self.model,obj)

    def test_projection(self):
        hw=dict(version=1,devices=dict(cpu={},side={},main=dict(rate=2),link=dict(gb_s=10)))
        g=dict(draft=0,verify=2000000,layers=[[[0]*7] for _ in range(28)],tokens=10,windows=1)
        trace=dict(version=2,cases=dict(example=g),scale=1,clipped=0,samples=1,
                   reference_gb_s=10,resident_mib={},description="test")
        with self.assertRaisesRegex(ValueError,"refit"):
            workload(hw,trace)
        g["ops_counts"]=dict(mtp_concat=[2,2,0,0])
        r=project(workload(hw,trace),self.model,self.new)
        self.assertAlmostEqual(r["reference_kernel_us_per_token"],.4)
        self.assertAlmostEqual(r["projected_kernel_us_per_token"],.41)
        self.assertAlmostEqual(r["projected_tok_s"],10/.0010001)
        self.assertLess(r["gain_pct"],0)
        g["ops_counts"]["mtp_concat"]=[0]*4
        with self.assertRaisesRegex(ValueError,"absent"):
            project(workload(hw,trace),self.model,self.new)

    def test_contract(self):
        source="""__device__ __forceinline__ float warp_sum(float x){return x;}
__device__ __forceinline__ float softplusf(float x){return x;}
__global__ void mtp_concat_kernel(float *x,int width) {
    for (int i=threadIdx.x;i<width;i+=kThreads) x[i]*=1.f;
    for (int i=threadIdx.x;i<width;i+=kThreads) x[i]+=0.f;
}
"""
        a,_=extract(source,"mtp_concat")
        self.assertEqual(a,extract(source.replace("1.f","2.f"),"mtp_concat")[0])
        self.assertNotEqual(a,extract(source+"void launch();","mtp_concat")[0])
        for bad in (source.replace("i<width","i<=width"),source.replace("x[i]","return x[i]")):
            with self.assertRaises(ValueError):
                extract(bad,"mtp_concat")

    def test_sass(self):
        code="Function : mtp_concat_kernel\n"+"".join(
            f"/*{16*i:04x}*/ {op} ; /* 0x{i:016x} */ /* 0x0000000000000000 */\n"
            for i,op in enumerate(("LDG.E","FMUL","STG.E","BRA 0x0","EXIT","FADD")))
        info=analyze(code,"Used 32 registers","mtp_concat")
        self.assertEqual(info["features"]["math"],1)
        self.assertEqual(info["features"]["loops"],1)
        with self.assertRaises(ValueError):
            analyze(code,"Used 32 registers 4 bytes spill stores","mtp_concat")
