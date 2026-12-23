"""Synthetic tests for offline CUDA comparison and per-event projection."""
import unittest

from basalt_sim.cuda import characterize, contract
from basalt_sim.kernel import compare, expand, predict


class CudaTest(unittest.TestCase):
    def test_contract(self):
        src = """#include "ada_up.cuh"
        #include <cuda_fp16.h>
        __device__ int helper(){return 1;}
        __global__ void dot(const uint8_t* weights,const Request* req,float* y,int lines){
            for(int p=0;p<blocks/2;++p){}
            for(int offset=8;offset;offset>>=1){}
        }
        void pack(){}
        void project(){dot<<<dim3(lines/8,count),128,0,stream>>>(weights,req,result,lines);}
        """
        self.assertEqual(contract(src), contract(src.replace("weights,", "weights,  ")))
        self.assertEqual(contract(src), contract(src.replace("return 1", "return 2")))
        for old, new in (("128","64"), ("blocks/2","blocks"), ("float* y","int* y"),
                         ("#include", "#define X 3\n#include")):
            with self.assertRaises(ValueError):
                contract(src.replace(old,new))

    def test_expand_loop(self):
        stats = "Compiling entry function 'x3dotE' Used 28 registers"
        ops = ["LDG.E.EF", "IDP.4A", "BRA 0x0"] + ["SHFL"]*4 + ["STG", "EXIT"]
        code = "Function : x3dotE\n" + "".join(
            f"/*{16*i:04x}*/ {op} ; /* 0x{i:016x} */ /* 0x0000000000000000 */\n"
            for i,op in enumerate(ops))
        info = characterize(code, stats)
        self.assertEqual(info["unsupported"], [])
        self.assertEqual(info["features"]["instructions"], 42)
        self.assertEqual(info["features"]["streaming"], 12)
        self.assertTrue(characterize(code, stats+" 4 bytes spill stores")["unsupported"])
        self.assertTrue(characterize(code.replace("BRA 0x0","BRA 0x50"), stats)["unsupported"])
        with self.assertRaises(ValueError):
            characterize(code, "unknown compiler output")


class KernelTest(unittest.TestCase):
    def setUp(self):
        f = dict(instructions=320, static=320, regs=40, math=28, reduction=4, loads=50,
                 branches=1, strong=0, streaming=0, unroll=12)
        self.base = dict(header="h", contract="c", nvcc="v", sass="base", unsupported=[], features=f)
        self.candidate = dict(self.base,sass="new")
        samples = [dict(sass=str(i),features=dict(f,regs=40+i),ratios=[1.,1.]) for i in range(3)]
        samples.append(dict(sass="fast",features=dict(f,regs=28),ratios=[.5,.75]))
        self.model = dict(kind="sm89-mxfp4-up-v1", reference=self.base, pairs=[2,4], gpu="example",
                          validation_error=.05, samples=samples)
        self.hw = dict(version=1,devices=dict(main={},cpu={},side={},link=dict(gb_s=10)))
        self.call = [5000,10000,0,10000,0,0,3584+2*16384]
        case = dict(tokens=1,windows=1,verify=0,draft=0,layers=[[self.call] for _ in range(28)])
        self.trace = dict(version=2,cases=dict(demo=case),scale=1,clipped=0,samples=1,
                          reference_gb_s=10,resident_mib={},description="test")

    def test_predict(self):
        self.assertEqual(predict(self.model,self.base)[:2], ("identical_sass",[1,1]))
        self.assertEqual(predict(self.model,dict(self.base,sass="fast"))[:2], ("measured_sass",[.5,.75]))
        self.assertEqual(predict(self.model,self.candidate)[0], "estimated_sass")
        self.assertEqual(expand([2,4],[.5,.75])[3584+3*16384], .625)

    def test_reject(self):
        for changes in (dict(nvcc="other"),dict(header="other"),dict(contract="other"),
                        dict(unsupported=["BAR"]),dict(features=dict(self.base["features"],regs=128))):
            with self.assertRaises(ValueError):
                predict(self.model, dict(self.candidate,**changes))
        with self.assertRaises(ValueError):
            predict(dict(self.model,pairs=[2,41]),self.candidate)
        self.call[-1] += 1
        with self.assertRaisesRegex(ValueError,"payload"):
            compare(self.hw,self.trace,self.model,self.base,self.candidate)

    def test_overlap(self):
        fast = dict(self.base,sass="fast")
        result = compare(self.hw,self.trace,self.model,self.base,fast)
        self.assertAlmostEqual(result["kernel_time_change_pct"], -50)
        self.assertAlmostEqual(result["projected_kernel_us_per_token"], 140)
        self.assertAlmostEqual(result["gain_pct"], 100)
        self.call[:2] = [12000,12000]
        result = compare(self.hw,self.trace,self.model,self.base,fast)
        self.assertAlmostEqual(result["gain_pct"], 0)

    def test_uncertain(self):
        r = compare(self.hw,self.trace,self.model,self.base,self.candidate)
        lo,hi = r["sensitivity_tok_s"]
        self.assertLess(lo,r["reference_tok_s"])
        self.assertGreater(hi,r["reference_tok_s"])
        self.assertTrue(r["sensitivity_includes_baseline"])
