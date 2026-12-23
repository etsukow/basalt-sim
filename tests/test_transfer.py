import unittest

from basalt_sim.transfer import canonical,features,fit,forecast,reverse,signature


def unit(n):
    return dict(code=str(n),arch='sm_120',metrics=dict(total=n,reg=n//2,alu=n//3,
                memory=n//5,loop_fraction=1/n))


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(pair=str(n),x=features(unit(32),unit(n)),ratio=n/32)
                   for n in range(10,65,4)]
        self.model=fit(self.rows,trees=10)

    def test_symmetric_training(self):
        for a,b in [(11,40),(23,63),(21,34)]:
            x,y=unit(a),unit(b)
            for i,j in zip(features(y,x),reverse(features(x,y)),strict=True):
                self.assertAlmostEqual(i,j)
            f=forecast(self.model,x,y)
            g=forecast(self.model,y,x)
            self.assertAlmostEqual(f['ratio']*g['ratio'],1)
            self.assertLess(f['gain_pct'],0)
            self.assertGreater(g['gain_pct'],0)

    def test_reproducibility(self):
        self.assertEqual(self.model,fit(self.rows,trees=10))
        self.assertEqual(forecast(self.model,unit(16),unit(16))['gain_pct'],0)

    def test_geometry_and_arch(self):
        with self.assertRaises(ValueError):
            features(unit(16),dict(unit(16),arch='sm_89'))
        for invalid in [0,-1,1025,False]:
            with self.assertRaises(ValueError):
                features(unit(16),unit(32),dict(grid=[1,1,1],block=[invalid,1,1]))

    def test_bad_training(self):
        for rows in (self.rows[:4],self.rows+[dict(pair='x',ratio=0,x=[1])]):
            with self.assertRaises(ValueError):
                fit(rows)

    def test_parser(self):
        body='/*0010*/ LDG.E.128 R0, [R1] ;\n/*0020*/ BRA 0x10 ;'
        sig=signature(body,dict(body='1234',reg=10))
        self.assertEqual(sig['metrics']['wide'],4)
        self.assertEqual(sig['metrics']['loops'],1)
        self.assertEqual(canonical('_GLOBAL__N__a1b2_6_ops'),canonical('_GLOBAL__N__cb6_6_ops'))
