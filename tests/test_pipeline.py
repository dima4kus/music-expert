import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pipeline import predictor
from corpus import rows
from score import exact,score

class TestPipeline(unittest.TestCase):
    def test_examples(self):
        parse=predictor('rules')
        self.assertEqual(parse('Построй D65 в ля миноре')['result'],{'answer':['G#','B','D','E']})
        self.assertEqual(parse('Построй м3 от до')['result'],{'clarify':['direction']})
        self.assertEqual(parse('От звука ля выпиши интервалы — вверх ч4, ч8, вниз ч4.')['result'],
                         {'answer':[['A','D'],['A','A'],['A','E']]})
        self.assertEqual(parse('Начало до, дальше цепочка — ч4↓ б2↑ м3↑')['result'],
                         {'answer':['C','G','A','C']})

    def test_metric(self):
        self.assertFalse(exact({'answer':True},{'answer':1}))
        self.assertFalse(exact(['C','E'],['E','C']))
        r=rows('validation')[0]
        p=dict(r,ms=1,cold=0,rss=0,platform='Darwin')
        a=score('unit','rules',[(r,p)])
        for k in ['slot','command','answer','intent','macro']:self.assertEqual(a[k],100)
        b=score('unit','rules',[(r,dict(p,entities=[],command={},result=None))])
        for k in ['slot','command','answer','intent','macro']:self.assertEqual(b[k],0)

    def test_groups(self):
        for k in ['template','parent_id','text','family_id']:
            self.assertTrue({r[k] for r in rows('fit')}.isdisjoint(r[k] for r in rows('transfer')))
