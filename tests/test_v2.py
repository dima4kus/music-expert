"""Contract checks and regression tests independent of model score thresholds."""
import unittest,sys,json,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('src','scripts','tests')]
from audit_v2 import check,DATA,get_rows
from typed import model,view
from score_v2 import read,exact
from music_solver import solve


class BenchmarkTest(unittest.TestCase):
    def test_audit(self):
        stats,manifest=check()
        self.assertEqual(stats,json.loads((DATA/'audit.json').read_text()))
        self.assertEqual(len(manifest),1372)
        self.assertEqual(len(stats['challenge']['actions']),10)
        self.assertEqual(set(stats['challenge']['actions'].values()),{20})
        self.assertEqual(stats['school']['n'],73)

    def test_provenance(self):
        schools=get_rows('school')
        self.assertEqual(Counter(r['exposure'] for r in schools),{'preview':10,'fresh':63})
        self.assertEqual({r['rights'] for r in schools},{'local_review'})
        for r in schools:
            self.assertTrue(r['source_ref'])
            self.assertIn(r['source'],{'nn','ilim','volga','odin','irk'})

    def test_contrasts(self):
        checks=[r for r in get_rows('challenge') if r['command']['intent']=='check_answer']
        self.assertEqual(Counter(r['result']['answer'] for r in checks),{True:10,False:10})
        self.assertTrue(all(any(x['type']=='PROPOSED_NOTE' for x in r['entities']) for r in checks))
        for r in checks:
            text,mapping=view(r['text'])
            self.assertNotIn('PROPOSED',text)
            self.assertTrue(all(x[2]['type']!='PROPOSED_NOTE' for x in mapping))

    def test_grammar(self):
        f=model('grammar')
        c=f('Построй D7 и его обращения в ре мажоре')['command']
        self.assertEqual([x['inversion'] for x in c['items']],[0,1,2,3])
        c=f('Запиши гамму фа минор трех видов')['command']
        self.assertEqual([x['direction'] for x in c['items']],['up','up','up','down'])
        self.assertEqual(f('Построй м3 от до')['result'],{'clarify':['direction']})

    def test_execution(self):
        for split in ('school','challenge'):
            for method in ('candidate','typed','grammar','rules','hybrid','svm','main'):
                for r,p in read(split,method):
                    self.assertTrue(exact(solve(p['command']),p['result']))
                    self.assertEqual(r['id'],p['id'])
