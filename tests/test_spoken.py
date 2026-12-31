import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from spoken import prepare
from typed import model
from bench_v2 import get_rows


class SpokenTest(unittest.TestCase):
    def test_exact_request(self):
        text = 'Начни с до, затем малая терция вверх затем квинту вверх'
        request = prepare(text)
        self.assertEqual(request.assumptions, ['«квинту» → «чистую квинту»'])
        if not Path('models/typed.pt').exists() or not Path('models/bert/model.safetensors').exists():
            self.skipTest('Download bert and use the v2 checkpoint for the integration test')
        p = request.parse(model())
        self.assertEqual(p['command']['intent'], 'chain')
        self.assertEqual(p['result'], {'answer': ['C', 'Eb', 'Bb']})
        self.assertEqual([text[e['start']:e['end']] for e in p['entities']],
                         ['до', 'малая терция', 'вверх', 'квинту', 'вверх'])

    def test_offsets_and_direction(self):
        text = 'Цепочка от ре — кварту вверх затем квинту вниз'
        p = prepare(text).parse(model('grammar'))
        self.assertEqual(p['result'], {'answer': ['D', 'G', 'C']})
        self.assertEqual([text[e['start']:e['end']] for e in p['entities']],
                         ['Цепочка', 'ре', 'кварту', 'вверх', 'квинту', 'вниз'])
        self.assertEqual(prepare('От ми октаву вниз').text, 'От ми чистую октаву вниз')

    def test_no_silent_fallback(self):
        for name in ('терцию', 'секунду', 'сексту', 'септиму', 'малую квинту'):
            with self.subTest(name=name):
                req = prepare('Начни с до, затем м3 вверх затем '+name+' вниз')
                self.assertEqual(req.parse(model('grammar'))['result'], {'clarify':['interval_quality']})

    def test_explicit_and_unrelated(self):
        for text in ('От до уменьшённую квинту вниз', 'чистая квинта вверх от соль',
                     'От до увеличенную кварту вверх', 'Квинта в аккорде', 'От до до соль вверх'):
            self.assertEqual(prepare(text).text, text)
            self.assertFalse(prepare(text).missing)

    def test_preserve_benchmarks(self):
        for split in ('fit','test','transfer','diagnostic','validation','school','challenge'):
            for r in get_rows(split):
                req = prepare(r['text'])
                self.assertEqual(req.text, r['text'], r['id'])
                self.assertFalse(req.missing, r['id'])
