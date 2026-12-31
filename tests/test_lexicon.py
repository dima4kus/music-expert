"""Development checks, including lexical matching without gold spans."""
import json
from pathlib import Path
import sys
import unittest

from music21 import interval, key, pitch, roman

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from build_dictionary import GROUPS
from lexicon import BASE, CARDS, INDEX, entity_type, normalize, normalize_entities, scan


class Vocabulary(unittest.TestCase):
    def test_artifacts(self):
        for name, generate in GROUPS.items():
            stored = (BASE / (name+'.jsonl')).read_text(encoding='utf-8')
            self.assertEqual(list(map(json.loads, stored.splitlines())), list(generate()))
        self.assertEqual(len(CARDS), 148)
        self.assertEqual(sum(len(list(g())) for g in GROUPS.values()), len(CARDS))
        for c in CARDS.values():
            for field in ('id','category','ru','en','aliases','value','definition','source','version'):
                self.assertTrue(c[field], c['id'])
            self.assertFalse(set(c['related']) - CARDS.keys())
            for label in [c['ru'], *c['aliases']]:
                system = ('de' if c['id']=='note:Bb' else 'en') if label=='B' else None
                item = normalize(label, entity_type(c), system)
                self.assertEqual(item['id'], c['id'], label)
        self.assertEqual({k for k,v in INDEX.items() if len(v)>1}, {'b','d','d2','d6','d7'})

    def test_triad_spelling_from_bass(self):
        for symbol, spelling in [('Б','C E G'), ('М','C E- G'), ('Ув','C E G#'), ('Ум','C E- G-')]:
            tones = spelling.split()
            for inv, figure in enumerate(('53','6','64')):
                expected = tones[inv:] + tones[:inv]
                c = CARDS[symbol+figure]
                notes = [pitch.Pitch(expected[0]+'4')]
                for code in c['intervals']:
                    notes.append(interval.Interval(code).transposePitch(notes[-1]))
                self.assertEqual([x.name for x in notes], expected)
                self.assertEqual(c['bass_factor'], inv*2+1)
                self.assertEqual(c['value']['inversion'], inv)

    def test_functions_in_both_modes(self):
        for c in CARDS.values():
            if 'degree' not in c:
                continue
            for tonic, mode in [('C','major'),('a','minor')]:
                numeral = {'T':'I','S':'IV','D':'V'}[c['id'][0]]
                if mode=='minor' and numeral!='V':
                    numeral = numeral.lower()
                rn = roman.RomanNumeral(numeral+c['id'][1:], key.Key(tonic))
                actual = [interval.Interval(a,b).name for a,b in zip(rn.pitches,rn.pitches[1:])]
                structure = CARDS[c['structure'][mode]] if 'structure' in c else c
                self.assertEqual(actual, structure['intervals'], c['id'])
                self.assertEqual(rn.scaleDegree, c['degree'])
                self.assertEqual(rn.inversion(), c['value']['inversion'])

    def test_keys_and_scales(self):
        for c in CARDS.values():
            if c['category']=='tonality':
                value = c['value']
                obj = key.Key(value['key'].replace('b','-'), value['mode'])
                self.assertEqual(obj.sharps, c['fifths'])
                parts = list(scan(c['aliases'][0]))
                self.assertEqual([p['type'] for p in parts], ['KEY','MODE'])
                self.assertEqual({**parts[0]['value'], **parts[1]['value']}, value)
        for mode, pattern in [('major','2212221'),('minor','2122122')]:
            for form in ('natural','harmonic','melodic'):
                c = CARDS[form+':'+mode]
                for direction in ('up','down'):
                    offsets = c[direction]
                    self.assertEqual((offsets[0],offsets[-1]), (0,12) if direction=='up' else (12,0))
                    expected = pattern
                    if form=='harmonic':
                        expected = '2212131' if mode=='major' else '2122131'
                    if form=='melodic' and (mode,direction) in (('minor','up'),('major','down')):
                        expected = '2122221' if mode=='minor' else '2212122'
                    steps = ''.join(str(abs(b-a)) for a,b in zip(offsets,offsets[1:]))
                    self.assertEqual(steps, expected if direction=='up' else expected[::-1])


class Normalization(unittest.TestCase):
    def test_gold(self):
        rows = list(map(json.loads, (ROOT/'data/gold-v1.jsonl').read_text(encoding='utf-8').splitlines()))
        self.assertEqual(len(rows), 38)
        self.assertEqual(sum(len(r['entities']) for r in rows), 120)
        for row in rows:
            text, spans = row['text'], row['entities']
            typed = list(normalize_entities(text, spans))
            found = list(scan(text))
            expected = [(s['start'],s['end'],s['type'].removeprefix('PROPOSED_')) for s in spans]
            self.assertEqual([(s['start'],s['end'],s['type']) for s in found], expected, text)
            self.assertEqual([s['value'] for s in found], [s['value'] for s in typed])
            for s in typed:
                self.assertEqual(text[s['start']:s['end']], s['text'])
            self.assertEqual([s['type'] for s in typed], [s['type'] for s in spans])
            cmd = row['command']
            values = [s['value'] for s in typed]
            if cmd['intent']=='list':
                for i, sub in enumerate(cmd['items']):
                    self.assertEqual({**values[0], **values[1], **values[2+i]}, {k:v for k,v in sub.items() if k!='intent'})
            elif cmd['intent']=='chain':
                self.assertEqual([values[0],values[1]], [{'intent':'chain'},{'note':cmd['note']}])
                self.assertEqual([{**a,**b} for a,b in zip(values[2::2],values[3::2])], cmd['steps'])
            elif cmd['intent'].startswith('identify'):
                self.assertEqual([v['note'] for v in values if 'note' in v], cmd['notes'])
                self.assertEqual([v['direction'] for v in values if 'direction' in v], [cmd.get('direction','up')])
            else:
                proposed = []
                for item in typed:
                    if item['type'].startswith('PROPOSED_'):
                        proposed.append(item['value']['note'])
                        continue
                    target = cmd if item['type']=='TARGET' else cmd.get('task',cmd)
                    for k,v in item['value'].items():
                        self.assertEqual(v,target['bass' if k=='note' and 'bass' in target else k], text)
                if proposed:
                    self.assertEqual(proposed[0] if len(proposed)==1 else proposed, cmd['proposed'])

    def test_aliases(self):
        for uid, labels in {
            'M6':['б6','б. 6','большой сексты','большую сексту','больших секст','M6'],
            'Б6':['Б6','Б₆','мажорного секстаккорда'],
            'm6':['м6','малой секстой'], 'М6':['М6','малый секстаккорд'],
            'd6':['ум.6','уменьшенной сексте'], 'Ум6':['Ум6','уменьшённый секстаккорд'],
            'T53':['t3','Т53','тонического трезвучия'], 'S64':['s64','IV64','субдоминантовым квартсекстаккордом'],
            'M3':['большие терции'], 'Ум53':['уменьшённых трезвучий'],
            'D6':['Д6','D6','V6'], 'D65':['D⁶₅','Д6/5','v65','d65','доминантового квинтсекстаккорда'],
            'D2':['Д2','V42','доминантсекундаккорд'],
            'degree:4':['IV','Ⅳ','4-й','четвертой ступени'],
            'inv:1':['первого обращения','1-е обращение','квинтсекстаккорд'],
            'note:F##':['fisis','фа𝄪','фа-дубль-диеза'], 'note:Ab':['as','ля бемоля','ля♭'],
            'note:B#':['his','си♯'], 'note:Abb':['ля𝄫','ля-дубль-бемоль','ases'],
            'note:C#':['до‑диез','Cis','C#'], 'note:Db':['Des','ре бемоль'],
            'note:B':['си','H','си♮'], 'key:Bb:major':['B-dur','си-бемоль мажор'],
            'harmonic:minor':['гармонического минора'], 'melodic':['мелодической','мелодичЕском'],
        }.items():
            for label in labels:
                self.assertEqual(normalize(label).get('id'),uid,label)

    def test_ambiguity(self):
        self.assertEqual(normalize('B')['clarify'], ['system'])
        self.assertEqual(normalize('B',system='de')['value'], {'note':'Bb'})
        self.assertEqual(normalize('B',system='en')['value'], {'note':'B'})
        self.assertEqual(normalize('D','NOTE')['id'], 'note:D')
        self.assertEqual(normalize('D','CHORD')['id'], 'D53')
        self.assertEqual(normalize('d6')['clarify'], ['type'])
        self.assertEqual(normalize('d6','CHORD')['id'], 'D6')
        self.assertEqual(normalize('d6','INTERVAL')['id'], 'd6')
        self.assertEqual([x.get('id') for x in scan('B B-dur H-dur')], [None,'note:Bb','major','note:B','major'])
        self.assertEqual([x['id'] for x in scan('до ре ми')], ['note:C','note:D','note:E'])
        for term in ('d1','D9','D5','K64','ч3','VIII','до###','до-диез-бемоль','случайная фраза'):
            self.assertIn('unknown',normalize(term))
        with self.assertRaises(ValueError):
            list(normalize_entities('ре', [dict(start=0,end=3,type='NOTE')]))

    def test_composed_keys(self):
        for text, tonic, mode in [('Fes-dur','Fb','major'),('ges-moll','Gb','minor'),
                                  ('ре-бемоль минор','Db','minor'),('ля♯ миноре','A#','minor')]:
            self.assertEqual(normalize(text)['value'], {'key':tonic,'mode':mode})
        self.assertEqual(normalize('B мажор')['clarify'], ['system'])
        self.assertEqual(normalize('B мажор', system='en')['value']['key'], 'B')

    def test_sequences(self):
        for text, expected in [
            ('T53 – S64 – D6 – D65 – T53 – D64 – T6 – S53 – D2 – T6',
             'T53 S64 D6 D65 T53 D64 T6 S53 D2 T6'),
            ('От ми-бемоля Б53, М53, Ув53, Ум53, Б6, М6, Б64, М64',
             'note:Eb Б53 М53 Ув53 Ум53 Б6 М6 Б64 М64'),
            ('От h выстрой цепочку м3↑ ч4↑ м6↑ б2↓ б7↓ ч5↑ б3↑ м2↓ б6↓ м7↑ ч8↓',
             'note:B chain m3 up P4 up m6 up M2 down M7 down P5 up M3 up m2 down M6 down m7 up P8 down'),
            ('ч. 5 ↑ от фа ♯', 'P5 up note:F#'),
            ('T S D T', 'T53 S53 D53 T53'),
            ('C D E', 'note:C note:D note:E'),
            ('his, fisis, Cis-dur, as-moll', 'note:B# note:F## note:C# major note:Ab minor')
        ]:
            items = list(scan(text))
            self.assertEqual([i['id'] for i in items], expected.split())
            for i in items:
                self.assertEqual(text[i['start']:i['end']],i['text'])


if __name__ == '__main__':
    unittest.main()
