"""Development checks for v1. Expected spellings are independent of music21."""
import json
from itertools import product
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.lexicon import CARDS, normalize, scan
from src.music_solver import solve


# Independent reference: diatonic letter displacement and chromatic distance.
LETTERS = 'CDEFGAB'
NATURAL = [0, 2, 4, 5, 7, 9, 11]
TONES = [n + sign for n in LETTERS for sign in ('bb', 'b', '', '#', '##')]
SHAPES = {'major': (0, 4, 7), 'minor': (0, 3, 7), 'diminished': (0, 3, 6),
          'augmented': (0, 4, 8), 'dominant_seventh': (0, 4, 7, 10)}
KEYS = [c['value'] for c in CARDS.values() if c['category'] == 'tonality']


def spell(note, letters, semitones):
    start = LETTERS.index(note[0])
    octaves, end = divmod(start + letters, 7)
    alteration = (NATURAL[start] + note.count('#') - note.count('b')
                  + semitones - 12 * octaves - NATURAL[end])
    if abs(alteration) > 2:
        return None
    return LETTERS[end] + '#' * alteration + 'b' * -alteration


def voicing(name, inversion, note, from_bass=False):
    shape = SHAPES[name]
    anchor = inversion if from_bass else 0
    notes = [spell(note, 2 * (i - anchor), width - shape[anchor])
             for i, width in enumerate(shape)]
    return notes[inversion:] + notes[:inversion]


class Solver(unittest.TestCase):
    def answer(self, expected, **command):
        self.assertEqual(solve(command), {'answer': expected}, command)

    def clarify(self, *fields, **command):
        self.assertEqual(sorted(solve(command)['clarify']), sorted(fields), command)

    def test_gold(self):
        rows = (ROOT / 'data/gold-v1.jsonl').read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(rows), 38)
        for row in map(json.loads, rows):
            with self.subTest(id=row['id']):
                self.assertEqual(solve(row['command']), row['result'])
                self.assertEqual(row, json.loads(rows[row['id'] - 1]))

    def test_intervals(self):
        # Semitones by quality, from unison through octave.
        codes = [('P1 A1', 0), ('d2 m2 M2 A2', 0), ('d3 m3 M3 A3', 2),
                 ('d4 P4 A4', 4), ('d5 P5 A5', 6), ('d6 m6 M6 A6', 7),
                 ('d7 m7 M7 A7', 9), ('d8 P8 A8', 11)]
        for group, first in codes:
            for width, code in enumerate(group.split(), first):
                steps = int(code[1])
                for note, sign in product(TONES, (1, -1)):
                    direction = 'up' if sign == 1 else 'down'
                    end = spell(note, sign * (steps - 1), sign * width)
                    cmd = dict(intent='build_interval', note=note, interval=code, direction=direction)
                    if end is None:
                        self.clarify('interval', **cmd)
                        continue
                    self.answer([note, end], **cmd)
                    extra = {'steps': steps} if steps in (1, 8) else {}
                    self.answer(code, intent='identify_interval', notes=[note, end],
                                direction=direction, **extra)

    def test_chords(self):
        for name, shape in SHAPES.items():
            for inv, note, field in product(range(len(shape)), TONES, ('root', 'bass')):
                expected = voicing(name, inv, note, field == 'bass')
                structure = dict(chord=name, inversion=inv)
                task = dict(intent='build_chord', **structure, **{field: note})
                if None in expected:
                    self.clarify(field, **task)
                    continue
                self.answer(expected, **task)
                self.answer(structure, intent='identify_chord', notes=expected)
                for target, value in [('bass', expected[0]), ('root', expected[-inv])]:
                    self.answer(True, intent='check_answer', target=target, task=task, proposed=value)

    def test_functions(self):
        # Relative to the tonic. In minor V and V7 still contain the leading tone.
        functions = {'T': (0, 0), 'S': (3, 5), 'D': (4, 7), 'dominant_seventh': (4, 7)}
        for key in KEYS:
            for name, (step, width) in functions.items():
                root = spell(key['key'], step, width)
                kind = key['mode'] if name in ('T', 'S') else 'major' if name == 'D' else name
                for inv in range(len(SHAPES[kind])):
                    self.answer(voicing(kind, inv, root), intent='build_chord',
                                chord=name, inversion=inv, **key)

    def test_scales_and_degrees(self):
        for key, form in product(KEYS, ('natural', 'harmonic', 'melodic')):
            task = dict(intent='build_scale', form=form, **key)
            scales = []
            for direction in ('up', 'down'):
                major = key['mode'] == 'major'
                pitches = NATURAL[:] if major else [0, 2, 3, 5, 7, 8, 10]
                if form == 'harmonic':
                    if major:
                        pitches[5] -= 1
                    else:
                        pitches[6] += 1
                if form == 'melodic' and major == (direction == 'down'):
                    pitches[5:7] = [8, 10] if major else [9, 11]
                notes = [spell(key['key'], i, s) for i, s in enumerate(pitches)]
                for i, note in enumerate(notes, 1):
                    self.answer(note, intent='degree', degree=i, direction=direction, form=form, **key)
                notes.append(key['key'])
                if direction == 'down':
                    notes.reverse()
                scales.append(notes)
                self.answer(notes, direction=direction, **task)
            self.answer(scales if form == 'melodic' else scales[0], **task)

    def test_dictionary_conversion(self):
        for n in TONES:
            for system in ('ru', 'de'):
                word = solve(dict(intent='convert', note=n, to=system))['answer']
                self.assertEqual(normalize(word, 'NOTE', system='de')['value'], {'note': n})
                for mode in ('major', 'minor'):
                    key = dict(key=n, mode=mode)
                    text = solve(dict(intent='convert', to=system, **key))['answer']
                    self.assertEqual(normalize(text, 'TONALITY')['value'], key, text)
        self.answer('Fes-dur', intent='convert', key='Fb', mode='major', to='de')
        self.answer('си-дубль-бемоль', intent='convert', note='Bbb', to='ru')
        self.answer('H', intent='convert', note='B', to='de')
        self.answer('B', intent='convert', note='Bb', to='de')

    def test_workbook_examples(self):
        # Lozovaya, pp. 52, 72. Roles and grouping are given, notes calculated by hand.
        text = 'В ми мажоре T53 S64 D6 D65 T53 D64 T6 S53 D2 T6'
        key, mode, *chords = [t['value'] for t in scan(text)]
        items = [dict(intent='build_chord', **key, **mode, **chord) for chord in chords]
        expected = 'E G# B/E A C#/D# F# B/D# F# A B/E G# B/F# B D#/G# B E/A C# E/A B D# F#/G# B E'
        self.answer([s.split() for s in expected.split('/')], intent='list', items=items)

        text = 'От ми-бемоля Б53, М53, Ув53, Ум53, Б6, М6, Б64, М64'
        start, *chords = [t['value'] for t in scan(text)]
        items = [dict(intent='build_chord', bass=start['note'], **chord) for chord in chords]
        expected = 'Eb G Bb/Eb Gb Bb/Eb G B/Eb Gb Bbb/Eb Gb Cb/Eb G C/Eb Ab C/Eb Ab Cb'
        self.answer([s.split() for s in expected.split('/')], intent='list', items=items)

        text = 'От h выстрой цепочку м3↑ ч4↑ м6↑ б2↓ б7↓ ч5↑ б3↑ м2↓ б6↓ м7↑ ч8↓'
        start, action, *pairs = [t['value'] for t in scan(text)]
        steps = [dict(**a, **b) for a, b in zip(pairs[::2], pairs[1::2], strict=True)]
        expected = 'B D G Eb Db Ebb Bbb Db C Eb Db Db'.split()
        # Check the manual answer separately by signed letter and semitone counts.
        walk = [(2, 3), (3, 5), (5, 8), (-1, -2), (-6, -11), (4, 7),
                (2, 4), (-1, -1), (-5, -9), (6, 10), (-7, -12)]
        for i, (letters, semitones) in enumerate(walk):
            self.assertEqual(spell(expected[i], letters, semitones), expected[i + 1])
        self.answer(expected, steps=steps, **action, **start)

    def test_degree_context_and_open_voicing(self):
        task = dict(intent='build_chord', key='A', mode='minor', form='melodic',
                    degree=6, chord='minor', inversion=0)
        self.clarify('direction', **task)
        self.answer(['F#', 'A', 'C#'], direction='up', **task)
        self.answer(['F', 'Ab', 'C'], direction='down', **task)
        self.answer(dict(chord='minor', inversion=1), intent='identify_chord', notes=['C', 'A', 'E'])

    def test_explicit_harmonic_minor(self):
        for key, tonic, subdominant, dominant in [
                ('G', 'G Bb D', 'C Eb G', 'D F# A'), ('B', 'B D F#', 'E G B', 'F# A# C#')]:
            items = [dict(intent='build_chord', key=key, mode='minor', form='harmonic',
                          chord=name, inversion=0) for name in ('T', 'S', 'D')]
            self.answer([s.split() for s in (tonic, subdominant, dominant)], intent='list', items=items)
        task = dict(intent='build_chord', key='A', mode='minor', chord='dominant_seventh', inversion=1)
        self.answer(['G#', 'B', 'D', 'E'], form='harmonic', **task)
        self.clarify('chord', 'form', form='natural', **task)

    def test_workbook_lists(self):
        # Additional examples from pp. 17, 29, 31, 40 and 52. Expand shared fields explicitly.
        def commands(intent, labels, **context):
            return [dict(intent=intent, **context, **normalize(label)['value']) for label in labels.split()]

        items = commands('build_interval', 'ч1 м2 б2 м3 б3 ч4 ч5 м6 б6 м7 б7 ч8', note='F', direction='up')
        self.answer([['F', n] for n in 'F Gb G Ab A Bb C Db D Eb E F'.split()], intent='list', items=items)
        items = [dict(intent='build_scale', key='C', mode='minor', form=form, direction=d)
                 for form, d in [('natural', 'up'), ('harmonic', 'up'), ('melodic', 'up'), ('melodic', 'down')]]
        expected = 'C D Eb F G Ab Bb C/C D Eb F G Ab B C/C D Eb F G A B C/C Bb Ab G F Eb D C'
        self.answer([s.split() for s in expected.split('/')], intent='list', items=items)
        items = commands('build_interval', 'ч5 б2 м3 б3 б3 ч5 м7 б3', key='D', mode='major')
        for item, degree in zip(items, [1, 4, 3, 4, 5, 5, 5, 1], strict=True):
            item['degree'] = degree
        expected = 'D A/G A/F# A/G B/A C#/A E/A G/D F#'
        self.answer([s.split() for s in expected.split('/')], intent='list', items=items)
        items = commands('build_chord', 'Б53 М53 Ув53 Ум53', bass='E')
        expected = 'E G# B/E G B/E G# B#/E G Bb'
        self.answer([s.split() for s in expected.split('/')], intent='list', items=items)
        items = commands('build_chord', 'D7 D65 D43 D2', key='D', mode='major')
        expected = 'A C# E G/C# E G A/E G A C#/G A C# E'
        self.answer([s.split() for s in expected.split('/')], intent='list', items=items)
        items = [dict(intent='convert', to=system, **normalize(label)['value'])
                 for system, labels in [('de', ['ре-диез минор', 'си-бемоль мажор', 'до-дубль-диез', 'ля-дубль-бемоль']),
                                        ('ru', ['his', 'fisis', 'Cis-dur', 'as-moll'])]
                 for label in labels]
        self.answer(['Dis-moll', 'B-dur', 'Cisis', 'Ases', 'си-диез', 'фа-дубль-диез',
                     'до-диез мажор', 'ля-бемоль минор'], intent='list', items=items)

    def test_check_notation(self):
        de = dict(intent='convert', note='Bb', to='de')
        ru = dict(intent='convert', note='F#', to='ru')
        for task, proposed, correct in [(de, 'си', False), (de, 'B', True), (ru, 'фа диез', True),
                                        (ru, 'Fis', False), (ru, 'соль-бемоль', False)]:
            self.answer(correct, intent='check_answer', task=task, target='full', proposed=proposed)
        task = dict(intent='list', items=[de, ru])
        self.answer(False, intent='check_answer', task=task, target='full', proposed=['си', 'фа-диез'])
        self.answer(True, intent='check_answer', task=task, target='full', proposed=['B', 'фа♯'])
        task = dict(intent='identify_interval', notes=['D', 'A'], direction='up')
        self.answer(True, intent='check_answer', task=task, target='full', proposed='ч.5')

    def test_mixed_list(self):
        context = dict(key='C#', mode='minor')
        items = [
            dict(intent='degree', degree=7, form='harmonic', **context),
            dict(intent='build_interval', degree=2, interval='A4', **context),
            dict(intent='build_chord', degree=3, chord='major', inversion=2, **context),
            dict(intent='build_chord', chord='D', inversion=1, **context),
            dict(intent='convert', to='ru', **context),
        ]
        expected = ['B#', ['D#', 'G##'], ['B', 'E', 'G#'], ['B#', 'D#', 'G#'], 'до-диез минор']
        task = dict(intent='list', items=items)
        self.answer(expected, **task)
        for proposed in (expected, expected[:-1], expected[::-1]):
            self.answer(proposed == expected, intent='check_answer', target='full',
                        task=task, proposed=proposed)

    def test_check(self):
        task = dict(intent='build_interval', note='C', interval='A4', direction='up')
        for target, proposed, correct in [('end', 'F#', True), ('end', 'Gb', False),
                                          ('end', 'фа диез', True), ('full', ['до', 'фа♯'], True),
                                          ('full', ['F#', 'C'], False), ('full', ['C'], False)]:
            self.answer(correct, intent='check_answer', task=task, target=target, proposed=proposed)
        task = dict(intent='identify_chord', notes=['G', 'C', 'E'])
        for inv in (2, 1, True):
            self.answer(inv == 2, intent='check_answer', task=task, target='full',
                        proposed=dict(chord='major', inversion=inv))
        task = dict(intent='convert', note='Bb', to='de')
        self.answer(False, intent='check_answer', task=task, target='full', proposed='си-бемоль')

    def test_clarify(self):
        self.clarify('direction', intent='build_interval', note='F', interval='P5')
        self.clarify('interval', 'direction', intent='build_interval', note='G')
        self.clarify('steps', intent='identify_interval', notes=['B', 'B#'], direction='down')
        self.clarify('steps', intent='identify_interval', notes=['F', 'C'], direction='up', steps=4)
        self.clarify('notes', intent='identify_chord', notes=['C', 'E'])
        self.clarify('notes', intent='identify_chord', notes=['C', 'E', 'C'])
        self.clarify('notes', intent='identify_chord', notes=['C', 'E', 'G', 'B'])
        self.clarify('notes[0]', intent='identify_chord', notes=[None, 'E', 'G'])
        self.clarify('key', 'mode', intent='build_chord', chord='S', inversion=0)
        self.clarify('inversion', intent='build_chord', chord='minor', root='A', inversion=3)
        self.clarify('bass', 'root', intent='build_chord', chord='major', bass='F', root='C', inversion=1)
        self.clarify('chord', 'degree', intent='build_chord', chord='D', inversion=1,
                     key='B', mode='minor', degree=2)
        self.clarify('key', 'mode', 'note', intent='convert', note='A', key='F', mode='major', to='ru')
        self.clarify('degree', intent='degree', key='A', mode='minor', degree=True)
        self.clarify('direction', intent='degree', key='A', mode='minor', degree=6, form='melodic')
        self.clarify('steps[0].interval', 'steps[1].direction', intent='chain', note='D',
                     steps=[{'interval': 'd1', 'direction': 'down'}, {'interval': 'P5'}])
        self.clarify('items[0].intent', intent='list', items=[dict(intent='list', items=[])])
        self.clarify('items[0].mode', 'items[1].direction', intent='list', items=[
            dict(intent='degree', key='D', degree=3), dict(intent='build_interval', interval='P1', note='B')])
        self.clarify('task.steps', intent='check_answer', target='full', proposed='P8',
                     task=dict(intent='identify_interval', notes=['A', 'A'], direction='up'))
        self.clarify('task.intent', intent='check_answer', task=dict(intent='check_answer'),
                     proposed=False, target='full')
        self.clarify('target', intent='check_answer', task=dict(intent='convert', note='B', to='de'),
                     proposed='H', target='bass')


if __name__ == '__main__':
    unittest.main()
