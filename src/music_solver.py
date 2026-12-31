"""Music Expert v1.0. Solve normalized commands without parsing the original text."""
from functools import lru_cache
import json
import sys

from music21 import interval, pitch

if __package__:
    from .lexicon import CARDS, normalize
else:  # Running python src/music_solver.py
    from lexicon import CARDS, normalize


NOTES = {c['value']['note']: c for c in CARDS.values() if c['category'] == 'note'}
INTERVALS = {c['id']: c for c in CARDS.values() if c['category'] == 'interval'}
BY_SIZE = {(c['steps'], c['semitones']): code for code, c in INTERVALS.items()}
CHORDS = {(c['value']['chord'], c['value']['inversion']): c for c in CARDS.values()
          if c['category'] in ('chord', 'function')}
BY_SHAPE = {tuple(c['intervals']): c for c in CHORDS.values() if 'intervals' in c}
DIRECTIONS = ('up', 'down')

# Required and optional fields. Source alternatives are validated separately.
FIELDS = {
    'build_interval': ('interval', 'note key mode degree form direction'),
    'degree': ('key mode degree', 'form direction'),
    'build_scale': ('key mode', 'form direction'),
    'build_chord': ('chord inversion', 'bass root key mode degree form direction'),
    'identify_interval': ('notes direction', 'steps'),
    'identify_chord': ('notes', ''),
    'convert': ('to', 'note key mode'),
    'chain': ('note steps', ''),
    'list': ('items', ''),
    'check_answer': ('task target proposed', ''),
}
VALUES = {
    **{field: NOTES for field in ('note', 'key', 'root', 'bass')},
    'interval': INTERVALS, 'chord': {name for name, _ in CHORDS},
    'mode': ('major', 'minor'), 'form': ('natural', 'harmonic', 'melodic'),
    'direction': DIRECTIONS, 'to': ('ru', 'de'), 'target': ('full', 'bass', 'root', 'end'),
}


class _Clarify(Exception):
    """Field paths relative to the current command."""


def _check_fields(c, required, optional):
    errors = set(required.split()) - c.keys()
    errors.update(c.keys() - set((required + ' ' + optional).split()) - {'intent'})
    for field, value in c.items():
        if field in VALUES and (not isinstance(value, str) or value not in VALUES[field]):
            errors.add(field)
        if field in ('degree', 'inversion'):
            bounds = range(1, 8) if field == 'degree' else range(4)
            if type(value) is not int or value not in bounds:
                errors.add(field)
    return errors


def _source_errors(c):
    """One explicit note, a chord root/bass, or a degree/function in a key."""
    action = c['intent']
    context = c.keys() & {'key', 'mode', 'degree', 'form'}
    if action == 'build_chord':
        name = c.get('chord')
        functional = name in ('T', 'S', 'D')
        explicit = c.keys() & {'root', 'bass'}
        if functional and explicit:
            return explicit | {'chord'}
        if len(explicit) > 1 or (explicit and context):
            return explicit | context
        if explicit:
            return set()
        if not context and not functional and name != 'dominant_seventh':
            return {'bass'}
        missing = {'key', 'mode'} - c.keys()
        if functional or name == 'dominant_seventh':
            degree = CHORDS[name, 0]['degree']
            if c.get('degree', degree) != degree:
                missing.update(('degree', 'chord'))
        elif 'degree' not in c:
            missing.add('degree')
        return missing

    if 'note' in c and context:
        return context | {'note'}
    if action == 'convert':
        return {'key', 'mode'} - c.keys() if context else {'note'} - c.keys()
    if context:
        return {'key', 'mode', 'degree'} - c.keys()
    return {'note', 'direction'} - c.keys()


def _validate(c, *, in_list=False, in_check=False):
    if not isinstance(c, dict) or not isinstance(c.get('intent'), str):
        return {'intent'}
    action = c['intent']
    if (action not in FIELDS or (in_list and action == 'list')
            or (in_check and action == 'check_answer')):
        return {'intent'}
    errors = _check_fields(c, *FIELDS[action])
    if action in ('build_interval', 'build_chord', 'convert'):
        errors.update(_source_errors(c))
    if action == 'build_chord' and not errors.intersection(('chord', 'inversion')):
        if (c['chord'], c['inversion']) not in CHORDS:
            errors.add('inversion')
        if 'direction' in c and c.get('form') != 'melodic':
            errors.add('direction')
    if action.startswith('identify_'):
        notes = c.get('notes')
        lengths = (2,) if action == 'identify_interval' else (3, 4)
        if not isinstance(notes, list) or len(notes) not in lengths:
            errors.add('notes')
        else:
            for i, note in enumerate(notes):
                if not isinstance(note, str) or note not in NOTES:
                    errors.add(f'notes[{i}]')
        if action == 'identify_interval':
            if 'steps' in c and (type(c['steps']) is not int or c['steps'] not in range(1, 9)):
                errors.add('steps')
            if (not any(p.startswith('notes') for p in errors)
                    and notes[0][0] == notes[1][0] and c.get('steps') not in (1, 8)):
                errors.add('steps')
    if action in ('chain', 'list'):
        field = 'steps' if action == 'chain' else 'items'
        items = c.get(field)
        if not isinstance(items, list) or not items:
            errors.add(field)
        else:
            for i, item in enumerate(items):
                if not isinstance(item, dict):
                    errors.add(f'{field}[{i}]')
                    continue
                if action == 'chain':
                    problems = _check_fields(item, 'interval direction', '')
                    if 'intent' in item:
                        problems.add('intent')
                else:
                    problems = _validate(item, in_list=True, in_check=in_check)
                errors.update(f'{field}[{i}].{p}' for p in problems)
    if action == 'check_answer':
        task = c.get('task')
        if not isinstance(task, dict):
            errors.add('task')
        else:
            problems = _validate(task, in_check=True, in_list=in_list)
            errors.update(f'task.{p}' for p in problems)
            if c.get('target') in ('bass', 'root') and task.get('intent') != 'build_chord':
                errors.add('target')
            if c.get('target') == 'end' and task.get('intent') != 'build_interval':
                errors.add('target')
        if c.get('proposed') is None or c.get('proposed') == '':
            errors.add('proposed')
    return errors


@lru_cache(maxsize=2048)
def _transpose(note, code, direction='up'):
    distance = interval.Interval(code)
    if direction == 'down':
        distance = distance.reverse()
    start = pitch.Pitch(note.replace('b', '-') + '4')
    # Never silently respell a triple accidental as an enharmonic pitch.
    end = distance.transposePitch(start, maxAccidental=None)
    return end.name.replace('-', 'b')


def _move(note, code, direction='up', field='interval'):
    result = _transpose(note, code, direction)
    if result not in NOTES:
        raise _Clarify(field)
    return result


def _degree(c, number, direction=None):
    form = c.get('form', 'natural')
    if form == 'melodic' and number in (6, 7) and direction is None:
        raise _Clarify('direction')
    offsets = CARDS[form + ':' + c['mode']][direction or 'up']
    semitones = offsets[-number] if direction == 'down' else offsets[number - 1]
    return _move(c['key'], BY_SIZE[number, semitones], field='key')


def _scale(c):
    if c.get('form') == 'melodic' and 'direction' not in c:
        return [_scale(dict(c, direction=d)) for d in DIRECTIONS]
    direction = c.get('direction', 'up')
    degrees = range(8, 0, -1) if direction == 'down' else range(1, 9)
    return [_degree(c, n, direction) for n in degrees]


def _identify_interval(notes, direction='up', steps=None):
    first, last = (pitch.Pitch(n.replace('b', '-') + '4') for n in notes)
    sign = 1 if direction == 'up' else -1
    gap = sign * (last.diatonicNoteNum - first.diatonicNoteNum)
    size = gap % 7 + 1
    if size == 1:
        if steps not in (1, 8):
            raise _Clarify('steps')
        size = steps
    elif steps is not None and steps != size:
        raise _Clarify('steps')
    # Restore the octave implied by letter order, even for d2 (zero semitones).
    octaves = (size - 1 - gap) // 7
    semitones = sign * (last.ps - first.ps) + 12 * octaves
    code = BY_SIZE.get((size, semitones))
    if code is None:
        raise _Clarify('notes')
    return code


def _chord(c):
    name, inv = c['chord'], c['inversion']
    card = CHORDS[name, inv]
    if 'bass' in c:
        notes = [c['bass']]
        for code in card['intervals']:
            notes.append(_move(notes[-1], code, field='bass'))
        return notes

    if 'root' in c:
        root = c['root']
    else:
        degree = card['degree'] if 'degree' in card else c['degree']
        root = _degree(c, degree, c.get('direction'))
    if 'structure' in card:
        name = CARDS[card['structure'][c['mode']]]['value']['chord']
    notes = [root]
    for code in CHORDS[name, 0]['intervals']:
        notes.append(_move(notes[-1], code, field='root' if 'root' in c else 'key'))
    if 'degree' in card and 'form' in c:
        # A named function and an explicit scale must agree on every chord tone.
        for i, note in enumerate(notes):
            number = (card['degree'] - 1 + 2 * i) % 7 + 1
            if note != _degree(c, number, c.get('direction')):
                raise _Clarify('chord', 'form')
    return notes[inv:] + notes[:inv]


def _identify_chord(notes):
    if len({n[0] for n in notes}) != len(notes):
        raise _Clarify('notes')
    # Keep the given bass. Without registers the upper voices can be spread.
    letters = 'CDEFGAB'
    bass = letters.index(notes[0][0])
    notes = sorted(notes, key=lambda n: (letters.index(n[0]) - bass) % 7)
    shape = tuple(_identify_interval(pair) for pair in zip(notes, notes[1:]))
    if shape not in BY_SHAPE:
        raise _Clarify('notes')
    return BY_SHAPE[shape]['value'].copy()


def _convert(c):
    system = c['to']
    if 'note' in c:
        return NOTES[c['note']][system]
    tonic = NOTES[c['key']][system]
    if system == 'ru':
        return tonic + ' ' + CARDS[c['mode']]['ru']
    return tonic + ('-dur' if c['mode'] == 'major' else '-moll')


def _matches(task, expected, proposed):
    if isinstance(expected, list):
        if not isinstance(proposed, list) or len(expected) != len(proposed):
            return False
        parts = task['items'] if task['intent'] == 'list' else [task] * len(expected)
        return all(_matches(part, a, b) for part, a, b in zip(parts, expected, proposed))
    if isinstance(expected, dict):
        return (isinstance(proposed, dict) and expected.keys() == proposed.keys()
                and all(type(v) is type(proposed[k]) and v == proposed[k] for k, v in expected.items()))
    if type(expected) is not type(proposed):
        return False
    if expected == proposed:
        return True
    if not isinstance(proposed, str):
        return False
    if task['intent'] == 'convert' and task['to'] == 'de':
        # German B means Bb. Do not compare it as a normalized B natural.
        return proposed.strip().casefold() == expected.casefold()
    if task['intent'] == 'identify_interval':
        return normalize(proposed, 'INTERVAL').get('id') == expected
    if not any('а' <= char <= 'я' for char in proposed.lower()):
        return False
    if task['intent'] == 'convert':
        kind = 'NOTE' if 'note' in task else 'TONALITY'
        return normalize(proposed, kind).get('value') == normalize(expected, kind)['value']
    return normalize(proposed, 'NOTE').get('value') == {'note': expected}


def _check(c):
    task, target = c['task'], c['target']
    try:
        answer = _answer(task)
    except _Clarify as exc:
        raise _Clarify(*('task.' + p for p in exc.args)) from exc
    if target == 'bass':
        answer = answer[0]
    elif target == 'root':
        answer = answer[-task['inversion']]
    elif target == 'end':
        answer = answer[-1]
    return _matches(task, answer, c['proposed'])


def _answer(c):
    action = c['intent']
    if action == 'degree':
        return _degree(c, c['degree'], c.get('direction'))
    if action == 'build_scale':
        return _scale(c)
    if action == 'build_interval':
        start = c['note'] if 'note' in c else _degree(c, c['degree'], c.get('direction'))
        return [start, _move(start, c['interval'], c.get('direction', 'up'))]
    if action == 'identify_interval':
        return _identify_interval(c['notes'], c['direction'], c.get('steps'))
    if action == 'build_chord':
        return _chord(c)
    if action == 'identify_chord':
        return _identify_chord(c['notes'])
    if action == 'convert':
        return _convert(c)
    if action == 'chain':
        notes = [c['note']]
        for i, step in enumerate(c['steps']):
            notes.append(_move(notes[-1], step['interval'], step['direction'], f'steps[{i}].interval'))
        return notes
    if action == 'list':
        answers, errors = [], []
        for i, item in enumerate(c['items']):
            try:
                answers.append(_answer(item))
            except _Clarify as exc:
                errors.extend(f'items[{i}].{p}' for p in exc.args)
        if errors:
            raise _Clarify(*errors)
        return answers
    if action == 'check_answer':
        return _check(c)
    raise _Clarify('intent')


def solve(command):
    """Return {'answer': value} or {'clarify': [field paths]} without mutating input."""
    errors = _validate(command)
    if errors:
        return {'clarify': sorted(errors)}
    try:
        return {'answer': _answer(command)}
    except _Clarify as exc:
        return {'clarify': list(exc.args)}


if __name__ == '__main__':
    try:
        command = json.loads(sys.argv[1]) if len(sys.argv) > 1 else json.load(sys.stdin)
    except json.JSONDecodeError as error:
        sys.exit(f'Invalid JSON: {error}')
    print(json.dumps(solve(command), ensure_ascii=False))
