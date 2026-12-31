"""Rebuild the v1 teaching vocabulary. Run with the pinned music21 release."""
import json
from pathlib import Path

from music21 import interval, key, pitch

BASE = Path(__file__).resolve().parents[1] / 'data' / 'knowledge_base'
SPEC = 'Music Expert v1.0'
LIB = 'music21 9.9.2'
ROMAN = 'I II III IV V VI VII'.split()
MODES = {'major': 'мажор', 'minor': 'минор'}
FORMS = {'natural': 'натуральный', 'harmonic': 'гармонический', 'melodic': 'мелодический'}


def card(uid, category, ru, en, aliases, value, definition, related=(), source=SPEC, **extra):
    return dict(id=uid, category=category, ru=ru, en=en,
                aliases=list(dict.fromkeys(a for a in aliases if a != ru)),
                value=value, definition=definition, related=list(related),
                source=source, version='1.0', **extra)


def intervals():
    qualities = {'P': ('чистая', 'ч'), 'm': ('малая', 'м'), 'M': ('большая', 'б'),
                 'A': ('увеличенная', 'ув'), 'd': ('уменьшённая', 'ум')}
    for n, noun in enumerate('прима секунда терция кварта квинта секста септима октава'.split(), 1):
        for quality in ('PA' if n == 1 else 'PAd' if n in (4, 5, 8) else 'mMAd'):
            adj, short = qualities[quality]
            uid = quality + str(n)
            iv = interval.Interval(uid)
            inverse = None if uid == 'A8' else iv.complement.name
            yield card(uid, 'interval', f'{adj} {noun}', iv.niceName.lower(),
                       [short+str(n), f'{short}.{n}', uid], dict(interval=uid),
                       f'Ступеней с учётом обоих звуков — {n}, полутонов — {iv.semitones}.',
                       [inverse] if inverse else [], LIB + ' interval.Interval',
                       steps=n, semitones=iv.semitones, inverse=inverse)


def chords():
    # Adjacent intervals, including the gap back to the root in the next octave.
    types = {
        'major': ('Б', 'мажорн', 'больш', ['M3', 'm3', 'P4']),
        'minor': ('М', 'минорн', 'мал', ['m3', 'M3', 'P4']),
        'augmented': ('Ув', 'увеличенн', None, ['M3', 'M3', 'd4']),
        'diminished': ('Ум', 'уменьшённ', None, ['m3', 'm3', 'A4']),
    }
    names = ['трезвучие', 'секстаккорд', 'квартсекстаккорд']
    positions = ['root position', 'first inversion', 'second inversion', 'third inversion']
    bass = ['основной тон', 'терцовый тон', 'квинтовый тон', 'септима']
    for i, figure in enumerate(['53', '6', '64']):
        noun = names[i]
        ending = 'ое' if not i else 'ый'
        for quality, (symbol, stem, alt, cycle) in types.items():
            aliases = [symbol+figure]
            if alt:
                aliases.append(alt + ('ой' if i and alt == 'больш' else ending) + ' ' + noun)
            stack = (cycle*2)[i:i+2]
            yield card(symbol+figure, 'chord', stem+ending+' '+noun,
                       f'{quality} triad, {positions[i]}', aliases, dict(chord=quality, inversion=i),
                       f'В басу {bass[i]}. Снизу вверх — {" + ".join(stack)}.',
                       [symbol+f for f in ('53', '6', '64') if f != figure] + list(dict.fromkeys(stack)),
                       intervals=stack, bass_factor=2*i+1)
        for fn, deg, stem, label, title in [
            ('T', 1, 'тоническ', 'тоника', 'tonic'),
            ('S', 4, 'субдоминантов', 'субдоминанта', 'subdominant'),
            ('D', 5, 'доминантов', 'доминанта', 'dominant')
        ]:
            ru = stem + ('ое' if not i else 'ий' if fn == 'T' else 'ый') + ' ' + noun
            aliases = [fn+figure, ROMAN[deg-1]+figure]
            if not i:
                aliases += [fn, label]
                if fn == 'D':
                    aliases.append('Д')
                if fn == 'T':
                    aliases.append('t3')
            major, minor = 'Б'+figure, ('Б' if fn == 'D' else 'М')+figure
            desc = 'Мажорное в обоих ладах, в миноре VII повышена.' if fn == 'D' else 'В мажоре мажорное, в миноре минорное.'
            yield card(fn+figure, 'function', ru, f'{title} triad, {positions[i]}', aliases,
                       dict(chord=fn, inversion=i),
                       f'Трезвучие на {ROMAN[deg-1]} ступени. В басу {bass[i]}. {desc}',
                       list(dict.fromkeys([f'degree:{deg}', major, minor])),
                       degree=deg, structure={'major': major, 'minor': minor}, bass_factor=2*i+1)
    cycle = ['M3', 'm3', 'm3', 'M2']
    for i, (figure, noun) in enumerate(zip(['7', '65', '43', '2'],
            ['септаккорд', 'квинтсекстаккорд', 'терцквартаккорд', 'секундаккорд'])):
        stack = (cycle*2)[i:i+3]
        yield card('D'+figure, 'chord', 'доминантовый '+noun, f'dominant seventh, {positions[i]}',
                   ['D'+figure, 'V'+figure, 'доминант'+noun] + (['D42', 'V42'] if i == 3 else []),
                   dict(chord='dominant_seventh', inversion=i),
                   f'В тональности строится на V ступени. В басу {bass[i]}. Снизу вверх — {" + ".join(stack)}.',
                   ['degree:5'] + list(dict.fromkeys(stack)), intervals=stack, degree=5, bass_factor=2*i+1)


def notes():
    signs = [('', '', ''), ('#', 'диез', 'sharp'), ('b', 'бемоль', 'flat'),
             ('##', 'дубль-диез', 'double sharp'), ('bb', 'дубль-бемоль', 'double flat')]
    for letter, name in zip('CDEFGAB', 'до ре ми фа соль ля си'.split()):
        for sign, accidental, english in signs:
            code = letter + sign
            p = pitch.Pitch(code.replace('b', '-'))
            ru = name + ('-'+accidental if sign else '')
            aliases = [p.german, code]
            if sign:
                aliases.append(name+sign)
            if code == 'Abb':
                aliases.append('Asas')
            yield card('note:'+code, 'note', ru, (letter+' '+english).strip(), aliases,
                       dict(note=code), f'Немецкая запись {p.german}. Высотный класс {p.pitchClass} при до = 0.',
                       ['note:'+letter] if sign else ['note:'+letter+a for a, _, _ in signs[1:]],
                       LIB+' pitch.Pitch.german', de=p.german, pitch_class=p.pitchClass)


def keys():
    by_note = {c['value']['note']: c for c in notes()}
    for fifths in range(-7, 8):
        for mode, name in MODES.items():
            code = key.KeySignature(fifths).asKey(mode).tonic.name.replace('-', 'b')
            note = by_note[code]
            de = note['de']+'-dur' if mode == 'major' else note['de'].lower()+'-moll'
            count = 'без знаков' if not fifths else ('диезов' if fifths > 0 else 'бемолей')+f' — {abs(fifths)}'
            yield card(f'key:{code}:{mode}', 'tonality', note['ru']+' '+name, note['en']+' '+mode,
                       [de], dict(key=code, mode=mode), f'Тоника — {note["ru"]}. При ключе {count}.',
                       [note['id'], mode], LIB+' key.KeySignature', fifths=fifths)


def scales():
    # Offsets from the natural scale, indexed from tonic even when descending.
    for mode, name in MODES.items():
        natural = [0, 2, 4, 5, 7, 9, 11, 12] if mode == 'major' else [0, 2, 3, 5, 7, 8, 10, 12]
        for form, adjective in FORMS.items():
            up, down = natural.copy(), natural.copy()
            desc = 'Ступени без дополнительных изменений.'
            if form == 'harmonic':
                if mode == 'major':
                    up[5] -= 1
                    desc = 'Понижена VI ступень в обоих направлениях.'
                else:
                    up[6] += 1
                    desc = 'Повышена VII ступень в обоих направлениях.'
                down = up.copy()
            if form == 'melodic':
                if mode == 'major':
                    down[5] -= 1
                    down[6] -= 1
                    desc = 'Вверх натуральный, вниз понижены VII и VI ступени.'
                else:
                    up[5] += 1
                    up[6] += 1
                    desc = 'Вверх повышены VI и VII ступени, вниз натуральный.'
            yield card(form+':'+mode, 'scale', adjective+' '+name, form+' '+mode,
                       [name+' '+adjective], dict(mode=mode, form=form), desc, [mode, form],
                       up=up, down=down[::-1])


def terms():
    for i, (ordinal, title) in enumerate(zip(
            'первая вторая третья четвёртая пятая шестая седьмая'.split(),
            ['tonic', 'supertonic', 'mediant', 'subdominant', 'dominant', 'submediant', 'seventh degree']), 1):
        yield card(f'degree:{i}', 'degree', ordinal+' ступень', title,
                   [ROMAN[i-1], str(i), f'{i}-я', ordinal], dict(degree=i),
                   f'Ступень {ROMAN[i-1]} при счёте вверх от тоники включительно.',
                   [f'degree:{i%7+1}'])
    for mode, ru in MODES.items():
        yield card(mode, 'mode', ru, mode, ['dur', 'маж'] if mode == 'major' else ['moll', 'мин'],
                   dict(mode=mode), 'Лад с ' + ('большой' if mode == 'major' else 'малой') + ' терцией от I до III ступени.',
                   [f+':'+mode for f in FORMS])
    for form, ru in FORMS.items():
        yield card(form, 'form', ru, form, {'natural':['нат'], 'harmonic':['гарм'], 'melodic':['мел','мелод']}[form], dict(form=form),
                   'Вид лада. Изменения ступеней заданы в карточках гамм.', [form+':'+m for m in MODES])
    for i, (ru, en) in enumerate(zip(['основной вид', 'первое обращение', 'второе обращение', 'третье обращение'],
                                     ['root position', 'first inversion', 'second inversion', 'third inversion'])):
        aliases = [['без обращения'], ['секстаккорд', 'квинтсекстаккорд'],
                   ['квартсекстаккорд', 'терцквартаккорд'], ['секундаккорд']][i]
        if i:
            aliases += [f'{i}-е обращение', ROMAN[i-1]+' обращение']
        yield card('inv:'+str(i), 'inversion', ru, en, aliases,
                   dict(inversion=i), 'В басу ' + ['основной тон', 'терция', 'квинта', 'септима'][i] + ' аккорда.',
                   ['D'+['7','65','43','2'][i]])
    for category, field, code, ru, en, aliases, desc in [
        ('direction', 'direction', 'up', 'вверх', 'ascending', ['↑','снизу вверх','восходящий','восходящее'], 'В порядке восхождения.'),
        ('direction', 'direction', 'down', 'вниз', 'descending', ['↓','сверху вниз','нисходящий','нисходящее'], 'В порядке нисхождения.'),
        ('system', 'to', 'ru', 'слоговая', 'solfège', ['слогами','по-русски','названиями'], 'Русские названия звуков.'),
        ('system', 'to', 'de', 'буквенная', 'German notation', ['буквами','немецкая','по-немецки'], 'Немецкая система с H и B.'),
        ('target', 'target', 'bass', 'бас', 'bass', ['нижний звук'], 'Самый низкий звук.'),
        ('target', 'target', 'root', 'основной тон', 'root', ['корень','прима аккорда'], 'Тон, от которого построен аккорд в основном виде.'),
        ('target', 'target', 'end', 'конечный звук', 'end note', ['последний звук'], 'Вторая нота направленного интервала.'),
        ('target', 'target', 'full', 'весь ответ', 'full answer', ['полный ответ'], 'Проверяются все элементы ответа.'),
        ('chain', 'intent', 'chain', 'цепочка', 'chain', ['цепь'], 'Конечный звук становится начальным для следующего интервала.'),
    ]:
        yield card(code, category, ru, en, aliases, {field: code}, desc)


GROUPS = dict(intervals=intervals, chords=chords, notes=notes, keys=keys, scales=scales, terms=terms)

if __name__ == '__main__':
    for filename, generate in GROUPS.items():
        rows = list(generate())
        (BASE / (filename+'.jsonl')).write_text(
            ''.join(json.dumps(c, ensure_ascii=False)+'\n' for c in rows), encoding='utf-8')
        print(filename, len(rows))
