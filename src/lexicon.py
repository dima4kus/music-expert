"""Music Expert v1.0. Normalize terms, preserving spelling and source offsets."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import unicodedata

BASE = Path(__file__).resolve().parents[1] / 'data' / 'knowledge_base'
CARDS = {c['id']: c for path in sorted(BASE.glob('*.jsonl'))
         for c in map(json.loads, path.read_text(encoding='utf-8').splitlines())}
TYPES = {'function': 'CHORD', 'tonality': 'TONALITY'}
SIGNS = str.maketrans({'♯': '#', '♭': 'b', '𝄪': '##', '𝄫': 'bb',
                       '–': '-', '—': '-', '−': '-', '‑': '-', '‐': '-'})
SYMBOL = re.compile(r'([а-яА-ЯёЁa-zA-Z]+)\.?\s*(\d)(?:\s*/?\s*(\d))?')


def canonical(text):
    """Fold words and signs, retaining case where it carries musical meaning."""
    s = unicodedata.normalize('NFKC', text).translate(SIGNS).strip().rstrip('.')
    s = ' '.join(s.split())
    m = SYMBOL.fullmatch(s)
    if m:
        name, first, last = m.groups()
        digits = first + (last or '')
        if name.lower() in ('м', 'б', 'ув', 'ум'):
            if digits in ('53', '64'):
                name = name.capitalize()
            elif digits != '6':
                name = name.lower()
            else:
                name = name[0]+name[1:].lower()
        elif name == 'd' and not last:
            # d6 is a diminished sixth in music21 and a common spelling of D6.
            pass
        elif name in ('m', 'M'):
            pass
        else:
            name = name.upper().translate(str.maketrans('ТД', 'TD'))
        return name+digits
    s = s.lower().replace('ё', 'е')
    if s == 'т':
        return 't'
    s = re.sub(r'\s*-\s*', ' ', s)
    if '♭' in text or '#' in s or '𝄫' in text:
        s = re.sub(r'\s+([#b]{1,2})$', r'\1', s)
    return s


# Six cases, in the same order for each part of an agreeing phrase.
NOUNS = {
    'трезвучие': 'трезвучие трезвучия трезвучию трезвучие трезвучием трезвучии',
    'обращение': 'обращение обращения обращению обращение обращением обращении',
    'ступень': 'ступень ступени ступени ступень ступенью ступени',
    'корень': 'корень корня корню корень корнем корне',
    'цепь': 'цепь цепи цепи цепь цепью цепи',
    'третья': 'третья третьей третьей третью третьей третьей',
    'третье': 'третье третьего третьему третье третьим третьем',
    'весь': 'весь всего всему весь всем всём',
    'нижний': 'нижний нижнего нижнему нижний нижним нижнем',
    'последний': 'последний последнего последнему последний последним последнем',
}


def cases(word):
    if word in NOUNS:
        return NOUNS[word].split()
    if word.endswith(('ая', 'ое', 'ый', 'ой', 'ий', 'ее')):
        stem = word[:-2]
        if word.endswith('ая'):
            suffix = 'ая ой ой ую ой ой'
        else:
            soft = stem.endswith(('к', 'ш', 'щ'))
            suffix = word[-2:] + (' его ему ее им ем' if word.endswith('ее')
                                  else ' ого ому '+word[-2:]+(' им ом' if soft else ' ым ом'))
        return [stem+s for s in suffix.split()]
    if word.endswith('а'):
        ending = 'и' if word[-2] in 'гкхжчшщ' else 'ы'
        return [word[:-1]+s for s in ('а', ending, 'е', 'у', 'ой', 'е')]
    if word.endswith('ия'):
        return [word[:-1]+s for s in 'я и и ю ей и'.split()]
    if word.endswith(('аккорд','мажор','минор','тон','вид','бас','звук','ответ')):
        return [word+s for s in ('','а','у','','ом','е')]
    return [word]*6


def plural_forms(phrase):
    """Common plural paradigms of interval and chord names."""
    words = phrase.split()
    noun = words[-1]
    if noun.endswith('аккорд'):
        nouns = [noun+s for s in ('ы','ов','ам','ы','ами','ах')]
    elif noun == 'трезвучие':
        nouns = 'трезвучия трезвучий трезвучиям трезвучия трезвучиями трезвучиях'.split()
    elif noun.endswith('ия'):
        nouns = [noun[:-1]+s for s in ('и','й','ям','и','ями','ях')]
    elif noun.endswith('а'):
        # "секунд", "кварт", "квинт", etc.
        nouns = [noun[:-1]+s for s in ('ы','','ам','ы','ами','ах')]
    else:
        return
    if len(words) == 1:
        yield from nouns
    elif len(words) == 2:
        stem = words[0][:-2]
        vowel = 'и' if stem.endswith(('к','ш','щ')) else 'ы'
        for ending, noun_form in zip(('е','х','м','е','ми','х'), nouns):
            yield stem+vowel+ending+' '+noun_form


def forms(c):
    yield c['ru']
    yield from c['aliases']
    if c['category'] == 'note':
        ru = c['ru']
        if '-' in ru:
            stem, sign = ru.rsplit('-', 1)
            endings = ('а','у','ом','е') if sign == 'диез' else ('я','ю','ем','е')
            for suffix in ('', *endings):
                term = stem+'-'+(sign.rstrip('ь')+suffix if suffix else sign)
                yield term
                yield term.replace('дубль-', 'дубль')
        else:
            yield ru+'♮'
            yield c['de']+'♮'
        return
    if c['category'] == 'form':
        yield from cases(c['ru'][:-2]+'ая')
    if c['category'] == 'mode':
        for suffix in ('ый', 'ая', 'ое'):
            yield from cases(c['ru']+'н'+suffix)
    if c['category'] == 'degree':
        n = c['value']['degree']
        for suffix in ('й','ой','ю','ую'):
            yield f'{n}-{suffix}'
    if c['category'] == 'inversion' and c['value']['inversion']:
        n = c['value']['inversion']
        yield f'{n}-го обращения'
        yield f'{n}-м обращении'
    for phrase in [c['ru'], *c['aliases']]:
        if not re.fullmatch('[а-яё ]+', phrase) or phrase in ('без обращения','прима аккорда'):
            continue
        if c['category'] in ('interval','chord','function') and (' ' in phrase or phrase.endswith('аккорд')):
            yield from plural_forms(phrase)
        for parts in zip(*(cases(w) for w in phrase.split())):
            yield ' '.join(parts)


def index_terms():
    table = defaultdict(dict)
    for uid, c in CARDS.items():
        for term in forms(c):
            table[canonical(term)][uid] = c
    for figure in ('2','6','7'):
        table['d'+figure]['D'+figure] = CARDS['D'+figure]
    return table


INDEX = index_terms()


def entity_type(card):
    return TYPES.get(card['category'], card['category'].upper())


def normalize(text, kind=None, system=None):
    """Normalize one surface form. Return command fields, clarify, or unknown."""
    if system not in (None, 'de', 'en'):
        raise ValueError('system must be de, en or None')
    tag = kind.upper().removeprefix('PROPOSED_') if kind else None
    term = canonical(text)
    if term == 'b' and system:
        term = 'bb' if system == 'de' else 'h'
    is_key = tag == 'KEY'
    if is_key:
        tag = 'NOTE'
    matches = [c for c in INDEX.get(term, {}).values() if not tag or entity_type(c) == tag]
    if not matches and tag in (None, 'TONALITY'):
        # Theoretical keys can appear in notation exercises (e.g. Fes-dur).
        # Combine existing concepts without inventing a key signature.
        parts = term.rsplit(' ', 1)
        if len(parts) == 2:
            tonic, suffix = parts
            mode = normalize(suffix, 'MODE')
            notation = 'de' if suffix in ('dur', 'moll') else system
            if 'value' in mode:
                note = normalize(tonic, 'KEY', notation)
                if 'clarify' in note:
                    return note
                if 'value' in note:
                    return dict(type='TONALITY', parts=[note['id'], mode['id']],
                                value={**note['value'], **mode['value']})
    if not matches:
        return {'unknown': text}
    if len(matches) > 1:
        return dict(clarify=['system' if term == 'b' else 'type'], candidates=[c['id'] for c in matches])
    card = matches[0]
    value = card['value'].copy()
    if is_key:
        value = dict(key=value['note'])
    return dict(id=card['id'], type=kind.upper() if kind else entity_type(card), value=value)


def normalize_entities(text, entities, system=None):
    """Adapter for gold or model spans. Never infer a proposed answer from wording."""
    previous = 0
    for span in entities:
        start, end = span['start'], span['end']
        raw = text[start:end]
        if not previous <= start < end <= len(text) or span.get('text', raw) != raw:
            raise ValueError(f'Invalid source span {span!r}')
        previous = end
        notation = system
        if span['type'].endswith('KEY') and re.match(r'^[\s‐‑–—−-]+(?:dur|moll)\b', text[end:], re.I):
            notation = 'de'
        result = normalize(raw, span['type'], notation)
        yield {**span, 'text': raw, **result}


# Keep the original text throughout. Never take offsets from normalized strings.
TOKEN = re.compile(r'\d+[-‑](?:я|ю|й|ой|ую|е|го|м)\b|[\w♯♭♮𝄪𝄫#]+|[↑↓]')
GAP = re.compile(r'[\s./\-–—−‑‐]*')


def scan(text, system=None):
    """Lexical candidates only. Preserve order and repeats, split key and mode."""
    tokens = list(TOKEN.finditer(text))
    i = 0
    while i < len(tokens):
        start = tokens[i].start()
        best = None
        for j in range(i, min(i+5, len(tokens))):
            end = tokens[j].end()
            if j > i and not GAP.fullmatch(text[tokens[j-1].end():tokens[j].start()]):
                break
            raw = text[start:end]
            term = canonical(raw)
            if term not in INDEX:
                continue
            following = text[end:]
            mode = re.match(r'^[\s\-‐‑–—−]+(dur|moll|мажор\w*|минор\w*|маж|мин)\b', following, re.I)
            kind = 'KEY' if mode and any(entity_type(c)=='NOTE' for c in INDEX[term].values()) else None
            if term in ('d2', 'd6', 'd7') and re.match(r'^\s+в\s+', following, re.I):
                kind = 'CHORD'
            if term == 'd' and not kind:
                before = text[:start]
                if re.search(r'\b(?:от|ноты|звука)\s*$', before, re.I):
                    kind = 'NOTE'
                elif (re.match(r'^\s+в\s+', following, re.I)
                      or re.search(r'\b[TSТ](?:53|6|64|3)?[\s,–—-]+$', before, re.I)
                      or re.match(r'^[\s,–—-]+[TSТ](?:53|6|64|3)?\b', following, re.I)):
                    kind = 'CHORD'
                elif re.search(r'\b[ACEFGH][\s,]+$', before, re.I):
                    kind = 'NOTE'
            notation = 'de' if mode and mode[1].lower() in ('dur','moll') else system
            item = normalize(raw, kind, notation)
            if item.get('type') in ('TONALITY', 'SCALE', 'MODE') and j > i:
                continue
            if item.get('type') == 'DEGREE' and 'ступен' in term:
                continue
            if term == 'до' and not kind and re.match(r'^\s+\w+', following):
                # "от до вниз до ля": only the second "до" is a preposition.
                nxt = tokens[j+1].group() if j+1 < len(tokens) else ''
                if (any(c['category']=='note' for c in INDEX.get(canonical(nxt), {}).values())
                        and re.search(r'\b(?:от|вниз|вверх)\s+.*$', text[:start], re.I)
                        and not re.search(r'\b(?:от|ноты|звука)\s*$', text[:start], re.I)):
                    continue
            best = (j, dict(text=raw, start=start, end=end, **item))
        if best:
            j, item = best
            yield item
            i = j+1
        else:
            i += 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text')
    parser.add_argument('--system', choices=['de','en'])
    parser.add_argument('--term', action='store_true', help='Look up a single term')
    parser.add_argument('--kind', help='Expected entity type, for example NOTE')
    args = parser.parse_args()
    out = (normalize(args.text, args.kind, args.system) if args.term or args.kind
           else list(scan(args.text, args.system)))
    print(json.dumps(out, ensure_ascii=False, indent=2))
