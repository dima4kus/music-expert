"""Resolve colloquial interval names before parsing, keeping user coordinates."""
from dataclasses import dataclass
import re
from lexicon import cases, scan

# A bare "прима" also names a chord root, so don't rewrite it.
PERFECT = {'кварта', 'квинта', 'октава'}
NOUNS = {word: noun for noun in (*sorted(PERFECT), 'секунда', 'терция', 'секста', 'септима')
         for word in cases(noun)}
QUALITY = re.compile(r'(?:\w*(?:увеличенн|уменьш[её]нн)|чист|больш|мал)\w*$', re.I)
WORDS = re.compile(r'\b[а-яё]+\b', re.I)


@dataclass
class SpokenInput:
    text: str
    # Insertion position in the original text and the added adjective.
    insertions: list
    assumptions: list
    missing: list

    def offset(self, pos):
        # Remove insertions from left to right, so the next start is always
        # expressed in the same coordinate system as pos.
        for start, prefix in self.insertions:
            if pos > start:
                pos = max(start, pos - len(prefix))
        return pos

    def parse(self, predict):
        if self.missing:
            return dict(command=None, raw_intent=None, entities=[],
                        result={'clarify':['interval_quality']}, missing=self.missing)
        result = predict(self.text)
        if self.insertions:
            result['entities'] = [
                dict(e, start=self.offset(e['start']), end=self.offset(e['end']))
                for e in result['entities']]
            result['assumptions'] = self.assumptions
        return result


def prepare(text):
    """Expand only unqualified, directed interval requests. Explicit names win."""
    request = SpokenInput(text, [], [], [])
    terms = list(scan(text))
    kinds = {e.get('type') for e in terms}
    if 'DIRECTION' not in kinds or not kinds.intersection({'NOTE', 'KEY', 'INTERVAL'}):
        return request
    # Two named notes without a construction step may be an identification task.
    if 'INTERVAL' not in kinds and sum(e.get('type') == 'NOTE' for e in terms) > 1:
        return request
    words = list(WORDS.finditer(text))
    for i, word in enumerate(words):
        raw = word.group().lower()
        noun = NOUNS.get(raw)
        if not noun or any(e['start'] <= word.start() < e['end'] for e in terms):
            continue
        # Do not silently interpret an unsupported modifier as "perfect".
        adjacent = []
        if i and text[words[i-1].end():word.start()].isspace():
            adjacent.append(words[i-1].group())
        if i+1 < len(words) and text[word.end():words[i+1].start()].isspace():
            adjacent.append(words[i+1].group())
        if noun not in PERFECT or any(QUALITY.fullmatch(w) for w in adjacent):
            request.missing.append(raw)
            continue
        idx = cases(noun).index(raw)
        prefix = cases('чистая')[idx] + ' '
        request.insertions.append((word.start(), prefix))
        request.assumptions.append(f'«{raw}» → «{prefix}{raw}»')
    for start, prefix in reversed(request.insertions):
        request.text = request.text[:start] + prefix + request.text[start:]
    return request
