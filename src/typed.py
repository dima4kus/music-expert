"""Use the same lexical view during fine-tuning and inference."""
import re
from pipeline import rules
from lexicon import normalize_entities

MARKERS = dict(KEY='тоника', MODE='лад', FORM='вид', INTERVAL='интервал',
               CHORD='аккорд', NOTE='нота', DIRECTION='направление',
               DEGREE='ступень', CHAIN='цепочка', SYSTEM='обозначение',
               INVERSION='обращение', TARGET='часть')


def lexical(text):
    _, spans = rules(text)
    result = []
    for span in spans:
        # Never pass the heuristically inferred proposal role to the model.
        k = span['type'].removeprefix('PROPOSED_')
        if k == 'NOTE' and text[span['start']:span['end']].lower() == 'до' and re.match(
                r'\s+тоник', text[span['end']:], re.I):
            continue
        result.append(dict(span, type=k))
    return result


def view(text):
    parts = []
    mapped = []
    cursor = offset = 0
    for span in lexical(text):
        begin, end = span['start'], span['end']
        gap = text[cursor:begin] + ' '
        marker = MARKERS.get(span['type'], text[begin:end])
        parts.extend([gap, marker, ' '])
        offset += len(gap)
        mapped.append((offset, offset + len(marker), span))
        offset += len(marker) + 1
        cursor = end
    return ''.join(parts) + text[cursor:], mapped


def training_rows():
    from corpus import rows
    data = []
    misses = total = 0
    for r in rows('fit'):
        text, mapping = view(r['text'])
        labels = {(e['start'], e['end']): e['type'] for e in r['entities']}
        tags = [dict(start=i, end=j, type=labels[(e['start'],e['end'])])
                for i,j,e in mapping if (e['start'],e['end']) in labels]
        misses += len(labels) - len(tags)
        total += len(labels)
        data.append(dict(text=text, entities=tags, command=r['command']))
    print('training spans matched', total-misses, '/', total)
    return data


def decode(net, text):
    encoded, mapping = view(text)
    intent, tags = net.predict(encoded)
    spans = []
    for i, j, span in mapping:
        tag = next((e['type'] for e in tags if i <= e['start'] < j), None)
        # A lexical match in ordinary prose can be a false positive.
        # Let the learned O label veto an ambiguous noun, never a symbol.
        if tag is None and text[span['start']:span['end']].lower() in {
                'тоника', 'тоники', 'тонике', 'тонику', 'тоникой', 'до'}:
            if span['type']=='CHORD' or re.search(r'\s+нот',text[span['end']:]):
                continue
        if tag=='PROPOSED_NOTE' and span['type']=='NOTE':
            span = dict(span,type=tag)
        spans.append(span)
    return intent, spans


def constrain(text, intent, spans):
    """Select a legal action given observed argument types."""
    from collections import Counter
    t = text.lower()
    n = Counter(s['type'] for s in spans)
    notes = n['NOTE'] + n['PROPOSED_NOTE']
    if n['SYSTEM']:
        return 'list' if notes+n['KEY'] > 1 else 'convert'
    if n['INTERVAL']:
        if n['INTERVAL'] > 1:
            if n['CHAIN'] or re.search('полученн|переходы|по шагам|предыдущ',t):
                return 'chain'
            if re.search('отдельн|одной и той же|каждый от|общего', t):
                return 'list'
            if n['DIRECTION'] < n['INTERVAL'] or n['DEGREE']:
                return 'list'
            return intent if intent in ('list','chain') else 'list'
        if notes >= 2 and (intent=='check_answer' or n['PROPOSED_NOTE'] or n['TARGET']):
            return 'check_answer'
        return 'build_interval'
    if n['CHORD']:
        if n['CHORD']>1 or n['KEY']>1 or re.search(r'обращени(я|ями|й)\b',t):
            return 'list'
        if n['KEY'] and notes and (intent=='check_answer' or n['TARGET'] or n['PROPOSED_NOTE']):
            return 'check_answer'
        if 'гамм' in t or (n['FORM'] and not re.search('в (гармоническ|натуральн|мелодическ)',t)):
            return 'list'
        return 'build_chord'
    if n['KEY']:
        if n['DEGREE']:
            return 'list' if n['DEGREE']>1 or 'гамм' in t else 'degree'
        if n['KEY']>1 or n['FORM']>1 or n['DIRECTION']>1:
            return 'list'
        if intent=='convert' and re.search('перев|букв|слог|немец|русск',t):
            return intent
        return 'build_scale'
    if notes>=3:
        return 'identify_chord'
    if notes==2:
        return 'identify_interval'
    return intent


def compile_typed(text, intent, spans):
    from pipeline import compile_command
    t=text.lower()
    vs=[e['value'] for e in normalize_entities(text,spans) if 'value' in e]
    def vals(k):
        return [v[k] for v in vs if k in v]
    keys=[dict(key=k,mode=m) for k,m in zip(vals('key'),vals('mode'))]
    forms=vals('form')
    directions=vals('direction')
    chords=[v for v in vs if 'chord' in v]
    if intent in ('list','build_scale') and keys and not any(
            vals(k) for k in ('chord','degree','to','interval')):
        if not forms and re.search(r'(?:тр[её]х|три|3)\s*вид',t):
            forms=['natural','harmonic','melodic']
        if not forms and re.search(r'(?:двух|два|2)\s*вид',t):
            forms=['natural','harmonic']
        items=[]
        for key in keys:
            for j,f in enumerate(forms or ['natural']):
                if not directions:
                    ds=['up','down'] if f=='melodic' else ['up']
                elif len(forms)==len(directions):
                    ds=[directions[j]]
                else:
                    ds=directions
                items.extend(dict(intent='build_scale',**key,form=f,direction=d) for d in ds)
        return items[0] if len(items)==1 else dict(intent='list',items=items)
    if intent=='list' and chords and re.search(r'обращени(я|ями|й)\b',t):
        items=[]
        for ctx in keys or [dict(bass=vals('note')[0]) if vals('note') else {}]:
            for c in chords:
                size=4 if c['chord']=='dominant_seventh' else 3
                for i in range(size):
                    items.append(dict(intent='build_chord',chord=c['chord'],inversion=i,**ctx))
        return dict(intent='list',items=items)
    return compile_command(text,intent,spans)


def model(name='candidate'):
    from music_solver import solve
    if name!='grammar':
        from joint import load
        net=load('typed')
    def predict(text):
        if name=='grammar':
            raw, spans=rules(text)
        else:
            raw, spans=decode(net,text)
        intent=constrain(text,raw,spans) if name!='typed' else raw
        c=compile_typed(text,intent,spans)
        return dict(command=c,entities=spans,result=solve(c),raw_intent=raw)
    return predict
