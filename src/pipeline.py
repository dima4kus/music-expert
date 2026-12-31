"""Text-only decoding. All parsers use the same command compiler."""
import re
from lexicon import scan,normalize_entities
from music_solver import solve

def rules(text):
    t=text.lower()
    spans=[]
    for e in scan(text):
        k=e.get('type')
        if not k and e['text'].lower() in ('d7','d2','d6','d'):
            k='CHORD' if re.search('мажор|минор|dur|moll|аккорд|[ts]\\d',t) or e['text']!='D' else 'NOTE'
        if k and not (k=='NOTE' and e['text'].lower()=='до' and re.match(r'\s+нот',t[e['end']:])):
            spans.append(dict(type=k,start=e['start'],end=e['end']))
    def count(k):return sum(e['type']==k for e in spans)
    notes=[e for e in spans if e['type']=='NOTE']
    if not count('SYSTEM') and re.search('проверь|верно|правильно ли|правильно[?]|я прав|ошиб|так[?]|предлож|так ли',t):
        a='check_answer'
        for e in notes[1 if count('INTERVAL') else 0:]:e['type']='PROPOSED_NOTE'
    elif count('CHAIN') or re.search('полученн|переходы|по шагам|предыдущ',t):a='chain'
    elif count('SYSTEM'):a='list' if count('KEY')+len(notes)>1 else 'convert'
    elif max(count(k) for k in ['DEGREE','INTERVAL','CHORD','FORM'])>1 or (count('CHORD') and (count('FORM') or 'гамм' in t)):a='list'
    elif count('INTERVAL'):a='build_interval'
    elif count('CHORD'):a='build_chord'
    elif count('DEGREE') and len(notes)<3:a='degree'
    elif len(notes)>=3:a='identify_chord'
    elif len(notes)==2:a='identify_interval'
    else:a='build_scale'
    return a,spans

def compile_command(text,a,spans):
    values=[e['value'] for e in normalize_entities(text,spans) if 'value' in e]
    def allof(k):return [v[k] for v in values if k in v]
    def take(*keys):return {k:allof(k)[0] for k in keys if allof(k)}
    key=take('key','mode')
    notes=allof('note')
    nd=take('direction')
    forms=allof('form')
    chords=[v for v in values if 'chord' in v]
    degrees=allof('degree')
    iv=allof('interval')
    def scale(form):
        return dict(intent='build_scale',**key,form=form,direction=nd.get('direction','up'))
    def step(v):
        return dict(intent='degree',**key,degree=v,**take('form','direction'))
    def chord(v):
        c=dict(intent='build_chord',**key,**v,**take('degree'))
        if a=='list':
            c.pop('degree',None)
            if scoped:c.update(take('form'))
        for x in values:
            if set(x)=={'inversion'}:c.update(x)
        if notes and not key:
            c['root' if re.search('прим|основн|корн',text.lower()) else 'bass']=notes[0]
        return c
    # Prefix direction scopes over the group until replaced. Suffixes bind locally.
    intervals=[]
    direction=nd.copy()
    prefix=next((k for v in values for k in v if k in ('direction','interval')),None)=='direction'
    for v in values:
        if 'direction' in v:
            direction=v
            if intervals and not prefix:intervals[-1].update(v)
        if 'interval' in v:intervals.append({**v,**direction})
    def build(i):
        return dict(intent='build_interval',**i,**(dict(**key,**take('degree')) if key else take('note')))
    if a=='list':
        scoped=bool(chords and forms and re.search(r'в (гармоническ|натуральн|мелодическ)',text.lower()))
        items=[]
        if allof('to'):
            system=take('to')
            for i,v in enumerate(values):
                if 'to' in v:system=v
                if 'key' in v or 'note' in v:
                    mode=values[i+1] if 'key' in v and i+1<len(values) and 'mode' in values[i+1] else {}
                    items.append(dict(intent='convert',**v,**mode,**system))
        elif iv:
            items=[build(i) for i in intervals]
            if key and len(degrees)==len(items):
                for item,d in zip(items,degrees):
                    item['degree']=d
                    item.setdefault('direction','up')
        else:
            if (forms and not scoped) or 'гамм' in text.lower():items.extend(scale(f) for f in forms or ['natural'])
            items.extend(step(d) for d in degrees)
            items.extend(chord(v) for v in chords)
        return dict(intent=a,items=items)
    if a=='check_answer':
        target=take('target').get('target','full')
        proposed=notes[1:] if iv else notes
        return dict(intent=a,task=build(intervals[0]) if iv else chord(chords[0] if chords else {}),
                    target=target,proposed=proposed if target=='full' else next(iter(proposed),None))
    if a=='chain':return dict(intent=a,steps=intervals,**take('note'))
    if a=='convert':return dict(intent=a,**key,**take('note','to'))
    if a=='build_scale':return scale(next(iter(forms),'natural'))
    if a=='degree' and degrees:return step(degrees[0])
    if a=='build_chord':return chord(chords[0] if chords else {})
    if a=='build_interval':return build(intervals[0] if intervals else nd)
    if a.startswith('identify'):return dict(intent=a,notes=notes,**(nd if a=='identify_interval' else {}))
    return dict(intent=a)

def reconcile(text,net):
    """Preserve neural roles, repair split symbols and constrain operator scope."""
    a,s=net.predict(text)
    rule,candidates=rules(text)
    if rule=='chain' or (a=='chain' and rule=='list' and
        re.search('интервалы|по отдельности|оба раза|каждый от',text.lower())):
        a=rule
    if rule=='list' and a in ('degree','build_chord','build_scale','build_interval'):
        a=rule
    for lex in candidates:
        if lex['type'] not in ('INTERVAL','DIRECTION','CHORD','INVERSION','FORM','KEY','MODE','CHAIN'):continue
        s=[e for e in s if e['end']<=lex['start'] or e['start']>=lex['end']]
        s.append(lex)
    return a,sorted(s,key=lambda e:e['start'])

def predictor(name):
    if name=='rules':parse=rules
    elif name=='svm':
        from sklearn.pipeline import make_pipeline
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.svm import LinearSVC
        from corpus import rows
        data=rows('fit')
        model=make_pipeline(TfidfVectorizer(analyzer='char',ngram_range=(2,5)),LinearSVC(random_state=42))
        model.fit([r['text'] for r in data],[r['command']['intent'] for r in data])
        parse=lambda t:(str(model.predict([t])[0]),rules(t)[1])
    else:
        from joint import load
        net=load('main' if name=='hybrid' else name)
        parse=(lambda t:reconcile(t,net)) if name=='hybrid' else net.predict
    def predict(text):
        a,s=parse(text)
        c=compile_command(text,a,s)
        return dict(command=c,entities=s,result=solve(c))
    return predict
