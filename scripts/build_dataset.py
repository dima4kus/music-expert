"""Build the frozen Music Expert v1 splits. Run with Python 3.13."""
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/dataset-v1'
sys.path.insert(0, str(ROOT / 'src'))
from lexicon import CARDS, cases, normalize_entities
from music_solver import solve, NOTES, INTERVALS

SEED = 29122026
PARTITION = {'loz2017':'train', 'infourok5':'validation', 'lira':'test',
             'tag2021':'test', 'generator':'train', 'editor':'diagnostic'}
ROMAN = 'I II III IV V VI VII'.split()
ACT = 'build_interval build_chord degree build_scale identify_interval identify_chord convert check_answer list chain'.split()
FORMS = ['natural','harmonic','melodic']
SOURCES = []
ROWS = []
SEEN = set()
COMMANDS = set()
MASKS = {}
PATTERN = re.compile(r'\[([A-Z_]+):([^\]]+)\]')


def dump(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',',':'))


def tag(kind, surface):
    return f'[{kind}:{surface}]'


def note(n, style=0, kind='NOTE'):
    word = NOTES[n]['ru']
    if style == 1:
        word = word.replace('-диез','♯').replace('-бемоль','♭') if 'дубль' not in word else word
    if style == 2:
        word = NOTES[n]['de']
    return tag(kind, word)


def context(k):
    return dict(key=k[:-1], mode='major' if k[-1]=='+' else 'minor')


def key(k, case='', de=False):
    mode = ('dur' if k[-1]=='+' else 'moll') if de else ('мажор' if k[-1]=='+' else 'минор')+case
    return note(k[:-1],2 if de else 0,'KEY')+('-' if de else ' ')+tag('MODE', mode)


def form(f, case=''):
    return tag('FORM', CARDS[f]['ru'][:-2]+{'':'ый','е':'ом','а':'ого'}[case] if f=='natural'
               else CARDS[f]['ru'][:-2]+{'':'ий','е':'ом','а':'ого'}[case])


def degree(n):
    return tag('DEGREE', ROMAN[n-1])


def iv(i, style=0):
    c = CARDS[i]
    if style == 2:
        value = ' '.join(cases(w)[3] for w in c['ru'].split())
    elif style == 3:
        value = c['ru']
    else:
        value = c['aliases'][style]
    return tag('INTERVAL', value)


def direction(d, arrow=False):
    return tag('DIRECTION', ('↑' if d=='up' else '↓') if arrow else CARDS[d]['ru'])


def chord(ch, long=False):
    return tag('CHORD', CARDS[ch]['ru'] if long else ch)


def cmd(action, **kw):
    return dict(intent=action, **kw)


def ch_cmd(ch, **kw):
    return cmd('build_chord', **CARDS[ch]['value'], **kw)


def interval(i,d,**kw):
    return cmd('build_interval', interval=i, **({'direction':d} if d else {}), **kw)


def as_list(items):
    return cmd('list',items=items)


def unpack(marked):
    entities, parts, pos, size = [], [], 0, 0
    for m in PATTERN.finditer(marked):
        gap = marked[pos:m.start()]
        kind, text = m.groups()
        size += len(gap)
        entities.append(dict(type=kind,start=size,end=size+len(text),text=text))
        parts.extend((gap,text))
        size += len(text)
        pos = m.end()
    text = ''.join(parts)+marked[pos:]
    assert '[' not in text and ']' not in text and '  ' not in text and entities, text
    return text, entities


def mask(marked):
    return re.sub(r'[^а-яa-z0-9_]+',' ',PATTERN.sub(r' \1 ',marked).lower()).strip()


def check_values(command,entities):
    """Match normalized labels to explicit arguments, including the scope of a check."""
    task=command.get('task',command)
    parts=task.get('items',task.get('steps',[task]))
    has_inv=any(e['type']=='INVERSION' for e in entities)
    proposals=[]
    for e in entities:
        for field,value in e['value'].items():
            if field=='target':
                valid=command.get('target')==value
            elif e['type']=='PROPOSED_NOTE':
                proposals.append(value)
                continue
            elif field=='note':
                valid=(value in task.get('notes',[]) or value==task.get('note') or
                       any(value==p.get(k) for p in parts for k in ('note','root','bass')))
            elif field=='intent':
                valid=task['intent']==value
            elif field=='direction' and task['intent']=='identify_chord':
                valid=value=='up'
            elif field=='inversion' and e['type']=='CHORD' and has_inv:
                valid=value==0
            else:
                valid=any(p.get(field)==value for p in parts)
            assert valid,(e,command)
    if 'proposed' in command:
        v=command['proposed']
        assert proposals==(v if isinstance(v,list) else [v])
    else:
        assert not proposals


def put(source, ref, family, marked, command, style='учебный', origin='adaptation',
        parent=None, pair=None, reason=None, expect=None):
    split = PARTITION[source]
    text, spans = unpack(marked)
    signature = mask(marked)
    fingerprint = dump(command)
    result = solve(command)
    if source=='generator':
        if (text in SEEN or fingerprint in COMMANDS or MASKS.get(signature,split)!=split
                or ('clarify' in result and reason!='missing')):
            return False
    if source=='loz2017' and fingerprint in COMMANDS:
        SOURCES.append((source,ref,'duplicate',next(r['id'] for r in ROWS if r['command']==command)))
        return False
    assert text not in SEEN and MASKS.get(signature,split)==split, (text,signature)
    assert fingerprint not in COMMANDS, (ref,text,command)
    assert ('clarify' in result)==(reason=='missing'), (ref,text,result)
    if expect is not None:
        assert result==expect,(text,expect,result)
    normalized = list(normalize_entities(text,spans))
    assert all('value' in e for e in normalized), (text,[e for e in normalized if 'value' not in e])
    check_values(command,normalized)
    size = len(command.get('items', command.get('steps',[1])))
    difficulty = 'составное' if size>1 or 'task' in command else 'простое'
    if 'clarify' in result:
        difficulty='уточнение'
    row = dict(id=source+'-'+ref, source=source, source_ref=ref, family_id=family,
               parent_id=parent or source+'-'+ref, split=split, origin=origin, style=style,
               difficulty=difficulty, operations=size, text=text, entities=spans, command=command,
               result=result, rights='original_ai' if source in ('generator','editor') else 'local_review',
               review_status='automatic', template=signature)
    if pair:
        row['pair_id']=pair
    if reason:
        row['case']=reason
    ROWS.append(row)
    if origin=='adaptation':
        SOURCES.append((source,ref,'include',row['id']))
    SEEN.add(text)
    MASKS[signature]=split
    COMMANDS.add(fingerprint)
    return True


def chain(n, steps):
    return cmd('chain',note=n,steps=[dict(interval=i,direction=d) for i,d in steps])


def step_text(steps, arrows=True):
    return (', ' if not arrows else ' ').join(iv(i)+('' if arrows else ' ')+direction(d,arrows) for i,d in steps)


def scale(k,f,d):
    return cmd('build_scale',**context(k),form=f,direction=d)


def lozovaya():
    with (OUT/'lozovaya.tsv').open(encoding='utf-8') as fp:
        for r in csv.DictReader(fp, delimiter='\t'):
            t, k, v = r['type'], r['key_or_note'], r['parameters'].split()
            fam = r['family'].replace('loz-4.2.5','loz-4.1.8')
            items=[]
            if t=='degrees':
                text=f'Запиши нотами ступени в {key(k,"е")} — '+', '.join(tag('DEGREE',x) for x in v)
                items=[cmd('degree',**context(k),degree=ROMAN.index(x)+1) for x in v]
            elif t=='scales':
                text='Напиши '+key(k)+' в следующих видах — '+', '.join(form(f,'е') for f in v[:-1])+' и '+form(v[-1],'е')+'.'
                items=[scale(k,f,d) for f in v for d in (('up','down') if f=='melodic' else ('up',))]
            elif t=='intervals':
                if '@' in v[0]:
                    pairs=[s.split('@') for s in v]
                    text=f'В {key(k,"е")} построй '+', '.join(iv(i)+' на '+tag('DEGREE',j) for i,j in pairs)
                    items=[interval(i,'up',**context(k),degree=ROMAN.index(j)+1) for i,j in pairs]
                else:
                    text=f'От {note(k)} {direction("up")} построй '+', '.join(map(iv,v))
                    items=[interval(i,'up',note=k) for i in v]
            elif t.startswith('bass'):
                text=f'Построй от звука {note(k)} следующие аккорды — '+', '.join(map(chord,v))
                items=[ch_cmd(x,bass=k) for x in v]
            elif t.startswith('functions') or t=='combined':
                extra = dict(form='harmonic') if k.endswith('-') else {}
                place = (form('harmonic','е')+' ' if extra else '')+key(k,'е')
                text=f'В {place} распиши аккорды по порядку — '
                if t=='combined':
                    text=f'Запиши гамму {key(k)}, её ступени '+', '.join(map(degree,range(1,8)))+' и аккорды '
                    items=[scale(k,'natural','up')]+[cmd('degree',**context(k),degree=j) for j in range(1,8)]
                text+=' – '.join(map(chord,v))
                items.extend(ch_cmd(x,**context(k),**extra) for x in v)
            elif t.startswith('translation'):
                texts=[]
                for idx,x in enumerate(v):
                    if idx==0:
                        texts.append('Запиши '+tag('SYSTEM','буквами'))
                    if idx==4:
                        texts.append('а теперь '+tag('SYSTEM','слогами'))
                    is_key=x[-1] in '+-'
                    texts.append(key(x,de=idx>=4) if is_key else note(x,2 if idx>=4 else 0))
                    items.append(cmd('convert',to='de' if idx<4 else 'ru',**(context(x) if is_key else {'note':x})))
                text=' '.join(texts[:1])+' '+', '.join(texts[1:5])+', '+texts[5]+' '+', '.join(texts[6:])
            elif t=='chain':
                steps=[(s[:-1], 'up' if s[-1]=='↑' else 'down') for s in v]
                text=f'Построй {tag("CHAIN","цепочку")} от {note(k)} — '+step_text(steps)
            else:
                raise ValueError(t)
            put('loz2017', r['parent'],fam,text,as_list(items) if items else chain(k,steps),
                reason='fragment' if t.endswith('_part') else 'normalized')


def external():
    # Keep one parent for every adaptation of a ticket, and one split per site.
    for i,k,f,chs,up,down in [
        (1,'E-','harmonic','T53 D7 T53','m2 M2 m3 M3',''),
        (2,'G+','natural','T53 T6 T64 D7','M3 P5','m3 P5'),
        (3,'Bb+','natural','T53','P5 P8','P4'),
        (4,'A+','natural','T53 D53 D7 T53','P4 P8','P4'),
        (8,'D-','harmonic','T53','m3 P5','P4')]:
        ref=str(i)
        def ticket(j,text,items):
            put('infourok5',ref+'.'+j,'infourok5-tickets',text,as_list(items),parent='ticket-'+ref)
        text='Для билета выпиши '+form(f)+' '+key(k)+', в этой же тональности — '+' – '.join(map(chord,chs.split()))
        if i in (1,8):
            # Two standalone fragments share the same source ticket.
            put('infourok5',ref+'.2a','infourok5-tickets',
                f'К устному ответу запиши звуки гаммы {key(k)} ({form(f)} вид).',
                scale(k,f,'up'),parent='ticket-'+ref,reason='fragment')
            put('infourok5',ref+'.2b','infourok5-tickets',
                f'Для пения выпиши {" – ".join(map(chord,chs.split()))} в тональности {key(k,de=True)}.',
                ch_cmd('T53',**context(k)) if i==8 else as_list([ch_cmd(x,**context(k)) for x in chs.split()]),parent='ticket-'+ref,reason='fragment')
        else:
            ticket('2',text,[scale(k,f,'up')]+[ch_cmd(x,**context(k)) for x in chs.split()])
        text=f'От звука {note(k[:-1])} выпиши интервалы —'
        items=[]
        for d,values in [('up',up),('down',down)]:
            if values:
                text+=' '+direction(d)+' '+', '.join(map(iv,values.split()))+','
                items.extend(interval(x,d,note=k[:-1]) for x in values.split())
        ticket('3',text[:-1]+'.',items)
    def school(ref,fam,text,c,reason='fragment'):
        put('lira',ref,'lira-'+fam,text,c,parent='lira-'+fam,reason=reason)
    for ks in [('G+','A+'), ('G+',)]:
        text='Выпиши '+tag('CHORD','Т5/3')+' и оба его обращения для '+' и '.join(key(k,'а') for k in ks)
        school('tonic-'+str(len(ks)),'tonic',text,as_list([ch_cmd(x,**context(k)) for k in ks for x in ['T53','T6','T64']]))
    school('minor','minor',f'В тетради запиши {form("natural")} и {form("harmonic")} {key("A-")}.',
           as_list([scale('A-',f,'up') for f in FORMS[:2]]))
    for k,seq in [('D+','P5 m3 m2 d5'),('Bb+','M6 M3 M2 P5 P8')]:
        text=f'Гамма {key(k)}. При движении {direction("up")} — {form("natural")} вид, {direction("down")} — {form("melodic")}.'
        school('scales-'+k[:-1],'scales',text,as_list([scale(k,'natural','up'),scale(k,'melodic','down')]))
        # Two separate readings, explicitly directional, never assume an alternating path.
        for d in ['up','down']:
            text=f'Запиши {tag("CHAIN","цепочку")} интервалов от {note(k[:-1])}, все ходы {direction(d)} — '+', '.join(map(iv,seq.split()))
            school('steps-'+k[:-1]+'-'+d,'steps',text,chain(k[:-1],[(x,d) for x in seq.split()]),'direction_added')
    k='Bb+'
    put('tag2021','1a','tag-ticket1',f'Подготовь к устному ответу гамму {key(k,de=True)} в {form("natural","е")} виде.',
        scale(k,'natural','up'),parent='tag-1')
    ds=[1,5,7,4,2,3]
    put('tag2021','1b','tag-ticket1',f'Запиши названия звуков в {key(k,de=True)} на ступенях '+ ' – '.join(map(degree,ds))+'?',
        as_list([cmd('degree',degree=j,**context(k)) for j in ds]),parent='tag-1')
    put('tag2021','2a','tag-ticket1',f'Перед пением выпиши от {note("C")} {direction("up")} два интервала — {iv("M6")} и {iv("m3")}.',
        as_list([interval(x,'up',note='C') for x in ['M6','m3']]),parent='tag-1',reason='fragment')


def diagnostics():
    # Individually specified controls with answers written before generation.
    def add(idx,text,task,answer):
        missing=isinstance(answer,dict) and 'clarify' in answer
        put('editor',idx,'control-'+idx.split('-')[0],text,task,style='разговорный',
            origin='ai_control', reason='missing' if missing else None,
            expect=answer if missing else {'answer':answer})

    add('01-a','У меня есть '+note('Eb')+'. Как от него записать '+iv('P4',2)+' '+direction('down')+'?',
        interval('P4','down',note='Eb'),['Eb','Bb'])
    add('01-b','В домашке от '+note('Ab',1)+' просят '+iv('M3',2)+'. Что писать?',
        interval('M3',None,note='Ab'),{'clarify':['direction']})
    add('02-a',f'Подскажите состав {chord("М64")}, если внизу должна быть нота {note("A")}.',
        ch_cmd('М64',bass='A'),['A','D','F'])
    add('02-b',f'С чего начать запись {chord("М64")}, если прима — {note("A")}? Нужны все ноты.',
        ch_cmd('М64',root='A'),['E','A','C'])
    for suffix,d,result in [('a','up','G#'),('b','down','G')]:
        add('03-'+suffix,f'Разбираю {form("melodic")} {key("A-")}, иду {direction(d)}. Как спеть {degree(7)} ступень?',
            cmd('degree',**context('A-'),degree=7,form='melodic',direction=d),result)
    add('04-a',f'Забыл знаки. Выпишешь всю гамму {key("B-","а")} {direction("up")}, вид {form("harmonic")}?',
        scale('B-','harmonic','up'),'B C# D E F# G A# B'.split())
    add('04-b',f'Мне для распевки нужен {key("F+")}, только {direction("down")}. Какие ноты по порядку?',
        scale('F+','natural','down'),'F E D C Bb A G F'.split())
    for suffix,d,result in [('a','up','M6'),('b','down','m3')]:
        add('05-'+suffix,f'Отправная точка — {note("F")}, потом {direction(d)} к {note("D")}. Как этот интервал обозначить?',
            cmd('identify_interval',notes=['F','D'],direction=d),result)
    for suffix,ns,inv in [('a',['Bb','D','F'],0),('b',['F','Bb','D'],2)]:
        add('06-'+suffix,'Прочитал аккорд '+tag('DIRECTION','снизу вверх')+' — '+', '.join(map(note,ns))+'. Как его подписать?',
            cmd('identify_chord',notes=ns),dict(chord='major',inversion=inv))
    add('07-a',f'В учебнике написано {key("B-",de=True)}. Как это прочесть {tag("SYSTEM","по-русски")}?',
        cmd('convert',**context('B-'),to='ru'),'си минор')
    add('07-b',f'Вместо {key("Ab+","а")} нужно поставить название {tag("SYSTEM","буквами")}. Какое?',
        cmd('convert',**context('Ab+'),to='de'),'As-dur')
    for suffix,target,ok in [('a','bass',False),('b','root',True)]:
        add('08-'+suffix,f'В {key("D+","е")} у {chord("D65")} {tag("TARGET",CARDS[target]["ru"])} — {note("A",kind="PROPOSED_NOTE")}. Я прав?',
            cmd('check_answer',task=ch_cmd('D65',**context('D+')),target=target,proposed='A'),ok)
    add('09-a',f'Выпиши {iv("m3")} и {iv("P5")} {direction("up")}. Оба раза начни с {note("D")}.',
        as_list([interval(x,'up',note='D') for x in ['m3','P5']]),[['D','F'],['D','A']])
    add('09-b',f'Сначала {chord("D7")}, за ним {chord("D2")}, потом снова {chord("D7")}. Всё в {key("G+","е")}.',
        as_list([ch_cmd(x,**context('G+')) for x in ['D7','D2','D7']]),[['D','F#','A','C'],['C','D','F#','A'],['D','F#','A','C']])
    add('09-c',f'С {note("D")} возьми {iv("m3")} {direction("up")}, от полученной ноты ещё {iv("P5")} {direction("up")}.',
        chain('D',[('m3','up'),('P5','up')]),['D','F','C'])
    add('10-a',f'Какие ноты по пути? Начало {note("C")}, дальше {tag("CHAIN","цепочка")} — {iv("P4")}{direction("down",True)} {iv("M2")}{direction("up",True)} {iv("m3")}{direction("up",True)}',
        chain('C',[('P4','down'),('M2','up'),('m3','up')]),['C','G','A','C'])


KEYS=[x['value']['key']+('+' if x['value']['mode']=='major' else '-')
      for x in CARDS.values() if x['category']=='tonality']
BASE='C D E F G A B Bb Eb Ab F# C# Db G#'.split()
TRIADS=[x['id'] for x in CARDS.values() if x['category']=='chord' and x['id'][0] not in 'DV']
FUN='T53 S53 D53 T6 S6 D6 T64 S64 D64 D7 D65 D43 D2'.split()
COMMON='m2 M2 m3 M3 P4 P5 m6 M6 m7 M7 A4 d5'.split()
STYLES=['разговорный']*4+['учебный']*4+['краткий']*2


def example(action,j,index,rng):
    pick=rng.choice
    n=pick(BASE)
    k=pick(KEYS)
    f=pick(FORMS)
    num=rng.randint(1,7)
    d=pick(['up','down'])
    i=pick(COMMON if rng.random()<.7 else list(INTERVALS))
    if action=='build_interval' and j in (0,4,8):
        slot=(0,4,8).index(j)*10+index
        if slot<len(INTERVALS):
            i=list(INTERVALS)[slot]
    a=pick(TRIADS)
    h=pick(FUN)
    N=note(n,rng.randrange(2))
    K=key(k,'е',de=j>=8)
    D=direction(d,j>=8)
    I=iv(i,rng.randrange(2))
    T=degree(num)
    C=chord(a)
    F=form(f)
    reason=None
    alt=index>=5 and j<4
    if action=='build_interval':
        texts=[f'Как мне от ноты {N} построить {iv(i,2)} {D}?',
               f'Если взять от {N} {I} {D}, какие две ноты выйдут?',
               f'Поможешь с интервалом? От звука {N} надо {I}.',
               f'А что будет, если от {T} ступени в {K} отложить {I} {D}?',
               f'Запишите {iv(i,2)} {D} от звука {N}.',
               f'В {K} постройте {I} {D} от {T} ступени.',
               f'Дан звук {N}. Построить от него {I} {D}.',
               f'Постройте интервал {I} от ноты {N}.',
               f'{N} {D} {I}', f'{K}, {T} ст., {I}{D}']
        if alt:
            texts[:4]=[f'Начинаю с {N}. Как по нотам записать {I} {D}?',
                       f'Нужно отложить {iv(i,2)} {D} от звука {N}. Поможете?',
                       f'От {N} задали {iv(i,2)}, какие записать ноты?',
                       f'В {K} на {T} ступени беру {I} {D}. Как это будет по нотам?']
        if j in (2,7):
            d=None
            reason='missing'
        command=interval(i,d,**(dict(**context(k),degree=num) if j in (3,5,9) else dict(note=n)))
    elif action=='build_chord':
        H=chord(h)
        inv=pick([1,2])
        base=pick(['Б','М','Ув','Ум'])
        texts=[f'Подскажи, какие ноты входят в {H} в {K}?',
               f'Мне задали {C}, в басу {N}. Какие звуки писать?',
               f'Как записать {C}, если основной тон — {N}?',
               f'А как построить {H}?',f'В {K} выпишите {chord(h,True)}.',
               f'От заданного баса {N} постройте {chord(a,True)}.',
               f'Построй {tag("INVERSION",CARDS["inv:"+str(inv)]["ru"])} аккорда {chord(base+"53")}. Основной тон — {N}.',
               f'На {T} ступени в {K} постройте {C}.',
               f'{K} → {H}', f'{C}, бас {N}']
        if alt:
            texts[:4]=[f'Разбираю {key(k)}. Из каких нот тут состоит {chord(h,True)}?',
                       f'Нижняя нота — {N}. Помогите записать {C}.',
                       f'Если {N} — основной тон, как будет выглядеть {chord(a,True)}?',
                       f'Выписать звуки {H} поможешь?']
        if j in (0,4,8):
            command=ch_cmd(h,**context(k))
        elif j==3:
            command=ch_cmd(h)
            reason='missing'
        elif j==6:
            command=ch_cmd(base+('6' if inv==1 else '64'),root=n)
        elif j==7:
            command=ch_cmd(a,**context(k),degree=num)
        else:
            command=ch_cmd(a,**({'root':n} if j==2 else {'bass':n}))
    elif action=='degree':
        if j in (2,6,9):
            f='melodic'
            num=pick([6,7])
        T=degree(num)
        loc=form(f,'е')+' '+K
        texts=[f'Подскажи, какая нота на {T} ступени в {loc}?',
               f'Забыл, {T} ступень в {K} — это что за звук?',
               f'Разбираю {form(f)} {key(k)}. Какая здесь {T} ступень?',
               f'Если идти {D} в {loc}, что на {T} ступени?',
               f'Назовите {T} ступень {form(f,"а")} {key(k,"а")}.',
               f'В {K} определите звук на {T} ступени.',
               f'Укажите {T} ступень при движении {D} в {loc}.',
               f'Какой звук соответствует {T} ступени в {loc}?',
               f'{K}, {T} ст.', f'{K}, {form(f)} вид {D}, {T} ст.']
        if alt:
            texts[:4]=[f'Учу {form(f)} {key(k)}. Что за нота на {T} ступени?',
                       f'А {T} ступень в {K} как называется?',
                       f'Какую ноту поставить на {T} ступени {form(f,"а")} {key(k,"а")}?',
                       f'Иду по гамме {D}. Какая {T} ступень в {loc}?']
        command=cmd('degree',**context(k),degree=num)
        if j not in (1,5,8):
            command['form']=f
        if j in (3,6,9):
            command['direction']=d
        elif command.get('form')=='melodic' and num>=6:
            reason='missing'
    elif action=='build_scale':
        title=key(k,de=j>=8)
        texts=[f'Напомни, как идёт {F} {title} {D}?',
               f'Можешь по нотам расписать {title} {D}? Нужен {F} вид.',
               f'Как мне спеть {F} {title} {D}? Напиши ноты.',
               f'Застряла на гамме. Нужен {title} {D}, вид {F}.',
               f'Постройте {F} {title} {D}.', f'Запишите гамму {key(k,"а")} {D} в {form(f,"е")} виде.',
               f'Напишите звукоряд от тоники до тоники {D}. Лад — {F} {title}.',
               f'Выпишите все звуки гаммы {key(k,"а")} {D}.',
               f'{title} {F} {D}',f'Гамма {D} — {title} ({F})']
        if alt:
            texts[:4]=[f'Нам задали {title}, вид {F}. Как его записать {D}?',
                       f'Поможешь со звукорядом? {F} {title}, от тоники {D}.',
                       f'Хочу сыграть {F} {title} {D}. Напишешь названия нот?',
                       f'Не помню, как записывается {F} {title} {D}. Подскажите.']
        command=scale(k,'natural' if j==7 else f,d)
    elif action=='identify_interval':
        if j==6:
            ns=[n,n]
            reason='missing'
        else:
            ns=solve(interval(pick(COMMON),d,note=n))['answer']
        M=note(ns[1],rng.randrange(2))
        texts=[f'От {N} {D} до ноты {M} — что за интервал?',
               f'Как назвать скачок {D} с ноты {N} на {M}?',
               f'У меня {N}, потом {M}. Иду {D}. Что за интервал получился?',
               f'Помоги подписать интервал, он идёт {D} от {N} до {M}.',
               f'Определите интервал {N} — {M} при движении {D}.',
               f'Назовите величину и качество интервала от {N} {D} до {M}.',
               f'Определить интервал {D} от {N} до {M}.',
               f'Исходный звук {N}, конечный {M}, направление {D}. Назовите интервал.',
               f'{N}{D}{M} — интервал?',f'Что за интервал {D} {N}–{M}?']
        if alt:
            texts[:4]=[f'Как подписать {N} — {M}, если двигаться {D}?',
                       f'Начинаю с {N}, иду {D} до ноты {M}. Какой это интервал?',
                       f'Что получится за интервал, если от ноты {N} пойти {D} к ноте {M}?',
                       f'Запуталась с интервалами. Сначала {N}, потом {M}, направление {D}. Что это?']
        command=cmd(action,notes=ns,direction=d)
    elif action=='identify_chord':
        ch=pick(TRIADS+['D7','D65','D43','D2']*2)
        ns=solve(ch_cmd(ch,root=n))['answer']
        ns_text=', '.join(note(x,rng.randrange(2)) for x in ns)
        order=tag('DIRECTION','снизу вверх')
        texts=[f'Вижу {order} {ns_text}. Что за аккорд?',
               f'Я сыграл {ns_text}, перечисляю {order}. Как называется?',
               f'Подскажите, что это за созвучие? Ноты от баса — {ns_text}.',
               f'Не могу узнать аккорд. Звуки {order} такие — {ns_text}.',
               f'Определить вид и обращение аккорда по звукам {order} — {ns_text}.',
               f'Даны ноты от нижнего голоса к верхнему — {ns_text}. Подпишите аккорд.',
               f'Назовите аккорд, записанный от баса — {ns_text}.',
               f'Какая структура у аккорда {ns_text}? Первый звук — бас.',
               f'{ns_text} ({order}) — что это?',f'Аккорд от баса {ns_text} — название?']
        if alt:
            texts[:4]=[f'Как называется аккорд {ns_text}? Читаю {order}.',
                       f'На фортепиано беру {ns_text}, первая нота в басу. Что это за аккорд?',
                       f'В задании надо подписать аккорд. От нижней ноты идут {ns_text}. Как подписать?',
                       f'Поможете узнать аккорд? {ns_text}, это от баса.']
        command=cmd(action,notes=ns)
    elif action=='convert':
        to='de' if j in (0,2,4,6,9) else 'ru'
        if j in (0,1,6,7) or (j in (8,9) and index%2):
            n=pick(list(NOTES))
            if n=='Bb' and to=='ru':
                n='B'
            value=note(n,2 if to=='ru' else 0)
            command=cmd(action,note=n,to=to)
        else:
            value=key(k,de=to=='ru')
            command=cmd(action,to=to,**context(k))
        de=tag('SYSTEM','буквами')
        ru=tag('SYSTEM','слогами')
        texts=[f'Как пишется {value} {de}?', f'А {value} — это какая нота {tag("SYSTEM","по-русски")}?',
               f'Мне надо записать {value} {de}. Как правильно?',
               f'Что значит {value}, если читать {ru}?',
               f'Переведите {value} в {tag("SYSTEM","буквенную")} запись.',
               f'Обозначьте тональность {value} {ru}.',
               f'Запишите ноту {value} в {tag("SYSTEM","немецкой")} системе.',
               f'Запишите звук {value} в {tag("SYSTEM","слоговой")} системе.',
               f'{value} → {ru}',f'{de} — {value}?']
        if alt:
            texts[:4]=[f'Не помню обозначение ноты {value} {de}. Подскажешь?',
                       f'Встретил в задании {value}. Какая это нота {ru}?',
                       f'А если {value} написать {de}, как получится?',
                       f'Как прочитать {value} {tag("SYSTEM","по-русски")}?']
    elif action=='check_answer':
        # Adjacent rows are generated from the same random state with opposite labels.
        correct=index%2==0
        if j in (0,2,4,6,8):
            h=pick(['D65','D43','D2','T6','S64','D6','T64','S6','D64'])
            task=ch_cmd(h,**context(k))
            ns=solve(task)['answer']
            target='root' if j in (2,6) else 'bass'
            proposal=ns[-task['inversion']] if (target=='root')==correct else ns[0]
            Q=tag('TARGET',CARDS[target]['ru'])
            H=chord(h)
            P=note(proposal,kind='PROPOSED_NOTE')
            text={0:f'В {K} у {H} {Q} — {P}, верно?',
                  2:f'Я решил, что у {H} в {K} {Q} — {P}. Так?',
                  4:f'Проверьте, правильно ли указан {Q} аккорда {H} в {K} — {P}.',
                  6:f'Верно ли, что {P} — {Q} аккорда {H} в {K}?',
                  8:f'{H} в {K}, {Q} {P}?'}[j]
            if alt:
                text=f'Для {H} в {K} я указал {P} как {Q}. Правильно?'
            reason='correct' if correct else 'bass_root'
        else:
            i=pick(['m2','M2','m3','M3','m6','M6','m7','M7'])
            task=interval(i,d,note=n)
            other_quality=i[0].swapcase()+i[1:]
            ns=solve(interval(i if correct else other_quality,d,note=n))['answer']
            target='full' if j in (1,5,9) else 'end'
            proposal=ns if target=='full' else ns[1]
            P=' – '.join(note(x,kind='PROPOSED_NOTE') for x in (ns if target=='full' else ns[1:]))
            Q=tag('TARGET','последний звук')
            I=iv(i)
            text={1:f'Я строю {I} {D} от {N}. У меня вышло {P}, правильно?',
                  3:f'Если строить {I} {D} от {N}, {Q} будет {P}?',
                  5:f'Проверьте ответ на задание «{I} {D} от {N}». Ответ ученика — {P}.',
                  7:f'Проверь {Q} интервала {I} от {N} {D}. Предложен {P}.',
                  9:f'{I}{D} от {N} = {P}, верно?'}[j]
            if alt:
                text=(f'От {N} {I} {D} выходит {P}. Я не ошибся?' if j==1 else
                      f'Проверишь? {I} от {N} {D}, у меня {Q} — {P}.')
            reason='correct' if correct else 'quality'
        return text,cmd(action,task=task,target=target,proposed=proposal),reason
    elif action=='list':
        if j in (0,4,8):
            seq=rng.sample(COMMON,rng.randint(2,5))
            vals=', '.join(map(iv,seq))
            command=as_list([interval(x,d,note=n) for x in seq])
            text={0:f'Мне надо от {N} взять {vals}. Все {D} и каждый раз от той же ноты.',
                  4:f'Постройте от ноты {N} {D} следующие интервалы по отдельности — {vals}.',
                  8:f'От {N} {D}, отдельно — {vals}'}[j]
        elif j in (1,5,9):
            seq=rng.sample(FUN,rng.randint(2,5))
            if j==5:
                seq.append(seq[0])
            vals=' – '.join(map(chord,seq))
            command=as_list([ch_cmd(x,**context(k)) for x in seq])
            text={1:f'Как расписать по нотам {vals} в {K}?',
                  5:f'В {K} запишите звуки каждого аккорда последовательности {vals}.',
                  9:f'{K} | {vals}'}[j]
        elif j in (2,6):
            ds=rng.sample(range(1,8),rng.randint(2,5))
            vals=', '.join(map(degree,ds))
            command=as_list([cmd('degree',**context(k),degree=x) for x in ds])
            text=f'А какие ноты у ступеней {vals} в {K}?' if j==2 else f'Укажите в {K} звуки на ступенях {vals}.'
        else:
            seq=rng.sample(TRIADS,3)
            vals=', '.join(map(chord,seq))
            command=as_list([ch_cmd(x,bass=n) for x in seq])
            text=f'Как взять {vals}, если у всех в басу {N}?' if j==3 else f'От общего баса {N} выпишите {vals}.'
        if alt:
            text=[f'Хочу свериться. Как построить {vals} по отдельности {D} от {N}?',
                  f'У меня такая последовательность в {K} — {vals}. Какие ноты в каждом аккорде?',
                  f'Как в {K} записать нотами вот эти ступени — {vals}?',
                  f'У всех аккордов бас {N}. Напишешь звуки каждого — {vals}?'][j]
        return text,command,None
    else:
        steps=[(pick(COMMON),pick(['up','down'])) for _ in range(rng.randint(2,5))]
        vals=step_text(steps,j not in (1,2,4,6))
        mark=tag('CHAIN','цепочку')
        label=tag('CHAIN','цепочка')
        texts=[f'Помоги с {tag("CHAIN","цепочкой")} от {N} — {vals}. Какие будут ноты?',
               f'Стартую с {N}, дальше {vals}. Каждый раз от предыдущего звука. Что получится?',
               f'Как записать {mark} с ноты {N}, если дальше {vals}?',
               f'Я начинаю с {N}. Дальше такая {label} — {vals}. Что записать по шагам?',
               f'Постройте интервальную {mark} от звука {N} — {vals}.',
               f'Запишите все звуки по порядку. Начало {N}, затем {label} {vals}.',
               f'Выполните переходы {vals}, начиная с {N}. Продолжайте от каждого полученного звука.',
               f'Дана {label} {vals}. Выпишите звуки, начиная от {N}.',
               f'{label} | {N} | {vals}',f'{N} → {vals} ({label})']
        if alt:
            texts[:4]=[f'Надо от {N} пройти такую {mark} — {vals}. Что получится?',
                       f'Если двигаться от {N} по шагам {vals}, какие ноты будут по пути?',
                       f'От звука {N} задали {mark} {vals}. Можешь расписать все ноты?',
                       f'Не получается {label}. Старт — {N}, потом {vals}. Поможешь?']
        command=chain(n,steps)
    return texts[j], command, reason


def generate():
    # Reserve legacy examples for regression only.
    for gold in map(json.loads,(ROOT/'data/gold-v1.jsonl').read_text(encoding='utf-8').splitlines()):
        COMMANDS.add(dump(gold['command']))
        SEEN.add(gold['text'])
    for a,action in enumerate(ACT):
        for j in range(10):
            fam=f'S{a:02d}-{j:02d}'
            size=2 if action=='check_answer' else 1
            for index in range(0,10,size):
                pair=f'{fam}-{index:02d}' if size==2 else None
                for attempt in range(500):
                    seed=f'{SEED}:{fam}:{index}:{attempt}'
                    examples=[example(action,j,index+z,random.Random(seed)) for z in range(size)]
                    if size==2 and any(dump(c) in COMMANDS or unpack(t)[0] in SEEN
                                       or mask(t) in MASKS and MASKS[mask(t)]!='train'
                                       for t,c,_ in examples):
                        continue
                    for z,(text,c,reason) in enumerate(examples):
                        if not put('generator',f'{fam}-{index+z:02d}',fam,text,c,STYLES[j],
                                   'synthetic',parent=fam,pair=pair,reason=reason):
                            assert size==1
                            break
                    else:
                        break
                else:
                    raise RuntimeError(f'Exhausted candidates {fam} {index}')


def write():
    stats={}
    manifest=[]
    for split in ['train','validation','test','diagnostic']:
        rows=[r for r in ROWS if r['split']==split]
        random.Random(SEED).shuffle(rows)
        data=''.join(dump(r)+'\n' for r in rows).encode()
        (OUT/f'{split}.jsonl').write_bytes(data)
        stats[split]=dict(count=len(rows),families=len({r['family_id'] for r in rows}),
                          sha256=hashlib.sha256(data).hexdigest(),
                          actions=Counter(r['command']['intent'] for r in rows),
                          sources=Counter(r['source'] for r in rows),
                          styles=Counter(r['style'] for r in rows),
                          clarify=sum('clarify' in r['result'] for r in rows),
                          entities=Counter(e['type'] for r in rows for e in r['entities']))
        manifest.extend((r['id'],split,r['family_id'],r['parent_id'],hashlib.sha256(dump(r).encode()).hexdigest()) for r in rows)
    (OUT/'stats.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    for name,header,rows in [('manifest','id split family_id parent_id sha256',manifest),
                             ('selection','source ref status retained_id',SOURCES)]:
        with (OUT/f'{name}.tsv').open('w',encoding='utf-8',newline='') as fp:
            tab=csv.writer(fp,delimiter='\t',lineterminator='\n')
            tab.writerow(header.split())
            tab.writerows(rows)
    print({k:v['count'] for k,v in stats.items()})


if __name__=='__main__':
    lozovaya()
    external()
    diagnostics()
    generate()
    write()
