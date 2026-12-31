"""Reconstruct local review adaptations from source parameters. No trained models."""
import re, json, csv, sys, hashlib, random, unicodedata
from pathlib import Path
from collections import Counter
import build_dataset as b
from build_dataset import (key,form,direction,degree,context,note,iv,tag,cmd,chord,
                           scale,interval,ch_cmd,chain,as_list,dump)
from corpus import rows
sys.path.insert(0,str(b.ROOT/'tests'))
from test_dataset import expected,structure,move

OUT=b.ROOT/'data/dataset-v2'
OUT.mkdir(exist_ok=True)
records=[]
drops=[]
used={}
family={}
def canonical(text):
    return ' '.join(unicodedata.normalize('NFKC',text).lower().replace('ё','е').split())

def signatures(text, command, template):
    return [('text',canonical(text)),('command',dump(command)),('template',canonical(template))]

def masked(r):
    s=r['text']
    for e in reversed(r['entities']):
        s=s[:e['start']]+' '+e['type']+' '+s[e['end']:]
    return re.sub(r'[^а-яa-z0-9_]+',' ',s.lower()).strip()

old=[r for split in ('train','validation','test','diagnostic') for r in rows(split)]
old+=list(map(json.loads,(b.ROOT/'data/gold-v1.jsonl').read_text().splitlines()))
for r in old:
    for sig in signatures(r['text'],r['command'],masked(r)):
        used[sig]=('v1',str(r['id']))

def add(src,ref,group,marked,c,reason='fragment',parent=None):
    text,spans=b.unpack(marked)
    split='challenge' if src=='contrast' else 'school'
    rid=src+'-'+ref
    sigs=signatures(text,c,b.mask(marked))
    for sig in sigs:
        if sig in used:
            where,other=used[sig]
            if sig[0]=='template' and where==split:
                continue
            drops.append((rid,sig[0],where,other))
            return False
    for sig in sigs:used[sig]=(split,rid)
    assert rid not in family
    family[rid]=group
    normalized=list(b.normalize_entities(text,spans))
    assert all('value' in e for e in normalized),(text,normalized)
    b.check_values(c,normalized)
    ans=expected(c)
    assert ans==b.solve(c),(text,ans,b.solve(c))
    size=len(c.get('items',c.get('steps',[1])))
    row=dict(id=rid,source=src,source_ref=ref,family_id=src+'-'+group,
             parent_id=src+'-'+(parent or ref.split('.')[0]),split=split,
             exposure='fresh' if src in ('nn','ilim','volga') else
                      'synthetic' if src=='contrast' else 'preview',
             text=text,entities=spans,command=c,result=ans,template=b.mask(marked),
             origin='synthetic' if src=='contrast' else 'adaptation',
             rights='original_ai' if src=='contrast' else 'local_review',
             review_status='automatic',case=reason,operations=size,
             difficulty='составное' if size>1 or 'task' in c else 'простое',
             style='разговорный' if src=='contrast' else 'учебный')
    records.append(row)
    return True


def one(items):
    return items[0] if len(items)==1 else as_list(items)

def scales(k,fs):
    return [scale(k,f,d) for f in fs for d in (['up','down'] if f=='melodic' else ['up'])]

def forms(fs):
    return ' и '.join(form(f,'а') for f in fs)

N,H,M=b.FORMS
def nizhny():
    # Tickets 1–10, tasks 1/2 (scales only), task 3 (one group per start).
    tasks=[
    ('F#- nh A+ n','D m2 m3 M6','B P4 m6 m7'),
    ('C- hm Eb+ n','Eb m3 P4 M6','C M2 P5 m7'),
    ('E+ n C#- nh','F M2 P5 M7','G P4 m3 m7'),
    ('Ab+ n F- nhm','D# M2 P4 m7','A m3 P5 m6'),
    ('G#- hm B+ n','G M2 P5 m6','Bb m3 P5 M7'),
    ('Db+ n Bb- hm','F# M2 P4 m6','Db m3 P5 m7'),
    ('B+ n B- hm','C# m2 P5 M7','A m3 P4 P5'),
    ('Bb- nh Bb+ n','B M3 P4 m6','Ab m2 P4 m6'),
    ('E+ n E- hm','D# m2 P4 m6','G# M3 P5 M6'),
    ('F- hm F+ n','A m3 P5 m7','Ab M2 P5 m7')]
    for j,(gs,up,down) in enumerate(tasks,1):
        a,x,bk,y=gs.split()
        for i,(k,code) in enumerate([(a,x),(bk,y)],1):
            fs=[dict(n=N,h=H,m=M)[z] for z in code]
            desc={'n':'','nhm':' трех видов'}.get(code,' '+forms(fs)+' видов')
            add('nn',f'{j}.{i}','tickets','Запишите гамму '+key(k)+desc+'.',one(scales(k,fs)),
                'parallel_name_resolved' if j>=9 and i==2 else 'scale_part')
        for d,g in [('up',up),('down',down)]:
            n,*ivs=g.split()
            add('nn',f'{j}.3.{d}','tickets',f'От звука {note(n)} выпишите {direction(d)} '+', '.join(iv(v) for v in ivs)+'.',
                as_list([interval(v,d,note=n) for v in ivs]),'interval_part')

def ilim():
    # All gamma tasks and complete in-scope chord sequences on pp. 4–7.
    for j,spec in enumerate(['E+','A+ A-h','B-h','D+','G+ G-n','C-h C+','E+',
                             'D-h D+n','G-m','Bb+','A+','B-n B-h','D+','C+ C-n'],1):
        strings=[]; items=[]
        for i,s in enumerate(spec.split()):
            k=s.rstrip('nhm')
            f={'n':N,'h':H,'m':M}.get(s[-1],N)
            label=key(k,de=True)+(' ('+form(f)+')' if s!=k else '')
            if ' ' in spec:
                d=['up','down'][i]
                label=direction(d)+' '+label
                items.append(scale(k,f,d))
            else:items.extend(scales(k,[f]))
            strings.append(label)
        add('ilim',f'{j}.1','tickets','Записать гамму — '+', '.join(strings)+'.',one(items),'scale')
    for j,k,series in [(2,'A-','T53 T6 D43 T53 S64 T53'),(3,'B-','T53 T6 S53 D2 T6 D64 T53'),
                       (4,'D+','T53 T64 D7 T53 D65 T53'),(5,'G-','T53 T64 S6 D7 T53 S64 T53'),
                       (6,'C+','T53 T64 D7 D65 T53 S64 T53'),(9,'G-','T53 T64 S6 T64 D7 T53'),
                       (11,'A+','T53 S64 D43 T53 T6 S53 D2 T6 T53'),
                       (14,'C-','T53 T6 S53 T6 D64 D43 T53')]:
        ctx=context(k)
        label=key(k,de=True)
        if j in (2,3):
            ctx['form']=H
            label=form(H,'е')+' '+label
        add('ilim',f'{j}.3','tickets','В '+label+' запишите последовательность '+ ' – '.join(chord(z) for z in series.split()),
            as_list([ch_cmd(z,**ctx) for z in series.split()]),'functions')

def volga():
    for i,k in enumerate(['Bb+','B-','D+','D-','A+','C-'],1):
        f=H if k.endswith('-') else N
        label=key(k)+(' '+form(H) if f==H else '')
        add('volga',f'{i}.1','exam','Выпишите гамму '+label+'.',scale(k,f,'up'),'scale')
        seq='T53 T6 T64 S53 S6 S64 D53 D6 D64'.split()
        add('volga',f'{i}.2.chords','exam','В '+key(k,'е')+' выпишите '+', '.join(chord(z) for z in seq)+'.',
            as_list([ch_cmd(z,**context(k)) for z in seq]),'triads')
        ds=[1,5,2,4,3,7,1]
        loc=(form(f,'е')+' ' if f==H else '')+key(k,'е')
        add('volga',f'{i}.2.steps','exam','Для пения в '+loc+' запишите ступени '+', '.join(degree(n) for n in ds)+'.',
            as_list([cmd('degree',**context(k),degree=n,**({'form':H} if f==H else {})) for n in ds]),'degree_without_register')

def preview():
    for i,k,fs in [(1,'Ab+',[N,H]),(2,'F#-',[N,H,M]),(5,'G#-',[N,H,M]),
                   (6,'Eb+',[N,H]),(7,'D#-',[N,H]),(8,'B+',[N,H]),(10,'Db+',[N,H])]:
        desc='трех видов' if len(fs)==3 else forms(fs)+' вида'
        add('odin',f'{i}.1','scales',f'Выпишите гамму {key(k,de=True)} {desc}.',as_list(scales(k,fs)),'scale')
    for i,ks in enumerate(['Bb+','D+','D+ B-','Bb+ G-','B+ G#-','Ab+ F-'],1):
        add('irk',str(i),'scales','Напишите гамму '+', '.join(key(k) for k in ks.split())+'.',
            one([scale(k,N,'up') for k in ks.split()]),'default_natural')

def save():
    for split in ('school','challenge'):
        data=[r for r in records if r['split']==split]
        if not data:continue
        print(split,len(data),Counter(r['source'] for r in data),Counter(r['command']['intent'] for r in data))
        (OUT/(split+'.jsonl')).write_text(''.join(dump(r)+'\n' for r in data))
    with (OUT/'exclusions.csv').open('w',newline='') as f:
        csv.writer(f,lineterminator='\n').writerows([('id','key','other_split','duplicate_of'),*drops])

def challenge():
    """Two paraphrase families per action. Reject collisions before scoring."""
    rng=random.Random(30122026)
    pick=rng.choice
    keys='C+ D+ E+ F+ G+ A+ B+ Bb+ Db+ Eb+ Ab+ F#+ C- D- E- F- G- A- B- Bb- C#- F#- G#-'.split()
    sounds='C D E F G A B Bb Eb Ab Db F# C# G#'.split()
    intervals='m2 M2 m3 M3 P4 P5 m6 M6 m7 M7 A4 d5'.split()
    for a in b.ACT:
        for j in range(2):
            kept=0
            for attempt in range(5000):
                k,n,d=pick(keys),pick(sounds),pick(['up','down'])
                i,f,g=pick(intervals),pick([N,H,M]),rng.randint(1,7)
                K=key(k,'е',bool(j)); D=direction(d); X=note(n); I=iv(i)
                h=pick('T53 T6 T64 S53 S6 S64 D53 D6 D64 D7 D65 D43 D2'.split())
                if a=='build_interval':
                    text=[f'Как мне от {X} отложить {I} {D} для зачёта?',
                          f'Нужен интервал {I} от {X}. В какую ноту попаду, если идти {D}?'][j]
                    c=interval(i,d,note=n)
                elif a=='build_chord':
                    text=[f'Мне для аккомпанемента нужен {chord(h)} в {K}. Из чего он состоит?',
                          f'На занятии разбирали {K}. Распишешь {chord(h)} по звукам?'][j]
                    c=ch_cmd(h,**context(k))
                elif a=='degree':
                    text=[f'В {K} на месте {degree(g)} ступени какой звук поставить?',
                          f'Не помню, как звучит {degree(g)} ступень в {K}.'][j]
                    c=cmd(a,degree=g,**context(k))
                elif a=='build_scale':
                    text=[f'Диктую задание. Гамма {key(k)}, вид {form(f)}, движение {D}.',
                          f'Для разминки хочу сыграть {form(f)} {K} {D}. Что за ноты?'][j]
                    c=scale(k,f,d)
                elif a=='identify_interval':
                    m=move(n,i,d)
                    if len(m)>2:continue
                    text=[f'Поём от {X} {D} до ноты {note(m)}. Что за расстояние?',
                          f'Звуки {X} и {note(m)}, второй беру {D}. Назовите интервал.'][j]
                    c=cmd(a,notes=[n,m],direction=d)
                elif a=='identify_chord':
                    kind=pick(['major','minor','diminished','dominant_seventh'])
                    ns=structure(n,kind,rng.randrange(4 if kind=='dominant_seventh' else 3))
                    if max(map(len,ns))>2:continue
                    label=', '.join(map(note,ns))
                    text=[f'Как называется созвучие {label}? Первым записан бас.',
                          f'Разберите аккорд {label}, порядок от нижнего звука.'][j]
                    c=cmd(a,notes=ns)
                elif a=='convert':
                    k=pick([x+m for x in b.NOTES if len(x)<=2 for m in ['+','-']])
                    if j:
                        text=f'Встретил {key(k,de=True)}. Напишите название '+tag('SYSTEM','слогами')+'.'
                    else:
                        text=f'Как мне подписать {key(k)} '+tag('SYSTEM','буквами')+' в дневнике?'
                    c=cmd(a,to='ru' if j else 'de',**context(k))
                elif a=='check_answer':
                    task=interval(i,d,note=n)
                    proposal=move(n,i,d) if kept%2==0 else n
                    if len(proposal)>2:continue
                    p=note(proposal,kind='PROPOSED_NOTE')
                    text=[f'Проверь, от {X} {I} {D}, '+tag('TARGET','последний звук')+f' {p}.',
                          f'Я взял {I} {D} от {X}. '+tag('TARGET','Последний звук')+f' у меня {p}, так ли это?'][j]
                    c=cmd(a,task=task,target='end',proposed=proposal)
                elif a=='list':
                    nums=rng.sample(range(1,8),4)
                    vals=', '.join(map(degree,nums))
                    text=[f'Подпишите ступени {vals} для упражнения в {K}.',
                          f'Учу {K}. Какие ноты соответствуют ступеням {vals}?'][j]
                    c=as_list([cmd('degree',**context(k),degree=v) for v in nums])
                else:
                    steps=[(pick(intervals),pick(['up','down'])) for _ in range(3)]
                    c=chain(n,steps)
                    try:
                        expected(c)
                    except AssertionError:  # independent arithmetic rejects triple signs
                        continue
                    label=b.step_text(steps,bool(j))
                    text=[f'От {X} продолжаю '+tag('CHAIN','цепочку')+f' {label}. Где окажусь на каждом шаге?',
                          tag('CHAIN','Цепочка')+f' для разминки от {X}. Ходы {label}. Какие ноты сыграть?'][j]
                if not any(len(n)>3 for n in re.findall('[A-G][#b]+',dump(expected(c)))):
                    group=f'{a}-{j}'
                    if add('contrast',f'{group}.{attempt}',group,text,c,'new_template'):
                        kept+=1
                if kept==10:break
            assert kept==10,(a,j,kept)


if __name__=='__main__':
    nizhny(); ilim(); volga(); preview()
    challenge()
    save()
