"""Independent arithmetic checks of v1 answers. No music21, solver or generator imports."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import re
import unittest

DATA = Path(__file__).resolve().parents[1] / 'data'
ROOT = DATA/'dataset-v1'
LETTERS = 'CDEFGAB'
MAJOR = [0,2,4,5,7,9,11,12]
MINOR = [0,2,3,5,7,8,10,12]
CHORDS = {'major':[0,4,7], 'minor':[0,3,7], 'diminished':[0,3,6],
          'augmented':[0,4,8], 'dominant_seventh':[0,4,7,10]}
DE = dict(zip(LETTERS,'C D E F G A H'.split()))
RU = dict(zip(LETTERS,'до ре ми фа соль ля си'.split()))


def read(name):
    return [json.loads(s) for s in name.read_text(encoding='utf8').splitlines()]


def pc(n):
    return MAJOR[LETTERS.index(n[0])]+n.count('#')-n.count('b')


def offset(n, letters, halfsteps):
    letter=LETTERS[(LETTERS.index(n[0])+letters)%7]
    delta=(pc(n)+halfsteps-pc(letter)+6)%12-6
    assert abs(delta)<=2
    return letter+('#'*delta if delta>=0 else 'b'*(-delta))


def move(n, code, d):
    count=int(code[1])-1
    quality=code[0]
    change={'A':1,'d':-1 if count in (0,3,4,7) else -2,'m':-1,'M':0,'P':0}
    sign=1 if d=='up' else -1
    return offset(n,sign*count,sign*(MAJOR[count]+change[quality]))


def sound(c,j):
    minor=c['mode']=='minor'
    gap=(MINOR if minor else MAJOR)[j-1]
    form=c.get('form')
    if form=='harmonic':
        gap+=int(minor and j==7)-int(not minor and j==6)
    if form=='melodic' and j in (6,7):
        if minor and c['direction']=='up':
            gap+=1
        if not minor and c['direction']=='down':
            gap-=1
    return offset(c['key'],j-1,gap)


def structure(root,kind,inv):
    ns=[offset(root,2*j,s) for j,s in enumerate(CHORDS[kind])]
    return ns[inv:]+ns[:inv]


def convert(n, language):
    if language=='ru':
        return RU[n[0]]+{'':'','#':'-диез','b':'-бемоль','##':'-дубль-диез','bb':'-дубль-бемоль'}[n[1:]]
    word=DE[n[0]]+'is'*n.count('#')+'es'*n.count('b')
    return word.replace('Ees','Es').replace('Aes','As') if word!='Hes' else 'B'


def reference(c):
    a=c['intent']
    if a=='list':
        return [reference(x) for x in c['items']]
    if a=='chain':
        ns=[c['note']]
        for step in c['steps']:
            ns.append(move(ns[-1],step['interval'],step['direction']))
        return ns
    if a=='build_scale':
        return [sound(c,j) for j in (range(1,9) if c['direction']=='up' else range(8,0,-1))]
    if a=='degree':
        return sound(c,c['degree'])
    if a=='build_interval':
        return [c['note'] if 'note' in c else sound(c,c['degree']),
                move(c['note'] if 'note' in c else sound(c,c['degree']),c['interval'],c['direction'])]
    if a=='build_chord':
        name=c['chord']
        inv=c['inversion']
        if name in ('T','S','D'):
            root=sound(c,{'T':1,'S':4,'D':5}[name])
            name='major' if name=='D' else c['mode']
        elif 'root' in c:
            root=c['root']
        elif 'bass' in c:
            root=offset(c['bass'],-2*inv,-CHORDS[name][inv])
        else:
            root=sound(c,c.get('degree',5))
        return structure(root,name,inv)
    if a=='identify_interval':
        n,m=c['notes']
        sign=1 if c['direction']=='up' else -1
        j=sign*(LETTERS.index(m[0])-LETTERS.index(n[0]))%7
        delta=sign*(pc(m)-pc(n))%12-MAJOR[j]
        quality=({0:'P',1:'A',-1:'d'} if j in (0,3,4) else {0:'M',-1:'m',1:'A',-2:'d'})[delta]
        return quality+str(j+1)
    if a=='identify_chord':
        ns=c['notes']
        found=[]
        for kind,gaps in CHORDS.items():
            if len(gaps)!=len(ns):
                continue
            for inv in range(len(ns)):
                root=ns[-inv]
                if all(n[0]==LETTERS[(LETTERS.index(root[0])+2*j)%7] and
                       (pc(n)-pc(root))%12==gaps[j] for j,n in enumerate(ns[-inv:]+ns[:-inv])):
                    found.append(dict(chord=kind,inversion=inv))
        assert len(found)==1,found
        return found[0]
    if a=='convert':
        name=convert(c.get('note',c.get('key')),c['to'])
        if 'mode' in c:
            major=c['mode']=='major'
            name+=((' мажор' if major else ' минор') if c['to']=='ru' else ('-dur' if major else '-moll'))
        return name
    if a=='check_answer':
        expected=reference(c['task'])
        if c['target']!='full':
            at={'bass':0,'end':-1,'root':-c['task'].get('inversion',0)}
            expected=expected[at[c['target']]]
        return expected==c['proposed']
    raise ValueError(a)


def expected(c):
    a=c['intent']
    if (a=='build_interval' and 'note' in c and 'direction' not in c or
        a=='degree' and c.get('form')=='melodic' and c['degree']>=6 and 'direction' not in c):
        return {'clarify':['direction']}
    if a=='build_chord' and not {'bass','root','key'}.intersection(c):
        return {'clarify':['key','mode']}
    if a=='identify_interval' and c['notes'][0][0]==c['notes'][1][0]:
        return {'clarify':['steps']}
    return {'answer':reference(c)}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats=json.loads((ROOT/'stats.json').read_text())
        cls.rows=[r for s in cls.stats for r in read(ROOT/(s+'.jsonl'))]

    def test_answers(self):
        for r in self.rows:
            with self.subTest(id=r['id']):
                self.assertEqual(expected(r['command']),r['result'])

    def test_offsets_and_roles(self):
        for r in self.rows:
            c=r['command']
            previous=0
            pieces=[]
            proposed=[]
            for e in r['entities']:
                start,end=e['start'],e['end']
                self.assertTrue(previous<=start<end<=len(r['text']))
                self.assertEqual(r['text'][start:end],e['text'])
                pieces.extend([r['text'][previous:start], ' '+e['type']+' '])
                if e['type']=='PROPOSED_NOTE':
                    proposed.append(e['text'])
                previous=end
            pieces.append(r['text'][previous:])
            self.assertEqual(r['template'],re.sub('[^а-яa-z0-9_]+',' ',''.join(pieces).lower()).strip())
            self.assertEqual(c['intent']=='check_answer',bool(proposed))
            if proposed:
                values=c['proposed'] if isinstance(c['proposed'],list) else [c['proposed']]
                self.assertEqual(proposed,[convert(x,'ru') for x in values])

    def test_check_targets(self):
        for r in self.rows:
            c=r['command']
            if c['intent']!='check_answer':
                continue
            targets=[e['text'] for e in r['entities'] if e['type']=='TARGET']
            labels={'root':['основной тон'],'bass':['бас'],'end':['последний звук'],'full':[]}
            self.assertEqual(targets,labels[c['target']],r['id'])
            self.assertEqual(c['target']=='full',isinstance(c['proposed'],list),r['id'])

    def test_splits(self):
        gold=read(DATA/'gold-v1.jsonl')
        by_key=defaultdict(set)
        for r in self.rows:
            for field in ('family_id','parent_id','template','source'):
                by_key[field,r[field]].add(r['split'])
            if r['origin']=='synthetic':
                self.assertEqual(r['split'],'train')
        self.assertEqual(max(map(len,by_key.values())),1)
        for field in ('id','text','command'):
            distinct=lambda rows:{json.dumps(r[field],sort_keys=True,ensure_ascii=False) for r in rows}
            self.assertEqual(len(distinct(self.rows)),len(self.rows))
            self.assertFalse(distinct(self.rows)&distinct(gold))
        def clean(t):
            return re.sub(r'\W','',t.replace('ё','е').replace('♭','b').replace('♯','#').replace('#','sharp').replace('↑','вверх').replace('↓','вниз'))
        splits=defaultdict(set)
        for r in self.rows:
            splits[clean(r['text'])].add(r['split'])
        self.assertEqual(max(map(len,splits.values())),1)

    def test_manifest(self):
        with (ROOT/'manifest.tsv').open() as f:
            manifest=list(csv.DictReader(f,delimiter='\t'))
        self.assertEqual(len(manifest),len(self.rows))
        for s,stats in self.stats.items():
            raw=(ROOT/(s+'.jsonl')).read_bytes()
            self.assertEqual(stats['sha256'],digest(raw))
            self.assertEqual(stats['count'],len(raw.splitlines()))
            self.assertEqual(stats['actions'],Counter(x['command']['intent'] for x in self.rows if x['split']==s))
        for r,m in zip(self.rows,manifest):
            self.assertEqual(m['sha256'],digest(json.dumps(r,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()))
            self.assertTrue(all(r[k]==m[k] for k in ('id','split','family_id','parent_id')))

    def test_balance(self):
        synth=[r for r in self.rows if r['origin']=='synthetic']
        self.assertEqual(sorted(Counter(r['command']['intent'] for r in synth).values()),[100]*10)
        self.assertEqual(len({r['command']['interval'] for r in synth if r['command']['intent']=='build_interval'}),27)
        pairs=defaultdict(list)
        for r in synth:
            if r.get('pair_id'):
                pairs[r['pair_id']].append(r)
        self.assertEqual(len(pairs),50)
        for p,q in pairs.values():
            self.assertEqual(p['command']['task'],q['command']['task'])
            self.assertEqual(p['command']['target'],q['command']['target'])
            self.assertNotEqual(p['result'],q['result'])


if __name__=='__main__':
    unittest.main()
