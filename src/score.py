"""Recompute strict scores from saved predictions. No model dependencies."""
import csv,math,random,re,statistics as st
from collections import defaultdict
from corpus import Path,json,rows

root=Path('results')
def exact(x,y):
    return json.dumps(x,sort_keys=True)==json.dumps(y,sort_keys=True)

def spans(r):
    return {(e['start'],e['end'],e['type']) for e in r['entities']}

def read(split,name):
    gold=rows(split)
    pred=list(map(json.loads,(root/f'{split}-{name}.jsonl').open()))
    assert [r['id'] for r in gold]==[p['id'] for p in pred]
    return list(zip(gold,pred))

def pct(x):
    return round(100*x,2)

def score(split,name,pairs):
    n=len(pairs)
    y=[r['command']['intent'] for r,p in pairs]
    z=[p.get('command',{}).get('intent') for r,p in pairs]
    times=sorted(p['ms'] for r,p in pairs)
    correct=sum(exact(r['result'],p['result']) for r,p in pairs)
    result=dict(split=split,method=name,n=n,correct=correct,answer=pct(correct/n),
        intent=None,macro=None,slot=None,command=None,median=round(st.median(times),3),
        p95=round(times[math.ceil(.95*n)-1],3),cold=round(pairs[0][1]['cold'],3),
        rssMiB=round(max(p['rss']/(1048576 if p['platform']=='Darwin' else 1024) for r,p in pairs),1),
        tokens=sum(p.get('input_tokens',0)+p.get('output_tokens',0) for r,p in pairs))
    if name not in ('q1','q2'):
        result.update(intent=pct(sum(a==b for a,b in zip(y,z))/n),
            macro=pct(st.mean(2*sum(a==b==k for a,b in zip(y,z))/(y.count(k)+z.count(k)) for k in sorted(set(y)))),
            command=pct(sum(exact(r['command'],p.get('command')) for r,p in pairs)/n))
    if 'entities' in pairs[0][1]:
        result['slot']=pct(2*sum(len(spans(r)&spans(p)) for r,p in pairs)/sum(len(spans(r))+len(spans(p)) for r,p in pairs))
    return result

def compare(split,name):
    groups=defaultdict(list)
    gain=loss=0
    for (r,p),(_,q) in zip(read(split,'hybrid'),read(split,name)):
        delta=int(exact(r['result'],p['result']))-int(exact(r['result'],q['result']))
        groups[r['family_id']].append(delta)
        gain+=delta>0
        loss+=delta<0
    rng=random.Random(42)
    g=list(groups.values())
    samples=sorted(sum(map(sum,x))/sum(map(len,x)) for x in (rng.choices(g,k=len(g)) for _ in range(5000)))
    return dict(split=split,baseline=name,groups=len(g),gain=gain,loss=loss,lo=pct(samples[124]),hi=pct(samples[4874]))

def write(name,data):
    if data:
        with (root/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0])
            w.writeheader()
            w.writerows(data)

def main():
    summary=[]; slices=[]; errors=[]; diff=[]
    for path in sorted(root.glob('*-*.jsonl')):
        split,name=path.stem.split('-')
        if split=='fit':continue
        pairs=read(split,name)
        summary.append(score(split,name,pairs))
        groups=defaultdict(list)
        for r,p in pairs:
            ok=exact(r['result'],p['result'])
            if not ok:errors.append(dict(split=split,method=name,id=r['id'],error=
                'format' if p.get('invalid') else 'answer' if name in ('q1','q2') else
                'intent' if p.get('command',{}).get('intent')!=r['command']['intent'] else 'arguments'))
            for k in ['action/'+r['command']['intent'],'style/'+r.get('style','unknown'),
                      'short/'+str(bool(re.search(r'[A-Za-zА-Яа-я][. ]?\d|[↑↓]',r['text'])))]:
                groups[k].append(ok)
        for k,g in groups.items():slices.append(dict(split=split,method=name,group=k,n=len(g),correct=sum(g)))
        if split in ('test','transfer') and name!='hybrid':diff.append(compare(split,name))
    for file,data in [('scores',summary),('slices',slices),('errors',errors),('paired',diff)]:write(file+'.csv',data)

if __name__=='__main__':main()
