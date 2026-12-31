"""Strict structured comparison, group uncertainty and counts of changed outputs."""
import csv,random,statistics,json
from collections import defaultdict
from bench_v2 import get_rows,DEST
from score import score,spans,exact


def read(split,method):
    rows=get_rows(split)
    pred=list(map(json.loads,(DEST/f'{split}-{method}.jsonl').read_text().splitlines()))
    assert [r['id'] for r in rows]==[p['id'] for p in pred]
    return list(zip(rows,pred))


def dump(name,records):
    if not records:return
    with (DEST/f'{name}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def main():
    summary=[]; errors=[]; counts=[]; effects=[]
    for path in sorted(DEST.glob('*-*.jsonl')):
        split,name=path.stem.split('-')
        pairs=read(split,name)
        s=score(split,name,pairs)
        s['frame']=None
        if 'entities' in pairs[0][1]:
            s['frame']=round(100*statistics.mean(
                r['command']['intent']==p['command']['intent'] and spans(r)==spans(p)
                for r,p in pairs),2)
        summary.append(s)
        bins=defaultdict(list)
        for r,p in pairs:
            ok=exact(r['result'],p['result'])
            action=r['command']['intent']
            for key in ('source/'+r['source'],'intent/'+action,'exposure/'+r.get('exposure','v1')):
                bins[key].append(ok)
            if not ok:
                errors.append(dict(split=split,method=name,id=r['id'],gold=action,
                    predicted=p.get('command',{}).get('intent'),invalid=p.get('invalid',False)))
        for key,vals in sorted(bins.items()):
            counts.append(dict(split=split,method=name,group=key,n=len(vals),correct=sum(vals)))
        if name=='candidate' or not (DEST/f'{split}-candidate.jsonl').exists():continue
        groups=defaultdict(list)
        wins=losses=0
        for (r,p),(_,q) in zip(read(split,'candidate'),pairs):
            d=int(exact(r['result'],p['result']))-int(exact(r['result'],q['result']))
            groups[r['family_id']].append(d)
            wins+=d>0
            losses+=d<0
        rng=random.Random(42)
        g=[(sum(x),len(x)) for x in groups.values()]
        draws=[]
        for _ in range(5000):
            delta,n=zip(*rng.choices(g,k=len(g)))
            draws.append(100*sum(delta)/sum(n))
        draws.sort()
        effects.append(dict(split=split,baseline=name,groups=len(g),wins=wins,losses=losses,
                            low=round(draws[124],2),high=round(draws[4874],2)))
    for k,data in [('scores',summary),('errors',errors),('slices',counts),('paired',effects)]:
        dump(k,data)


if __name__=='__main__':main()
