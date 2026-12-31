"""Sensitivity to seen subcommands, repeated templates and source size."""
import json, statistics
from collections import defaultdict
from bench_v2 import DEST,get_rows
from score_v2 import read,exact,dump

def parts(r):
    c=r['command']
    return {json.dumps(x,sort_keys=True) for x in c.get('items',[c])}

seen=set.union(*(parts(r) for r in get_rows('fit')))
out=[]
for file in sorted(DEST.glob('school-*.jsonl')):
    name=file.stem.split('-')[1]
    groups=defaultdict(list)
    for r,p in read('school',name):
        ok=exact(r['result'],p['result'])
        for key in ['seen' if parts(r)&seen else 'novel',r['exposure'],
                    'source:'+r['source'],'family:'+r['family_id'],'mask:'+r['template']]:
            groups[key].append(ok)
    row={'method':name}
    for k in ('novel','seen','fresh','preview'):
        row[k]=f'{sum(groups[k])}/{len(groups[k])}'
    for key in ('source','mask'):
        row[key+'_macro']=round(100*statistics.mean(statistics.mean(v) for k,v in groups.items()
                                                if k.startswith(key+':')),2)
    out.append(row)
dump('robustness',out)
