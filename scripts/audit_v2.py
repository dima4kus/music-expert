"""Audit the entire benchmark, including the representation actually seen by RuBERT."""
import csv,hashlib,json,re,sys
from collections import Counter
from pathlib import Path
import build_dataset as b
from bench_v2 import get_rows,DATA
from typed import view
sys.path.insert(0,str(b.ROOT/'tests'))
from test_dataset import expected

SPLITS=('fit','validation','diagnostic','test','transfer','school','challenge')


def check():
    stats={}; signatures={}; manifest=[]; atoms=set()
    for split in SPLITS:
        rows=get_rows(split)
        actions=Counter()
        overlap=components=shared_rows=0
        for r in rows:
            text=r['text']; c=r['command']
            normalized=list(b.normalize_entities(text,r['entities']))
            assert all('value' in e and e['text']==text[e['start']:e['end']] for e in normalized)
            b.check_values(c,normalized)
            assert b.dump(expected(c))==b.dump(r['result'])==b.dump(b.solve(c)),r['id']
            signature=text
            for e in reversed(r['entities']):
                signature=signature[:e['start']]+' '+e['type']+' '+signature[e['end']:]
            assert re.sub('[^а-яa-z0-9_]+',' ',signature.lower()).strip()==r['template']
            typed=re.sub('[^а-яa-z0-9]+',' ',view(text)[0].lower()).strip()
            for field,value in [('id',r['id']),('parent',r['parent_id']),('family',r['family_id']),
                                ('mask',r['template']),('text',text),('command',b.dump(c)),
                                ('projected',typed)]:
                sig=(field,value)
                if field=='projected' and split!='fit':
                    assert signatures.get(sig)!='fit',(split,r['id'],sig)
                else:
                    assert signatures.setdefault(sig,split)==split,(split,r['id'],sig)
            parts=[b.dump(i) for i in c.get('items',[c])]
            if split=='fit':atoms.update(parts)
            else:
                hit=sum(x in atoms for x in parts)
                overlap+=hit
                shared_rows+=int(hit>0)
                components+=len(parts)
            actions[c['intent']]+=1
            manifest.append((split,r['id'],r['parent_id'],r['family_id'],r['source'],
                             c['intent'],hashlib.sha256(b.dump(r).encode()).hexdigest()))
        assert len({r['text'] for r in rows})==len(rows)
        assert len({r['id'] for r in rows})==len(rows)
        stats[split]=dict(n=len(rows),actions=actions,templates=len({r['template'] for r in rows}),
            families=len({r['family_id'] for r in rows}),parents=len({r['parent_id'] for r in rows}),
            spans=sum(len(r['entities']) for r in rows),components_compared=components,
            seen_components=overlap,rows_with_seen_components=shared_rows)
    return stats,manifest


if __name__=='__main__':
    stats,manifest=check()
    with (DATA/'manifest.tsv').open('w',newline='') as f:
        csv.writer(f,delimiter='\t',lineterminator='\n').writerows(
            [('split','id','parent','family','source','action','sha256'),*manifest])
    (DATA/'audit.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
    print(stats['school'],stats['challenge'])
