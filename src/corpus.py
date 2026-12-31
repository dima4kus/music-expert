import json
from pathlib import Path


def rows(split):
    path = Path('data/dataset-v1') / (('train' if split in ('fit','transfer') else split)+'.jsonl')
    data = list(map(json.loads, path.open()))
    def held(r):
        return r['origin']=='synthetic' and r['family_id'].endswith(('-03','-08'))
    if split in ('fit','transfer'):
        return [r for r in data if held(r)==(split=='transfer')]
    return data


if __name__=='__main__':
    a,b = rows('fit'),rows('transfer')
    for key in ['family_id','template','text','command','parent_id']:
        values=lambda data:{json.dumps(r[key],sort_keys=True) for r in data}
        overlap=values(a)&values(b)
        print(key,len(overlap))
        assert not overlap
    print(len(a),len(b))
