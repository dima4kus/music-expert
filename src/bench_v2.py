"""Benchmark only. Model input never includes the row or its metadata."""
import time
start=time.perf_counter()
import sys, platform, resource, json
from pathlib import Path
from corpus import rows

DEST=Path('results/v2')
DATA=Path('data/dataset-v2')


def get_rows(split):
    if split in ('school','challenge'):
        return list(map(json.loads,(DATA/(split+'.jsonl')).read_text().splitlines()))
    return rows(split)


def run(method,splits):
    if method=='qwen':
        from qwen import Qwen
        model=Qwen()
        methods={f'q{i}':lambda t,i=i:model.predict(t,i) for i in range(1,5)}
    elif method in ('candidate','grammar','typed'):
        from typed import model
        methods={method:model(method)}
    else:
        from pipeline import predictor
        methods={method:predictor(method)}
    cold=time.perf_counter()-start
    for split in splits:
        for name,fn in methods.items():
            path=DEST/f'{split}-{name}.jsonl'
            with path.with_suffix('.tmp').open('w') as f:
                for r in get_rows(split):
                    t=time.perf_counter()
                    out=fn(r['text'])
                    out.update(id=r['id'],ms=(time.perf_counter()-t)*1000,cold=cold,
                               rss=resource.getrusage(0).ru_maxrss,platform=platform.system())
                    print(json.dumps(out,ensure_ascii=False),file=f,flush=True)
            path.with_suffix('.tmp').replace(path)


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:])
