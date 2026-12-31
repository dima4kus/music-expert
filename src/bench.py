import time
start=time.perf_counter()
import sys,resource,json,platform
from corpus import rows

def run(name,split,fn,cold):
    with open(f'results/{split}-{name}.jsonl','w') as f:
        for r in rows(split):
            t=time.perf_counter()
            out=fn(r['text'])
            out.update(id=r['id'],ms=(time.perf_counter()-t)*1000,cold=cold,
                rss=resource.getrusage(0).ru_maxrss,platform=platform.system())
            print(json.dumps(out,ensure_ascii=False),file=f,flush=True)

if __name__=='__main__':
    method,*splits=sys.argv[1:]
    if method=='qwen':
        from qwen import Qwen
        model=Qwen()
        methods={f'q{i}':lambda t,i=i:model.predict(t,i) for i in range(1,5)}
    else:
        from pipeline import predictor
        methods={method:predictor(method)}
    cold=time.perf_counter()-start
    for split in splits:
        for name,fn in methods.items():
            run(name,split,fn,cold)
