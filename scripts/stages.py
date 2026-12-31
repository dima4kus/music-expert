"""Distinguish raw intent of learned/rule head from executable command intent."""
from score_v2 import read,dump,exact,spans
from bench_v2 import DEST
out=[]
for split in ('school','challenge','test','transfer','diagnostic','validation'):
    for name in ('candidate','typed','grammar'):
        data=read(split,name)
        def count(fn):
            return sum(fn(r,p) for r,p in data)
        out.append(dict(split=split,method=name,n=len(data),
            raw_correct=count(lambda r,p:p['raw_intent']==r['command']['intent']),
            raw_frame=count(lambda r,p:p['raw_intent']==r['command']['intent'] and spans(r)==spans(p)),
            intent_changes=count(lambda r,p:p['raw_intent']!=p['command']['intent']),
            final_intent=count(lambda r,p:p['command']['intent']==r['command']['intent']),
            final_command=count(lambda r,p:exact(r['command'],p['command'])),
            final_result=count(lambda r,p:exact(r['result'],p['result']))))
dump('stages',out)
