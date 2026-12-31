"""Audit reference data independently of the text parser. Run without -O."""
import json
from pathlib import Path
import sys
from music21 import interval

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'src'))
from solver import solve

def records(name):
    return [json.loads(line) for line in (root/'data'/name).read_text().splitlines()]

cards = records('knowledge_base/intervals.jsonl')
lookup = {c['id']:c for c in cards}
assert len(cards) == len(lookup) == 27
for c in cards:
    iv = interval.Interval(c['id'])
    assert iv.semitones == c['semitones'] and iv.generic.undirected == c['steps']
    if c['inverse']:
        other = lookup[c['inverse']]
        assert other['inverse']==c['id'] and c['semitones'] + other['semitones']==12
    else:
        assert c['id']=='A8'

gold = records('gold-v1.jsonl')
old = (root/'data/pilot.tsv').read_text().splitlines()
assert len(old)==20 and len(gold)==38
for i,r in enumerate(gold):
    assert i+1==r['id']
    end=0
    for span in r['entities']:
        assert end<=span['start']<span['end']<=len(r['text'])
        end=span['end']
        assert r['text'][span['start']:end]==span['text']
    c=r['command']
    result=r['result']
    if i<20:
        text,ans=old[i].split('\t')
        assert r['text']==text
        if ans=='?':
            assert result['clarify']==(['key','mode'] if i==18 else ['direction'])
        else:
            assert solve(c)==ans.split()==result['answer']
    elif c['intent']=='chain':
        notes=[c['note']]
        for step in c['steps']:
            notes.append(solve(dict(intent='build_interval',note=notes[-1],**step))[1])
        assert notes==result['answer']
    elif c['intent']=='check_answer':
        expected=solve(c['task'])
        if c['target']=='bass':
            expected=expected[0]
        assert (expected==c['proposed']) is result['answer']
    elif c['intent']=='list':
        assert len(c['items'])==len(result['answer'])
        if c['items'][0]['intent']=='build_interval':
            assert [solve(x) for x in c['items']]==result['answer']
assert {r['command']['intent'] for r in gold}==set(
    'build_interval build_chord degree build_scale identify_interval identify_chord convert check_answer list chain'.split())
print('OK: 27 interval cards, 38 reference records, 20 original cases, 10 intents')
