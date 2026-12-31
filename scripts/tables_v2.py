"""Generate second-series table without loading a model."""
import csv
from inspect_examples import load
from pathlib import Path
from report_labels import QWEN, decimal
src=Path('results/v2')
data={(r['split'],r['method']):r for r in csv.DictReader((src/'scores.csv').open())}
rob={r['method']:r for r in csv.DictReader((src/'robustness.csv').open())}
names={'candidate':'Гибрид v2','grammar':'Правила v2','typed':'Без фильтра v2','hybrid':'Гибрид v1',
       'rules':'Правила v1','main':'RuBERT v1','svm':'SVM',**QWEN}
with open('report/second.tex','w') as f:
    for m,label in names.items():
        s=data['school',m]
        cols=[label,s['correct'],rob[m]['fresh'].split('/')[0],rob[m]['novel'].split('/')[0],
              data.get(('challenge',m),{}).get('correct','---'),
              decimal(f"{float(s['frame']):.1f}") if s['frame'] else '---',decimal(s['median'])]
        print(' & '.join(cols)+r' \\',file=f)

# Compare intermediate decisions with the same denominator as the school test.
with open('report/qwen.tex', 'w') as f:
    gold = load('data/dataset-v2/school.jsonl')
    for method, label in QWEN.items():
        score = data['school', method]
        rows = load(src / f'school-{method}.jsonl')
        if rows.keys() != gold.keys():
            raise ValueError(f'Mismatched ids for {method}')
        invalid = sum(bool(r.get('invalid')) for r in rows.values())
        actions = commands = '---'
        if method in ('q3', 'q4'):
            pairs = [(r.get('command', {}), gold[k]['command']) for k, r in rows.items()]
            actions = str(sum(pred.get('intent') == ref['intent'] for pred, ref in pairs))
            commands = str(sum(pred == ref for pred, ref in pairs))
        print(' & '.join([label, actions, commands, score['correct'], str(invalid)]) + r' \\', file=f)

with open('report/stages.tex', 'w') as f:
    for row in csv.DictReader((src / 'stages.csv').open()):
        if row['split'] == 'school' and row['method'] in ('candidate', 'grammar'):
            counts = [row[k] for k in ('raw_correct', 'final_intent', 'final_command', 'final_result')]
            print(' & '.join([names[row['method']], *counts]) + r' \\', file=f)
