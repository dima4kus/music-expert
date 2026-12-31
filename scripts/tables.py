"""Generate report tables and training curves from logs."""
import csv,json
from pathlib import Path
from report_labels import QWEN, decimal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

target=Path('report')
scores={(r['split'],r['method']):r for r in csv.DictReader(open('results/scores.csv'))}
names={'rules':'Правила','hybrid':'Гибрид','main':'RuBERT','svm':'SVM',**QWEN}
def value(r,k):
    return decimal(f"{float(r[k]):.1f}") if r[k] else '---'
with (target/'accuracy.tex').open('w') as f,(target/'cost.tex').open('w') as g:
    for m,label in names.items():
        r=scores['test',m]
        print(' & '.join([label,scores['validation',m]['correct'],r['correct']]+
            [value(r,k) for k in ('intent','macro','slot','command')]+
            [scores['transfer',m]['correct'] if ('transfer',m) in scores else '---'])+r' \\',file=f)
        print(' & '.join([label]+[decimal(r[k]) for k in ('median','p95','cold','rssMiB','tokens')])+r' \\',file=g)

fig,ax=plt.subplots(figsize=(6,1.9),layout='constrained')
for m,color in [('main','#00534b'),('half','#ad540d'),('real','#565ba0')]:
    log=json.load(open(f'results/{m}.json'))
    ax.semilogy(range(1,11),log['loss'],'.-',label=str(log['n'])+' примеров',color=color)
ax.set(xlabel='Эпоха',ylabel='Сумма потерь',xticks=range(1,11))
ax.spines[['top','right']].set_visible(False)
ax.legend(frameon=False,fontsize=8)
fig.savefig(target/'loss.pdf',metadata={'CreationDate': None})
