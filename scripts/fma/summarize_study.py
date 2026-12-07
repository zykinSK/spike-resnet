"""Summarize timings and compare a layer-weighted microbenchmark prediction to actual times."""
import csv
import gzip
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out=Path(__file__).resolve().parents[2]/'results/fma-optimization/main'

def read(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

def write(name,rows):
    with (out/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def pairs(rows,col):
    times={(int(r['pair']),r['mode']):float(r[col]) for r in rows}
    return [(times[p,'base'],times[p,'zero']) for p in sorted({p for p,_ in times})]

micro=read('micro.csv')
host=read('handler.csv')
wrappers=[]
for zeros in (0,512,1024):
    for mode in ('stock','fp32','bf16','fp8'):
        ts=[float(r['seconds'])*1e6/(256*1024) for r in micro if r['experiment']=='wrapper' and
            r['mode']==mode and int(r['zeros'])==zeros]
        assert len(ts)==4
        wrappers.append(dict(percent=100*zeros//1024,mode=mode,seconds_per_million=median(ts),
                             min_seconds_per_million=min(ts),max_seconds_per_million=max(ts)))
for row in wrappers:
    mode=row['mode']
    # Each candidate is paired with a fresh direct SoftFloat run on identical operands.
    records=read('handler-'+('fp32' if mode=='stock' else mode)+'.csv')
    selected=[r for r in records if int(r['zero_percent'])==row['percent']]
    base={int(r['pair']):float(r['ns_per_fma']) for r in selected if r['mode']=='base'}
    candidate=base if mode=='stock' else {int(r['pair']):float(r['ns_per_fma']) for r in selected if r['mode']==mode}
    assert len(base)==len(candidate)==8
    row['cpu_ns_per_fma']=median(candidate.values())
    row['cpu_extra_ns_vs_direct']=median(candidate[i]-base[i] for i in base)
write('wrapper-summary.csv',wrappers)
profiles=[]
for mode in ('stock','fp32','bf16','fp8','zero'):
    total=handler=soft=wrapper=0
    with gzip.open(out/(mode+'-stacks.txt.gz'),'rt') as f:
        for line in f:
            stack,n=line.rsplit(' ',1)
            n=int(n)
            frames=stack.split(';')
            total+=n
            if any('rv64_fmadd_s(' in s for s in frames):
                handler+=n
                soft+=n*any(s.startswith(('softfloat_','f32_mulAdd')) for s in frames)
                wrapper+=n*any(s.startswith('approx_fma(') for s in frames)
    assert 0<handler<=total
    profiles.append(dict(mode=mode,total=total,handler=handler,softfloat_inside_handler=soft,
                         wrapper_inside_handler=wrapper))
write('profiles.csv',profiles)
density=[]
for layout in ('block','random'):
    for pct in range(0,101,10):
        for scope in ('guest','arithmetic'):
            if scope=='guest':
                samples=[r for r in micro if r['experiment']=='zero' and r['layout']==layout and int(r['zeros'])==round(1024*pct/100)]
                trials=pairs(samples,'seconds')
            else:
                samples=[r for r in host if r['layout']==layout and int(r['zero_percent'])==pct]
                trials=pairs(samples,'ns_per_fma')
            assert len(trials)==(4 if scope=='guest' else 8)
            ratios=[a/b for a,b in trials]
            density.append(dict(scope=scope,layout=layout,percent=pct,median_ratio=median(ratios),
                                min_ratio=min(ratios),max_ratio=max(ratios),wins=sum(x>1 for x in ratios),
                                pairs=len(trials),median_saving=median(a-b for a,b in trials)))
write('density-summary.csv',density)
fig,axes=plt.subplots(1,2,figsize=(9,3.55),constrained_layout=True)
colors={'random':'#127065','block':'#a35b33'}
for ax,scope,title in zip(axes,('arithmetic','guest'),('Функция арифметики на хосте','Полный процесс Spike')):
    for layout,label in [('block','Нули подряд'),('random','Нули в случайном порядке')]:
        data=[r for r in density if r['scope']==scope and r['layout']==layout]
        x=[r['percent'] for r in data]
        ax.plot(x,[r['median_ratio'] for r in data],'.-',color=colors[layout],label=label)
        ax.fill_between(x,[r['min_ratio'] for r in data],[r['max_ratio'] for r in data],color=colors[layout],alpha=.10)
    ax.axhline(1,color='#515151',ls='--',lw=1)
    ax.set(title=title,xlabel='Доля нулевых произведений, %',ylabel='Ускорение, раз')
    ax.grid(alpha=.18)
axes[0].legend(fontsize=8,frameon=False)
fig.savefig(out/'fma-density.png',dpi=180)
plt.close(fig)

measurement=read('network.csv')
results=[]
for model in ('bf_bf','first_last'):
    rows=[r for r in measurement if r['weights']==model]
    assert len(rows)==4 and len({(r['setup_inst'],r['infer_inst'],r['logits_sha256']) for r in rows})==1
    seq=pairs(rows,'seconds')
    early=pairs(rows,'first_output_s')
    layers=read('layers-'+model+'.csv')
    calls=sum(int(r['calls']) for r in layers)
    assert calls==8*40551040
    forecast={}
    for layout in ('random','block'):
        calibration=[r for r in density if r['scope']=='arithmetic' and r['layout']==layout]
        forecast[layout]=sum(int(row['calls'])*np.interp(100*int(row['hits'])/int(row['calls']),
                              [r['percent'] for r in calibration],[r['median_saving'] for r in calibration])
                              for row in layers)*1e-9
    results.append(dict(model=model,hits=sum(int(r['hits']) for r in layers),calls=calls,
                        seconds_base=median(a for a,b in seq),seconds_zero=median(b for a,b in seq),
                        first_base=median(a for a,b in early),first_zero=median(b for a,b in early),
                        setup_inst=int(rows[0]['setup_inst']),infer_inst=int(rows[0]['infer_inst']),
                        pair_savings=[a-b for a,b in seq],pair_ratios=[a/b for a,b in seq],
                        predicted_savings=forecast))
(out/'network-summary.json').write_text(json.dumps(results,indent=2)+'\n')
fig,ax=plt.subplots(figsize=(7.5,3.3),constrained_layout=True)
for i,r in enumerate(results):
    actual=r['pair_savings']
    ax.scatter([i-.18,i-.18],actual,s=60,marker='o',color='#126f67',label='Измеренные пары' if not i else None)
    ax.scatter(i+.10,r['predicted_savings']['random'],s=74,marker='x',color='#a35b33',label='Прогноз, случайные нули' if not i else None)
    ax.scatter(i+.25,r['predicted_savings']['block'],s=50,marker='D',facecolors='none',edgecolors='#504e91',
               label='Прогноз, нули подряд' if not i else None)
ax.axhline(0,color='#515151',lw=1)
ax.set(xlim=(-.55,1.55),xticks=[0,1],xticklabels=['Все веса BF16','Внутренние веса MXFP4'],
       ylabel='Экономия времени на 8 изображениях, с')
ax.grid(axis='y',alpha=.2)
ax.legend(fontsize=8,frameon=False,loc='best')
fig.savefig(out/'network-prediction.png',dpi=180)
