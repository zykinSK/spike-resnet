"""Verify the saved measurements and render the two report figures."""
import csv
import gzip
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out=Path(__file__).resolve().parents[2]/'results/bf16-vectorization'

rounding = out.parent / 'stochastic-rounding'

def read(name, directory=out):
    with (directory/name).open() as f:
        return list(csv.DictReader(f))

raw=read('vector.csv')
assert len(raw)==25 and len({(r['output_sha256'],r['fflags']) for r in raw})==1
vector=[]
for mode,vlen in [('scalar',128),('expanded',128),('vector',128),('vector',256),('vector',512)]:
    rows=sorted((r for r in raw if r['mode']==mode and int(r['vlen'])==vlen),key=lambda r:int(r['round']))
    assert sorted(int(r['position']) for r in rows)==[1,2,3,4,5]
    assert len({r['kernel_inst'] for r in rows})==1
    times=[float(r['seconds']) for r in rows]
    if mode=='scalar':
        baseline=times
    total=handler=soft=0
    symbol='vfwmaccbf16_vv' if mode=='vector' else 'fmadd_s'
    with gzip.open(out/f'{mode}-{vlen}-stacks.gz','rt') as f:
        for line in f:
            stack,n=line.rsplit(' ',1)
            n=int(n)
            total+=n
            if symbol in stack:
                handler+=n
                if 'softfloat_' in stack or 'f32_mulAdd' in stack:
                    soft+=n
    assert total>=handler>0
    vector.append(dict(mode=mode,vlen=vlen,lanes=int(rows[0]['lanes']),inst=int(rows[0]['kernel_inst']),
                       seconds=median(times),low=min(times),high=max(times),
                       speedup=median(a/b for a,b in zip(baseline,times)),
                       samples=total,handler=handler,soft=soft))

def paired(file,key):
    rows=read(file, rounding)
    by_mode={m:{int(r['pair']):float(r[key]) for r in rows if r['mode']==m} for m in ('fp8_acc','fp8_sr')}
    a,b=by_mode.values()
    assert len(rows)==16 and len(a)==len(b)==8
    return dict(nearest=median(a.values()),stochastic=median(b.values()),
                extra=median(b[i]-a[i] for i in a),wins=sum(b[i]<a[i] for i in a))

steps=np.load(rounding/'ones.npz')['steps']
final=steps[:,-1]
assert steps.shape==(10000,32) and np.all(steps[:,:16]==np.arange(1,17))
logits=np.load(rounding/'sr-logits.npz')
labels=logits['labels']
pred=np.stack([logits[f'seed{i}'].argmax(1) for i in range(5)])
correct=(pred==labels).sum(1)
assert list(correct)==[int(r['correct']) for r in read('sr-accuracy.csv', rounding)[1:]]
stats=dict(vector=vector,cpu_ns=paired('sr-cost.csv','ns_per_fma'),spike_s=paired('sr-spike-time.csv','seconds'),
           mean=float(final.mean(dtype='f8')),sd=float(final.std(dtype='f8')),exact=int(sum(final==32)),
           min=int(final.min()),max=int(final.max()),correct=correct.tolist(),variable=int(np.any(pred!=pred[0],axis=0).sum()))
(out/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
print(json.dumps(stats,indent=2))

teal='#126f67'
orange='#a65321'
fig,axes=plt.subplots(1,2,figsize=(8.2,3.15),constrained_layout=True)
names=['Скаляр BF16','Скаляр FP32¹','VLEN 128','VLEN 256','VLEN 512']
for ax,key,title in zip(axes,('inst','seconds'),('Инструкции ядра, млн','Время процесса Spike, с')):
    vals=[r[key]/(1e6 if key=='inst' else 1) for r in vector]
    bars=ax.barh(names,vals,color=['#536c78','#8297a1',teal,teal,teal],height=.57)
    ax.invert_yaxis()
    ax.bar_label(bars,labels=[f'{v:.3f}'.replace('.',',') for v in vals],padding=3,fontsize=9)
    ax.set_xlim(0,max(vals)*1.35)
    ax.set_title(title,fontsize=11)
    ax.spines[['right','top']].set_visible(False)
fig.savefig(out/'vector.png',dpi=180)
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(8.2,3.15),constrained_layout=True)
x=np.arange(1,33)
a,b=axes
a.fill_between(x,*np.percentile(steps,[5,95],axis=0),color=teal,alpha=.17,label='5–95-й процентили')
a.plot(x,steps.mean(0),color=teal,label='Среднее по 10 000 запускам')
a.plot(x,np.minimum(x,16),color=orange,label='К ближайшему чётному')
a.set(xlabel='Количество прибавленных единиц',ylabel='Сумма')
a.legend(fontsize=8,frameon=False)
values,freq=np.unique(final,return_counts=True)
b.bar(values,freq/100,color=teal,width=1.5)
b.axvline(32,color=orange,ls='--',lw=1,label='Точная сумма 32')
b.set(xlabel='Итог стохастического округления',ylabel='Доля запусков, %')
b.legend(fontsize=8,frameon=False)
for ax in axes:
    ax.spines[['right','top']].set_visible(False)
fig.savefig(rounding/'stochastic.png',dpi=180)
