from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

rounding = Path('results/stochastic-rounding')
steps = np.load(rounding / 'ones.npz')['steps']
final = steps[:, -1]
teal = '#126f67'
orange = '#a65321'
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
plt.close(fig)
