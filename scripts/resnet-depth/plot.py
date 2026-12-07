"""Compare paired accuracy differences to each network's own FP32 baseline."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def plot(out,full,names):
    ds=[20,56,110]
    fig,axes=plt.subplots(1,2,figsize=(13.5,6.4))
    fig.subplots_adjust(left=.095,right=.975,top=.75,bottom=.20,wspace=.26)
    fig.text(.045,.92,'Как меняется точность при увеличении глубины ResNet',size=21,weight='bold',color='#173453')
    fig.text(.045,.85,'CIFAR-10   /   1 000 одинаковых входов   /   расчёт на хосте   /   FP32 принят за ноль для каждой сети',size=12)
    groups=[['bf16','fp8','e5m2','mx_bf','first_last'],['fp8_acc','e5m2_acc','fp8_block8','e5m2_block8']]
    palette=['#186A9C','#C45318','#138571','#7951A0','#815B28']
    for j,(ax,keys) in enumerate(zip(axes,groups)):
        ax.set_title(['Множители и веса при сумме FP32','Накопление в FP8 и блоками'][j],loc='left',weight='bold',pad=15)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',alpha=.23)
        ax.axhline(0,color='#526376',ls=':',lw=1)
        ax.set_xticks(range(3),['ResNet-'+str(d) for d in ds])
        ax.set_xlim(-.18,2.18)
        ax.tick_params(length=0,pad=7)
        ax.set_ylabel('Изменение точности к FP32, п.п.')
        for i,k in enumerate(keys):
            delta=[(full[d,k]-full[d,'stock'])/10 for d in ds]
            ax.plot(range(3),delta,marker=['o','s','^','D','v'][i],lw=2,color=palette[i],label=names[k])
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),frameon=False,ncol=2,fontsize=9)
    tmp=out/'depth.tmp.png'
    fig.savefig(tmp,dpi=170,bbox_inches='tight',pad_inches=.27)
    plt.close(fig)
    tmp.replace(out/'depth.png')
