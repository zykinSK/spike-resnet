"""Rebuild the paired FP8 tables, figure and report from captured measurements."""
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

os.chdir(Path(__file__).resolve().parents[2])
out=Path('results/e5m2')
old=Path('results')
formats=['E4M3FN','E5M2']
colors=['#14668A','#BC501B']
modes=['wide','narrow','sr','block8']
names=['Сумма FP32','Сумма FP8','Случайное округление','Блоки по 8']
seeds=['seed'+str(i) for i in range(5)]

def rows(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))

def save(name,fields,data):
    with (out/name).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(fields)
        w.writerows(data)

def num(x,d=1):
    return f'{x:.{d}f}'.replace('.',',')

def score(v,y):
    return int(np.sum(v.argmax(1)==y))

def table(header,data):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in
                     [header,['---']+['---:']*(len(header)-1),*data])

stock=np.load(old/'formats/stock-logits.npy')
guest=np.load(out/'guest.npz')
y=np.load(out/'sr.npz')['labels']
sel=[np.load(old/'fp8-accumulation/selection-logits.npz'),np.load(out/'selection.npz')]
hold=[np.load(old/'fp8-accumulation/holdout-logits.npz'),np.load(out/'holdout.npz')]
sr=[np.load(old/'stochastic-rounding/sr-logits.npz'),np.load(out/'sr.npz')]
steps=[np.load(p/'ones.npz')['steps'].astype(float) for p in [old/'stochastic-rounding',out]]
net=[dict(wide=np.load(old/'formats/fp8-logits.npy'),narrow=np.load(old/'formats/fp8_acc-logits.npy')),
     dict(wide=guest['e5m2'],narrow=guest['e5m2_acc'])]
data=[('FP32','stock',stock)]
pred=[sel[0]['indices'][:30],y]
fields=['index','label']
scores=[]
sums=[]
expected={('FP32','stock'):stock[0]}
for i,fmt in enumerate(formats):
    for mode in ['wide','narrow']:
        v=net[i][mode]
        assert v.tobytes()==sel[i][mode][:30].tobytes()
        data.append((fmt,mode,v))
        expected[fmt,mode]=v[0]
    expected[fmt,'block8']=sel[i]['block8'][0]
    expected[fmt,'sr']=sr[i]['seed0'][0]
    for seed in seeds:
        data.append((fmt,seed,sr[i][seed]))
    last=steps[i][:,-1]
    sums.append((fmt,int(float(rows('nearest-steps.csv')[-1][fmt])),last.mean(),last.std(),np.mean(abs(last-32)),np.mean(last==32)))
for fmt,mode,v in data:
    scores.append((fmt,mode,len(y),score(v,y),int(sum(v.argmax(1)!=stock.argmax(1))),
                   float(abs(v.astype(float)-stock).mean())))
    fields.append(fmt+'_'+mode)
    pred.append(v.argmax(1))
save('predictions.csv',fields,zip(*pred))
save('classification.csv',['format','mode','n','correct','changed_vs_stock','mae_vs_stock'],scores)
save('sums.csv',['format','nearest','sr_mean','sr_sd','sr_mae','sr_exact_fraction'],sums)
t=rows('timing.csv')
assert len(t)==36
times={}
for key,ref in expected.items():
    sub=[r for r in t if (r['format'],r['mode'])==key]
    assert sorted(int(r['round']) for r in sub)==[0,1,2,3]
    assert all(r['logits_sha256']==hashlib.sha256(ref.tobytes()).hexdigest() for r in sub)
    vals=[float(r['seconds']) for r in sub if int(r['round'])]
    times[key]=(median(vals),min(vals),max(vals))
save('time-summary.csv',['format','mode','median','min','max'],[(*k,*v) for k,v in times.items()])
micro=[]
for prefix in ['fp8','e5m2']:
    m=rows('micro-'+prefix+'.csv')
    assert len(m)==16 and len({r['loop_inst'] for r in m})==1
    pairs={(int(r['pair']),r['mode']):float(r['seconds']) for r in m}
    ratios=[pairs[j,prefix+'_sr']/pairs[j,prefix+'_acc'] for j in range(1,9)]
    micro.append(100*(median(ratios)-1))
meta=json.loads((out/'timing.json').read_text())
rounding=json.loads((out/'rounding.json').read_text())
block,group=(out/'selected.txt').read_text().split()
assert block=='block8'
sr_counts=[[score(s[k],y) for k in seeds] for s in sr]
sr_pct=[100*np.mean(a)/len(y) for a in sr_counts]
def correct(d,k):
    return score(d[k],d['labels'])
def pct(d,k):
    return 100*correct(d,k)/len(d['labels'])
def hold_cell(d,k):
    return f"{correct(d,k)}/200 ({num(pct(d,k))}%)"
def seconds(key):
    mid,lo,hi=times[key]
    return f'{num(mid,2)} ({num(lo,2)}–{num(hi,2)})'

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#A8B6C1','text.color':'#182E40',
                     'axes.labelcolor':'#182E40','xtick.color':'#344858','ytick.color':'#344858'})
fig,axes=plt.subplots(2,2,figsize=(13.2,8.6))
fig.subplots_adjust(left=.095,right=.97,bottom=.135,top=.82,wspace=.32,hspace=.57)
fig.text(.05,.935,'Как формат FP8 влияет на ResNet-20 и время работы Spike',size=21,weight='bold')
for i,fmt in enumerate(formats):
    fig.text(.05+i*.145,.884,'●  '+fmt,color=colors[i],size=13,weight='bold')
fig.text(.35,.884,'CIFAR-10    /    одна модель и одинаковые входы для двух форматов',size=11)
def panel(ax,title,ylabel):
    ax.set_title(title,loc='left',weight='bold',pad=12,fontsize=14)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#E2E7EB',lw=.8)
def bars(ax,values,labels):
    for i,v in enumerate(values):
        b=ax.bar(np.arange(len(v))+(i-.5)*.35,v,width=.32,color=colors[i])
        ax.bar_label(b,labels=[num(q) for q in v],padding=3,fontsize=10)
    ax.set_xticks(range(len(labels)),labels)
    ax.set_ylim(0,111)
    ax.set_yticks(range(0,101,20))
a,b,c,d=axes.flat
panel(a,'1   Классификация на 30 изображениях','Верные ответы, %')
bars(a,[[100*score(n[k],y)/len(y) for k in ['wide','narrow']]+[sr_pct[i]] for i,n in enumerate(net)],
     ['Сумма FP32','Сумма FP8','FP8, случайное¹'])
panel(b,'2   Блоки на 200 проверочных входах','Верные ответы, %')
bars(b,[[pct(h,k) for k in ['narrow','block8','wide']] for h in hold],['Сумма FP8','Блоки по 8','Сумма FP32'])
panel(c,'3   Сложение 32 единиц в FP8','Накопленная сумма')
x=np.arange(33)
c.text(32.5,32,'≈32',va='center',fontsize=10)
for i,limit in enumerate([r[1] for r in sums]):
    lo,hi=np.percentile(steps[i],[10,90],axis=0)
    c.fill_between(x,np.r_[0,lo],np.r_[0,hi],color=colors[i],alpha=.13)
    c.plot(x,np.r_[0,[float(r[formats[i]]) for r in rows('nearest-steps.csv')]],color=colors[i],lw=2.5)
    c.plot(x,np.r_[0,steps[i].mean(0)],color=colors[i],lw=1.8,ls=['--',':'][i])
    c.text(32.5,limit,str(limit),color=colors[i],va='center',weight='bold')
c.text(1,42,'Сплошные линии — обычное округление.\nПунктир — средние при случайном округлении.\nЗаливка — от 10-го до 90-го процентиля.',va='top',fontsize=10)
c.set(xlim=(0,35),ylim=(0,44),xticks=[0,8,16,24,32],yticks=[0,8,16,24,32,40],xlabel='Число слагаемых')
panel(d,'4   Spike на одном изображении','')
d.grid(False)
d.grid(axis='x',color='#E2E7EB')
for j,mode in enumerate(modes):
    for i,fmt in enumerate(formats):
        mid,lo,hi=times[fmt,mode]
        d.errorbar(mid,j+(i-.5)*.23,xerr=[[mid-lo],[hi-mid]],fmt='o',color=colors[i],capsize=4,lw=2)
d.axvline(times['FP32','stock'][0],color='#596572',ls=':',lw=1.5)
d.set_yticks(range(4),['Сумма FP32','Сумма FP8','Случайное¹','Блоки по 8'])
d.set_ylim(3.45,-.45)
d.set_xlabel('Время, с   ·   медиана и размах трёх запусков')
d.margins(x=.12)
fig.text(.05,.022,'¹ Случайное округление суммы FP8. Для точности усреднены пять запусков. Вертикальная линия показывает медиану исходного Spike.',fontsize=10)
fig.savefig(out/'comparison.png',dpi=165)
plt.close(fig)

fig,(left,right)=plt.subplots(1,2,figsize=(12,5.2))
fig.subplots_adjust(left=.08,right=.97,top=.66,bottom=.18,wspace=.28)
fig.text(.06,.89,'Выбор длины блока и разброс при случайном округлении',size=18,weight='bold')
for i,fmt in enumerate(formats):
    fig.text(.06+i*.16,.8,'●  '+fmt,color=colors[i],size=12,weight='bold')
panel(left,'Подбор на 100 изображениях','Верные ответы, %')
panel(right,'Пять запусков на 30 изображениях','Верные ответы, %')
for i,fmt in enumerate(formats):
    v=[pct(sel[i],'block'+str(k)) for k in [4,8,16,32]]
    left.plot(range(4),v,'o-',lw=2,color=colors[i])
    for j,q in enumerate(v):
        left.annotate(str(int(q)),(j,q),xytext=(0,9 if not i else -17),
                      textcoords='offset points',color=colors[i],ha='center')
    right.plot(range(5),np.array(sr_counts[i])*100/30,'o-',lw=2,color=colors[i])
    rne=100*score(net[i]['narrow'],y)/30
    right.axhline(rne,ls='--',lw=1.4,color=colors[i])
    right.text(4.15,rne,num(rne)+'%',va='center',color=colors[i],bbox=dict(fc='white',ec='none',pad=1))
left.set(xticks=range(4),xticklabels=[4,8,16,32],ylim=(87,96),xlabel='Число произведений в блоке')
right.set(xticks=range(5),xlim=(-.2,5),ylim=(0,85),xlabel='Начальное состояние генератора')
fig.text(.405,.8,'Пунктир справа показывает точность при обычном округлении FP8.',size=10)
fig.savefig(out/'rounding.png',dpi=165)
plt.close(fig)

def flips(d):
    a,b=[d[k].argmax(1)==d['labels'] for k in ['narrow','block8']]
    return int(sum(~a&b)),int(sum(a&~b))
fixed,lost=flips(hold[1])

gain=pct(hold[1],block)-pct(hold[1],'narrow')
rt=100*(times['E5M2','wide'][0]/times['FP32','stock'][0]-1)
dot=[r for r in rows('dot.csv') if r['n']=='2048']
report=f"""# E4M3FN и E5M2 в ResNet-20 и Spike

[К проекту](../../README.md) · [Форматы](../../experiments/01-formats/README.md) · [Накопление](../../experiments/02-accumulation/README.md)

**Главный результат.** При накоплении в FP32 оба формата сохранили все 30 классов исходного Spike. На 200 других изображениях E4M3FN дал {num(pct(hold[0],'wide'))}%, E5M2 дал {num(pct(hold[1],'wide'))}%. Если округлять и сумму до E5M2 после каждого шага, точность падает до {num(pct(hold[1],'narrow'))}%. Блоки по восемь вернули {num(gain)} п.п.

![Точность, накопление и время симуляции](comparison.png)

## 1. Меняет ли формат множителей предсказания?

В Spike v1.1.0 запустили один и тот же `network.elf` на первых 30 изображениях исходной выборки CIFAR-10. Каждый шаг свёртки или классификатора округляет два множителя, выполняет `fmadd.s` через SoftFloat в FP32 и при необходимости округляет результат. Данные в памяти, остаточные сложения и усреднение остаются FP32. Модель не переобучали.

{table(['Множители','Сумма','Верно','Точность','Смен класса¹','Ошибка логитов¹'],[
    [fmt,'FP32' if mode!='narrow' else fmt,f'{n}/30',num(100*n/30)+'%',changed,num(err,3)]
    for fmt,mode,_,n,changed,err in scores if mode in ('stock','wide','narrow')])}

¹ Сравнение с исходным Spike FP32. Ошибка равна среднему модулю разности по 300 выходным числам сети. Совпадение всех классов при сумме FP32 совместимо с заметным изменением этих чисел. Один ответ здесь меняет точность на 3,33 п.п.

[Классы по изображениям](predictions.csv) · [Сводка](classification.csv) · [Выходы Spike E5M2](guest.npz)

## 2. Где теряется точность суммы?

У E5M2 пять бит порядка и два бита дробной части. У E4M3FN их четыре и три соответственно. E5M2 охватывает больший диапазон, но соседние нормальные числа в общей части диапазона обычно расположены вдвое дальше друг от друга. При сложении единиц 9 оказывается посередине между 8 и 10. Округление к ближайшему с выбором чётной мантиссы (RNE) возвращает 8. Следующая единица снова теряется. У E4M3FN то же происходит на 17.

**Сумма 32 единиц.** Стохастическое округление (SR) выбирает одного из двух соседей с вероятностью, зависящей от расстояния. В таблице приведены 10 000 запусков. Разброс показывает стандартное отклонение одной суммы. Среднее, близкое к 32, может скрывать большие ошибки отдельных запусков.

{table(['Формат','RNE','Среднее SR','Разброс SR','Средняя абсолютная ошибка SR','Ровно 32 при SR'],[
    [fmt,rne,num(mean,4),num(sd,3),num(mae,3),num(exact*100,2)+'%'] for fmt,rne,mean,sd,mae,exact in sums])}

**Скалярное произведение из 2048 членов в Spike.** Эталон FP32 равен 10,16015625. Последний столбец изолирует влияние округления суммы при неизменных множителях.

{table(['Формат','Сумма','Результат','Модуль ошибки к FP32','Разница с суммой FP32 в том же формате'],[
    [r['format'],'FP32' if r['mode']=='wide' else 'FP8',*[num(float(r[k]),5) for k in ['result','abs_vs_fp32','abs_vs_same_wide']]] for r in dot])}

[Все четыре длины](dot.csv) · [Статистика сумм](sums.csv) · [Шаги RNE в Spike](nearest-steps.csv) · [32 траектории Spike](guest-steps.npy) · [Все траектории E5M2](ones.npz)

## 3. Как помогают блоки и случайное округление?

**Блоки.** Внутри блока частичная сумма начинается с нуля и округляется до FP8 после каждой FMA. Блоки, включая последний неполный, прибавляются к общей сумме FP32 с исходным смещением. При длине 8 это 5 079 120 дополнительных сложений FP32 на изображение. Всего сеть выполняет 40 551 040 FMA.

{table(['Подбор на 100 входах','4','8','16','32'],[[fmt,*[str(correct(s,'block'+str(k)))+'%' for k in [4,8,16,32]]] for fmt,s in zip(formats,sel)])}

Для обоих форматов выбрали длину 8. У E5M2 блоки 4 и 8 дали одинаковую точность, поэтому выбрали вариант с меньшим числом сложений FP32. Первые 30 входов раздела 1 входят в эти 100. Проверочные 200 изображений с ними не пересекаются.

{table(['Проверка на 200 входах',*formats],[[name,*[hold_cell(h,k) for h in hold]] for name,k in [
    ('Сумма FP8','narrow'),('Блоки по 8','block8'),('Сумма FP32','wide')]])}

В E5M2 блоки исправили {fixed} ошибок обычного накопления и привели к {lost} новым ошибкам. Чистый выигрыш составил {fixed-lost} ответов из 200.

Дополнительно проверили, что даёт накопление FP32 только в одной группе свёрток. Для E5M2 на подборе победила группа {group[-1]}, на проверке она дала {hold_cell(hold[1],group)}. Для E4M3FN выбрана группа 3, результат {hold_cell(hold[0],'group3')}.

**Стохастическое округление.** На тех же 30 изображениях меняли только округление суммы FP8. Множители округляли к ближайшему. Для каждого из пяти начальных состояний SplitMix64 (0–4) поток случайных чисел шёл непрерывно по всей серии. Сравнивать нужно с обычным накоплением FP8 на этих же 30 входах.

{table(['Формат','RNE','Число верных из 30 по запускам SR','Среднее SR','Изменение, п.п.'],[
    [fmt,num(100*score(net[i]['narrow'],y)/30)+'%',', '.join(map(str,sr_counts[i])),num(sr_pct[i])+'%',num(sr_pct[i]-100*score(net[i]['narrow'],y)/30)] for i,fmt in enumerate(formats)])}

![Длина блока и пять запусков SR](rounding.png)

Для E5M2 средняя точность выросла на {num(sr_pct[1]-100*score(net[1]['narrow'],y)/30)} п.п., но отдельные запуски дали от {num(min(sr_counts[1])*100/30)} до {num(max(sr_counts[1])*100/30)}%. По этим данным устойчивое улучшение утверждать нельзя. Пять повторов используют одни и те же изображения. Ошибка суммы единиц и доля правильных классификаций измеряют разные свойства округления.

[Подбор и проверка E5M2](precision.csv) · [E4M3FN](../fp8-accumulation/precision.csv) · [Выходы при SR](sr.npz) · [Подбор](selection.npz) · [Проверка](holdout.npz)

## 4. Сколько времени занимает симуляция?

Для этой таблицы заново измерили оба формата. Один процесс Spike обрабатывает первое изображение, включая запуск и загрузку программы. Все запуски последовательные на одном логическом ядре ({meta['cpu']}, CPU {meta['affinity'][0]}). После одного прогрева на режим выполнили три раунда с перемешиванием порядка. В скобках минимум и максимум. Для SR начальное состояние равно нулю.

Исходный Spike FP32 занял **{seconds(('FP32','stock'))} с**. Относительное изменение медианы для множителей E5M2 с суммой FP32 составило {num(rt)}% к исходному Spike. Положительное изменение означает более долгую симуляцию.

{table(['Режим',*[fmt+', с' for fmt in formats]],[[name,*[seconds((fmt,k)) for fmt in formats]] for k,name in zip(modes,names)])}

Для исходного Spike и всех режимов без блоков использован один `ordered.elf` с фиксированным порядком FMA. Для блоков нужен другой гостевой цикл в `block8.elf`. Его время включает разбиение и дополнительные сложения. Во всех 36 запусках проверены биты десяти выходов. Тайминги исходного опыта с `network.elf` хранятся отдельно.

В коротком тесте с одинаковым циклом из 262 144 FMA переход с RNE на SR изменил время процесса на {num(micro[0])}% для E4M3FN и {num(micro[1])}% для E5M2. Это медиана восьми парных относительных изменений при чередовании порядка.

Три повтора полной сети на одном входе дают ориентир. На время влияет фоновая нагрузка. По этим замерам нельзя установить скорость аппаратной реализации FP8 или устойчивое преимущество при близких временах.

[Все запуски](timing.csv) · [Медианы](time-summary.csv) · [Хеши программ и CPU](timing.json) · [Микротест E4M3FN](micro-fp8.csv) · [Микротест E5M2](micro-e5m2.csv)

## Какой режим выбрать?

Для этой модели из проверенных FP8 лучше всего подошёл E4M3FN с суммой FP32. Он дал 186 верных ответов из 200. Если требуется ограничить число сложений в FP32, блоки E4M3FN сохранили 184 верных ответа. В Spike дополнительный гостевой код для блоков увеличил медианное время с {num(times['E4M3FN','wide'][0],2)} до {num(times['E4M3FN','block8'][0],2)} с.

У E5M2 блоки особенно полезны по сравнению с постоянной суммой FP8. Однако по сравнению с суммой FP32 они потеряли {num(pct(hold[1],'wide')-pct(hold[1],'block8'))} п.п. точности, а медианное время выросло с {num(times['E5M2','wide'][0],2)} до {num(times['E5M2','block8'][0],2)} с. Больший диапазон E5M2 в этих опытах не компенсировал потерю одного бита дробной части.

## Границы проверки и повторение

- В Spike полностью выполнены оба обычных режима E5M2 на 30 изображениях. Все 600 логитов совпали побитово с расчётом на хосте. Для E4M3FN взяли сохранённые результаты исходного опыта.
- Подбор на 100, проверка на 200 и пять серий SR рассчитаны на хосте в порядке гостевых операций. В Spike для E5M2 проверены ещё 60 логитов SR (два изображения для состояния 0 и по одному для 1–4), первый вход сети с блоками и [неполные блоки](block-check.csv). Сопоставлены идентификаторы и метки изображений обоих форматов.
- Для E5M2 независимо воспроизведены 320 000 шагов сложения единиц. Первые 32 траектории полностью совпали со Spike. [Проверки округления](rounding.json) охватили {rounding['nearest_inputs']} входов RNE против ml_dtypes и {rounding['stochastic_checks']} проверок SR. Знак нуля учитывается, для NaN сравнивается категория.
- Использован обычный E5M2 с бесконечностями. При выходе за конечную сетку SR использует правило RNE. Вероятности дискретизированы 32-битным случайным словом. Дополнительные флаги исключений преобразования не моделируются.
- После `make setup` команда `make e5m2` повторяет серию с сохранёнными контролями E4M3FN из проекта. Для их пересчёта предварительно выполните `make formats accumulation`. Для обновления только отчёта и рисунка достаточно `work/venv/bin/python scripts/e5m2/write_report.py`.

[Обработчик Spike](../../src/spike/approx_fma.cc) · [Расчёт на хосте](../../scripts/e5m2/run_host.py) · [Запуски Spike](../../scripts/e5m2/run_spike.py) · [Сверка](../../tests/verify_e5m2.py) · [Таймер](../../scripts/e5m2/measure_timing.py)
"""
(out/'README.md').write_text(report)
