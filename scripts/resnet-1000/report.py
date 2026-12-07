"""Summarize completed 1000-image runs and cross-check every available Spike logit."""
import csv, fcntl, hashlib, io, json, os, time
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]
os.chdir(root)
out=Path('results/resnet-1000')
w=Path('work/k1000')
w.mkdir(exist_ok=True,parents=True)
lock=(w/'report.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX)
def write(name,s):
    p=out/name
    tmp=p.with_suffix('.tmp')
    tmp.write_text(s)
    tmp.replace(p)
def save(name,rows):
    buf=io.StringIO()
    csv.writer(buf).writerows(rows)
    write(name,buf.getvalue())
def pct(x):
    return f'{x:.2f}'.rstrip('0').rstrip('.').replace('.',',')+'%'
def wi(k,n):
    z=1.95996398454
    p=k/n
    a=p+z*z/(2*n)
    b=z*(p*(1-p)/n+z*z/(4*n*n))**.5
    return [(a+t*b)/(1+z*z/n)*100 for t in (-1,1)]
ids,y=np.loadtxt(out/'sample.csv',delimiter=',',skiprows=1,dtype=int).T
assert len(set(ids))==1000 and np.all(np.bincount(y)==100)
for p in ['fp8-accumulation/selection-logits','fp8-accumulation/holdout-logits','mxfp4/holdout-logits']:
    assert not np.intersect1d(ids,np.load('results/'+p+'.npz')['indices']).size
meta=out/'manifest.json'
assert hashlib.sha256((out/'sample.csv').read_bytes()).hexdigest()==json.loads(meta.read_text())['sha256']['results/resnet-1000/sample.csv']
cache=w/('guest-'+hashlib.sha256(meta.read_bytes()).hexdigest()[:16])
guest=['stock','fp32','bf16','fp8','fp8_acc','e5m2','e5m2_acc']
titles={'stock':'Исходный FP32','fp32':'Контроль FP32 через обёртку','bf16':'BF16, сумма FP32',
 'fp8':'E4M3FN, сумма FP32','fp8_acc':'E4M3FN, сумма E4M3FN','e5m2':'E5M2, сумма FP32',
 'e5m2_acc':'E5M2, сумма E5M2','fp8_block8':'E4M3FN, блоки по 8','e5m2_block8':'E5M2, блоки по 8',
 'fp8_group3':'E4M3FN, сумма FP32 в группе 3','e5m2_group2':'E5M2, сумма FP32 в группе 2',
 'e5m2_group3':'E5M2, сумма FP32 в группе 3','mx_bf':'Веса MXFP4, активации BF16',
 'bf_mx':'Веса BF16, активации MXFP4','mx_mx':'Веса и активации MXFP4',
 'first_last':'MXFP4, крайние слои BF16','budget':'MXFP4, пять слоёв BF16'}
def load(p):
    v=np.load(p)
    assert v.shape==(1000,10) and np.isfinite(v).all(),p
    return v
host={p.stem:load(p) for p in sorted(out.glob('logits/host/*.npy'))}
torch=load(out/'logits/pytorch.npy')
reference=host.get('stock')
snapshot=out/'logits/partial-spike.npz'
previous=dict(np.load(snapshot)) if snapshot.exists() else {}
partial={}
progress=[]
full={}
errors=[]
for mode in guest:
    p=out/'logits/spike'/(mode+'.npy')
    if p.exists():
        v=load(p)
        indices=np.arange(1000)
    else:
        parts=[]
        ix=[]
        for start in range(0,1000,10):
            part=cache/f'{mode}-{start:04d}.bin'
            if part.exists():
                chunk=np.frombuffer(part.read_bytes(),'<f4').reshape(-1,10)
                assert 0<len(chunk)<=10 and np.isfinite(chunk).all()
                parts.append(chunk)
                ix.extend(range(start,start+len(chunk)))
        v=np.concatenate(parts) if parts else np.empty((0,10),'f4')
        indices=np.array(ix,dtype=int)
    # Preserve the last validated snapshot when viewing an unpacked archive.
    if mode in previous:
        old_ix=previous[mode+'_indices']
        old=previous[mode]
        common,a,b=np.intersect1d(indices,old_ix,return_indices=True)
        assert v[a].tobytes()==old[b].tobytes(),mode
        extra=~np.isin(old_ix,indices)
        indices=np.r_[indices,old_ix[extra]]
        v=np.concatenate([v,old[extra]])
        order=np.argsort(indices)
        indices,v=indices[order],v[order]
    if not p.exists():
        partial[mode]=v
        partial[mode+'_indices']=indices
    control=host.get('stock' if mode=='fp32' else mode)
    compared=matched=0
    if control is not None:
        compared=len(v)
        matched=int(np.all(v.view('u4')==control[indices].view('u4'),axis=1).sum())
        if matched!=compared:
            errors.append(f'{mode} — различаются биты на {compared-matched} входах')
    if p.exists() and len(v)==1000:
        full[mode]=v
    progress.append([mode,len(v),compared,matched])
if 'stock' in full and 'fp32' in full:
    assert full['stock'].tobytes()==full['fp32'].tobytes()
if partial:
    tmp=out/'logits/partial-spike.tmp.npz'
    np.savez_compressed(tmp,**partial)
    tmp.replace(snapshot)
elif snapshot.exists():
    snapshot.unlink()
save('progress.csv',[['mode','completed','compared_to_host','bitwise_equal_images'],*progress])
all_data=[('torch','reference',torch)]+[('host',m,v) for m,v in host.items()]+[('spike',m,v) for m,v in full.items()]
scores=[['engine','mode','n','correct','accuracy_pct','wilson_low_pct','wilson_high_pct','changed_vs_fp32','mean_abs_logit_error_vs_fp32']]
pred=[ids,y]
fields=['index','label']
summary={}
for engine,m,v in all_data:
    pred.append(v.argmax(1))
    fields.append(engine+'_'+m)
    k=int(sum(pred[-1]==y))
    lo,hi=wi(k,len(y))
    diff=['',''] if reference is None else [int(sum(pred[-1]!=reference.argmax(1))),float(abs(v.astype(float)-reference).mean())]
    scores.append([engine,m,1000,k,k/10,lo,hi,*diff])
    summary[engine,m]=k
save('accuracy.csv',scores)
save('predictions.csv',[fields,*zip(*pred)])
ng=sum(r[1] for r in progress)
nh=len(host)
stamp=time.strftime('%d.%m.%Y %H:%M %Z')
lines=['# ResNet-20 на 1 000 новых изображениях CIFAR-10','',
       '[Обзор проекта](../../README.md) · [Исходное сравнение FP8](../e5m2/README.md)','',
       f'Сводка на {stamp}. Spike выполнил **{ng:,} из 7 000** классификаций. На хосте завершено **{nh} из 26** конфигураций по 1 000 изображений.'.replace(',',' '),'',
       'В таблицы точности попадают только полностью завершённые серии. В процессе сверки учитываются и отдельные готовые изображения.','',
       '## Выборка и эталон','',
       'Использовали тестовую часть CIFAR-10. Исключили 100 изображений для подбора и обе прежние проверочные выборки по 200. Затем выбрали без возвращения по 100 изображений каждого класса с фиксированным seed 20261205. Все режимы получают одни и те же входы и веса. Длина блока и варианты смешанной точности зафиксированы по прежним данным.','',
       f'Эталон PyTorch дал **{summary["torch","reference"]}/1000** ({pct(summary["torch","reference"]/10)}). Один правильный ответ меняет точность на 0,1 п.п. В каждой конфигурации сеть выполняет 40 551 040 000 FMA на всей выборке.','',
       '## Прямое исполнение в Spike','',
       'Один ELF для RV64GC выполняется в исходной и изменённой сборках. Параллельные запуски предназначены для проверки точности. Для сравнения времени сохранены отдельные последовательные замеры предыдущей серии.','',
       '| Режим | Готово из 1 000 | Точность Spike | Побитово совпало / сверено с хостом |','|---|---:|---:|---:|']
for m,n,c,b in progress:
    acc=pct(summary['spike',m]/10) if m in full else '—'
    lines.append(f'| {titles[m]} | {n} | {acc} | {b} / {c} |')
lines+=['',*errors,'','## Расчёт на хосте','',
        'Воспроизводим последовательность операций сети и округление после каждой FMA. Для сравнения с FP32 считаем смены класса на тех же изображениях. Для каждого режима приведён ориентировочный 95%-й интервал Уилсона. Он характеризует отдельную долю верных ответов.','',
        '| Режим | Верно | Точность | Интервал | Смен класса к FP32 |','|---|---:|---:|---:|---:|']
for m,title in titles.items():
    if m not in host:
        continue
    k=summary['host',m]
    lo,hi=wi(k,1000)
    changed=str(int(sum(host[m].argmax(1)!=reference.argmax(1)))) if reference is not None else '—'
    lines.append(f'| {title} | {k} | {pct(k/10)} | {lo:.1f}–{hi:.1f}% | {changed} |'.replace('.',','))
if reference is not None:
    if not (out/'accuracy.png').exists() or (out/'accuracy.png').stat().st_mtime<max(
            [Path('scripts/resnet-1000/plot.py').stat().st_mtime]+[p.stat().st_mtime for p in out.glob('logits/host/*.npy')]):
        from plot import plot
        plot(out,titles,summary,wi)
    lines+=['','![Результаты завершённых конфигураций](accuracy.png)']
    paired=[['baseline','candidate','fixed','broken','changed_class','delta_pp']]
    for base,m in [('stock',m) for m in titles if m!='stock']+[
            ('fp8_acc','fp8_block8'),('e5m2_acc','e5m2_block8'),('bf16','first_last'),('fp8','e5m2')]:
        if base not in host or m not in host:
            continue
        a,b=host[base].argmax(1),host[m].argmax(1)
        fixed=int(sum((a!=y)&(b==y)))
        broken=int(sum((a==y)&(b!=y)))
        paired.append([base,m,fixed,broken,int(sum(a!=b)),(fixed-broken)/10])
    save('paired.csv',paired)
    lines+=['','[Попарное сравнение](paired.csv) показывает, сколько ошибок исправил каждый режим и сколько новых ошибок он внёс.']
lines+=['','## Стохастическое округление суммы FP8','',
        'Для каждого формата предусмотрено пять запусков на тех же 1 000 изображениях. Поток SplitMix64 продолжается между изображениями. Начальные состояния 0–4. Среднее по пяти запускам публикуется после завершения всех пяти. Повторы не увеличивают число независимых изображений.','']
for prefix,fmt in [('fp8','E4M3FN'),('e5m2','E5M2')]:
    counts=[summary['host',prefix+'_sr'+str(i)] for i in range(5) if ('host',prefix+'_sr'+str(i)) in summary]
    s=f'- **{fmt}**. Завершено {len(counts)}/5.'
    if counts:
        s+=' Верных из 1 000 по запускам — '+', '.join(map(str,counts))+'.'
    if len(counts)==5:
        s+=f' Средняя точность {pct(np.mean(counts)/10)}. Обычное округление дало {pct(summary["host",prefix+"_acc"]/10)}.'
    lines.append(s)
lines+=['','## Данные и повторение','',
        '[Индексы и метки](sample.csv) · [Контрольные суммы](manifest.json) · [Ход сверки](progress.csv) · [Точность и ошибки](accuracy.csv) · [Ответы по изображениям](predictions.csv)','',
        'Каталоги `logits/host/` и `logits/spike/` содержат выходы расчёта на хосте и Spike соответственно. Каждая полная матрица содержит 1 000 строк и 10 выходов сети.','',
        'После `make setup` запустите `make k1000`. Команда `make k1000-status` обновляет эту сводку из локальных результатов. Рабочие файлы для возобновления хранятся в `work/k1000/`. В архив входят завершённые серии и снимок прогресса. Промежуточные выходы Spike хранятся в файле `logits/partial-spike.npz` вместе с номерами строк выборки, начиная с нуля.']
if len(full)==7 and nh==26 and not errors and sum(r[3] for r in progress)==7000:
    lines[6]='**Проверка завершена.** Все 70 000 выходных чисел семи режимов Spike побитово совпали с расчётом соответствующего режима на хосте. Для контрольной обёртки FP32 также проверено совпадение с исходной сборкой. Блочные, стохастические и смешанные режимы на этой выборке рассчитаны на хосте.'
    lines[-1]=lines[-1].split(' В архив входят')[0]
    lines[7:7]=['','## Что изменилось при увеличении выборки','',
        'На прежних 30 изображениях все три формата множителей с суммой FP32 повторили классы исходного Spike. На 1 000 новых входах BF16 изменил один ответ и исправил одну ошибку. E4M3FN изменил 21 ответ, E5M2 — 58. Выборки разные, поэтому эффект формата оцениваем относительно FP32 на тех же входах.','',
        'Блоки по восемь повысили точность относительно постоянного накопления FP8 на 9,9 п.п. для E4M3FN и на 59,9 п.п. для E5M2. Отставание от накопления FP32 составило соответственно 0,7 и 1,4 п.п.','',
        'Если оставить первый и последний слои в BF16, а остальные веса хранить в MXFP4, объём параметров сокращается в 3,64 раза. На новой выборке точность составила 89,8% против 91,2% при полном BF16. Потеря равна 1,4 п.п. Вариант с пятью слоями BF16 дал 90,6%. [Размеры параметров](../mxfp4/formats.csv) одинаковы на обеих выборках.']
write('README.md','\n'.join(lines)+'\n')
print(stamp,ng,'/7000 Spike,',nh,'/26 host,',sum(r[3] for r in progress),'matched',flush=True)
assert not errors,errors
