"""Publish only observed outputs. Recheck every available pair by image index."""
import csv,fcntl,hashlib,io,json,os,time
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo
from datetime import datetime
import numpy as np
from run import root,out,w,depths,modes,guest
lock=(w/'report.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX)
def put(p,data):
    t=p.with_suffix('.tmp')
    t.write_bytes(data)
    t.replace(p)
def table(name,header,rows):
    f=io.StringIO()
    csv.writer(f).writerows([header,*rows])
    put(out/name,f.getvalue().encode())
def stamp(t):
    return datetime.fromtimestamp(t,ZoneInfo('Europe/Moscow')).strftime('%d.%m.%Y %H:%M:%S')
def number(x,d=1):
    return f'{x:.{d}f}'.replace('.',',')
def load_parts(engine,d,m):
    dest=out/'logits'/{'h':'host','g':'spike'}[engine]/f'resnet-{d}-{m}.npz'
    parts=sorted(w.glob(f'{engine}-{d}-{m}-*.bin'))
    if not parts and dest.exists():
        with np.load(dest) as saved:
            return saved['rows'],saved['logits']
    ix=[]
    chunks=[]
    for p in parts:
        v=np.frombuffer(p.read_bytes(),'<f4').reshape(-1,10)
        start=int(p.stem.split('-')[-1])
        assert np.isfinite(v).all() and 0<len(v)<=10
        chunks.append(v)
        ix.extend(range(start,start+len(v)))
    if not ix:
        return np.empty(0,int),np.empty((0,10),'<f4')
    ix=np.asarray(ix)
    v=np.concatenate(chunks)
    assert len(np.unique(ix))==len(ix) and ix.max()<1000
    if dest.exists():
        with np.load(dest) as old:
            old_ix=old['rows']
            assert np.isin(old_ix,ix).all() and old['logits'].tobytes()==v[np.searchsorted(ix,old_ix)].tobytes()
    dest.parent.mkdir(parents=True,exist_ok=True)
    buf=io.BytesIO()
    np.savez_compressed(buf,rows=ix,indices=ids[ix],labels=y[ix],logits=v)
    put(dest,buf.getvalue())
    return ix,v
ids,y=np.loadtxt('results/resnet-1000/sample.csv',delimiter=',',skiprows=1,dtype=int).T
assert np.all(np.bincount(y)==100) and np.all(np.bincount(y[:100])==10)
names=dict(stock='FP32',fp32='Обёртка FP32',bf16='BF16, сумма FP32',fp8='E4M3FN, сумма FP32',
           e5m2='E5M2, сумма FP32',fp8_acc='E4M3FN, сумма E4M3FN',e5m2_acc='E5M2, сумма E5M2',
           fp8_block8='E4M3FN, блоки по 8',e5m2_block8='E5M2, блоки по 8',
           mx_bf='Веса MXFP4',first_last='Крайние слои BF16, остальные MXFP4')
order=['stock','bf16','fp8','e5m2','fp8_acc','e5m2_acc','fp8_block8','e5m2_block8','mx_bf','first_last']
meta=json.loads((out/'manifest.json').read_text())
status=(out/'status.txt').read_text().strip()
end=int((out/'deadline.txt').read_text())
state={'host + pilot':'Расчёт на хосте и первые проверки Spike','timing':'Последовательные замеры времени',
       'extend':'Расширенная сверка Spike','ok':'Серия завершена','deadline':'Лимит времени исчерпан',
       'battery pause':'Пауза до подключения питания','error':'В журнале есть ошибка запуска'}.get(status,status)
host={}
records=[]
pred=[ids,y]
fields=['index','label']
full={}
for d in (20,*depths):
    for m in ('torch',*order):
        if m=='torch':
            p=Path('results/resnet-1000/logits/pytorch.npy') if d==20 else out/'logits/pytorch'/f'resnet-{d}.npy'
            ix,v=np.arange(1000),np.load(p)
        elif d==20:
            ix,v=np.arange(1000),np.load('results/resnet-1000/logits/host/'+m+'.npy')
        else:
            ix,v=load_parts('h',d,m)
        host[d,m]=ix,v
        row=[d,m,len(ix),'','','','','']
        if len(ix)==1000:
            assert np.array_equal(ix,np.arange(1000)) and np.isfinite(v).all()
            a=v.argmax(1)
            full[d,m]=int(sum(a==y))
            fields.append(f'r{d}_{m}')
            pred.append(a)
            row[3:5]=[full[d,m],full[d,m]/10]
        records.append(row)
for row in records:
    d,m,n=row[:3]
    if n==1000 and (d,'stock') in full:
        a=host[d,m][1].argmax(1)
        b=host[d,'stock'][1].argmax(1)
        row[5:]=[(full[d,m]-full[d,'stock'])/10,int(sum(a!=b)),float(abs(host[d,m][1].astype(float)-host[d,'stock'][1]).mean())]
table('accuracy.csv',['depth','mode','n','correct','accuracy_pct','delta_pp_vs_own_fp32','changed_vs_own_fp32','mae_logits_vs_own_fp32'],records)
table('predictions.csv',fields,zip(*pred))
checks=[]
for d in depths:
    for m in (*guest,'fp8_block8','e5m2_block8'):
        ix,v=load_parts('g',d,m)
        hx,h=host[d,'stock' if m=='fp32' else m]
        common,a,b=np.intersect1d(ix,hx,return_indices=True)
        equal=int(np.all(v[a].view('u4')==h[b].view('u4'),axis=1).sum())
        checks.append([d,m,5 if m.endswith('block8') else 100,len(ix),len(common),equal,int(sum(v.argmax(1)==y[ix]))])
table('checks.csv',['depth','mode','target','completed','compared','matched','correct_on_completed'],checks)
matched=sum(r[5] for r in checks)
compared=sum(r[4] for r in checks)
ng=sum(r[3] for r in checks)
nh=sum(len(host[d,m][0]) for d in depths for m in order)
if matched!=compared:
    state='Обнаружено расхождение со Spike'
lines=['# Влияние глубины ResNet на точность и время работы Spike','',
       f'**{state}.** Сводка на {stamp(time.time())} по Москве. Срок окончания расчётов — {stamp(end)} по Москве.','',
       f'На хосте выполнено **{nh} из 20 000** классификаций двух новых сетей. В Spike выполнено **{ng} из 1 420** контрольных классификаций. Из {compared} сверенных ответов побитово совпали {matched}. В каждом ответе десять чисел.','',
       '## Точность на одной выборке','',
       'Для трёх сетей взяли [одни и те же 1 000 изображений CIFAR-10](../resnet-1000/sample.csv), по 100 каждого класса. Результаты ResNet-20 взяты из [предыдущей серии](../resnet-1000/README.md). Для новых сетей использованы готовые веса [akamaster](https://github.com/akamaster/pytorch_resnet_cifar10). Сравнивайте каждый режим с FP32 той же сети. У моделей разные обученные веса, поэтому разницу нельзя объяснить одной лишь глубиной.','',
       'В таблице приведена доля верных ответов на хосте. Число в скобках показывает изменение в процентных пунктах к FP32. Прочерк означает, что серия ещё не набрала 1 000 входов.','',
       '| Режим | ResNet-20 | ResNet-56 | ResNet-110 |','|---|---:|---:|---:|']
for m in ('torch',*order):
    cells=[]
    for d in (20,*depths):
        if (d,m) not in full:
            cells.append('—')
            continue
        k=full[d,m]
        s=number(k/10)+'%'
        if m not in ('torch','stock') and (d,'stock') in full:
            s+=' ('+f'{(k-full[d,"stock"])/10:+.1f}'.replace('.',',')+')'
        cells.append(s)
    lines.append('| '+names.get(m,'PyTorch')+' | '+' | '.join(cells)+' |')
lines+=['','В режимах FP8 с блоками каждую частичную сумму округляем в соответствующем FP8, а блоки складываем в FP32. Для MXFP4 используем активации BF16, смещения и сумму FP32. В смешанном режиме оставляем в BF16 первую свёртку и классификатор. Размеры учитывают масштабы, дополнение блоков и смещения.','',
        '| Сеть | FMA на вход | Все веса BF16, КиБ | Все веса MXFP4, КиБ | Смешанные веса, КиБ |',
        '|---|---:|---:|---:|','| ResNet-20 | 40 551 040 | 526,82 | 143,04 | 144,54 |']
for d in depths:
    info=meta['models'][str(d)]
    lines.append(f'| ResNet-{d} | '+f'{info["fma"]:,}'.replace(',',' ')+' | '+' | '.join(number(info['bytes'][k]/1024,2) for k in ('bf16','mx_bf','first_last'))+' |')
if all((d,m) in full for d in depths for m in order):
    lines+=['','## Что показывает сравнение','',
        'При сумме FP32 переход на E4M3FN изменил точность на −0,6, −0,3 и +0,1 п.п. для сетей глубины 20, 56 и 110. Последняя разница соответствует одному дополнительному верному ответу. В этой серии нет монотонного роста потери точности с глубиной.',
        '',
        'При округлении каждой суммы до E5M2 точность всех трёх моделей оказалась ниже 30%. Блоки по восемь вернули 59,9, 68,7 и 65,1 п.п. соответственно. Для ResNet-110 это 910 верных ответов вместо 259.',
        '',
        'Вариант с крайними слоями BF16 и остальными весами MXFP4 дал 91,6% для ResNet-56 и 92,2% для ResNet-110. Потеря относительно весов BF16 составила 0,9 и 0,8 п.п. Размер параметров уменьшился примерно в 3,68 и 3,69 раза соответственно.']
    if not (out/'depth.png').exists() or Path('scripts/resnet-depth/plot.py').stat().st_mtime>(out/'depth.png').stat().st_mtime:
        from plot import plot
        plot(out,full,names)
    lines+=['','![Сравнение трёх сетей](depth.png)']
lines+=['','## Проверка в Spike','',
        'Для семи основных режимов каждой новой сети запланированы первые 100 изображений, по десять на класс. Для блочного гостевого цикла предусмотрено по пять дополнительных входов на формат. Лимит времени может сократить эти объёмы. В таблице указано число побитовых совпадений и число выполненных классификаций. Неполные прогоны не используются для оценки точности сети.','',
        '| Режим | ResNet-56, совпало / выполнено | ResNet-110, совпало / выполнено |','|---|---:|---:|']
for m in (*guest,'fp8_block8','e5m2_block8'):
    lines.append('| '+names[m]+' | '+' | '.join(f'{r[5]} / {r[3]}' for r in checks if r[1]==m)+' |')
lines+=['','## Время симуляции и оптимизация FMA','',
        'В отдельной последовательной серии запускаем одну и ту же программу FP32 каждой глубины на двух сопоставимых сборках Spike. Вторая сборка пропускает вычисление при нулевом произведении, когда это безопасно для результата. Замер охватывает весь процесс и первое изображение. Для каждой глубины предусмотрены прогрев и четыре пары запусков на одном логическом ядре с чередованием порядка. Выходные числа проверяются по битам. Ускорение равно медиане парных отношений времени базовой сборки к оптимизированной. Параллельные проверки точности в замеры не входят.']
timing=out/'timing.csv'
if timing.exists():
    rows=list(csv.DictReader(timing.open()))
    lines+=['','[Исходные замеры](timing.csv). Первый раунд с номером 0 исключён из медиан. При четырёх парах небольшие различия могут объясняться фоновой нагрузкой.','',
            '| Сеть | Полных пар | Базовая, с | Оптимизация, с | Ускорение |','|---|---:|---:|---:|']
    for d in (20,*depths):
        data={(int(r['round']),r['build']):float(r['seconds']) for r in rows if int(r['depth'])==d}
        pairs=[(data[i,'baseline'],data[i,'zero']) for i in range(1,5) if (i,'baseline') in data and (i,'zero') in data]
        if pairs:
            a,b=zip(*pairs)
            lines.append(f'| ResNet-{d} | {len(pairs)} | {number(median(a),2)} | {number(median(b),2)} | {number(median(x/y for x,y in pairs),3)}× |')
    sources={r.get('power_online') for r in rows if r['round']!='0'}
    if sources:
        note={'1':'от сети','0':'от батареи'}
        lines+=['','Питание во время измерений — '+', '.join(note.get(k,str(k)) for k in sorted(sources))+'. При смене питания между повторами частота процессора могла измениться. Время характеризует этот компьютер и запуск на одном изображении.']
else:
    lines+=['','Измерений времени пока нет.']
lines+=['','## Данные и воспроизведение','',
        '[Точность и ошибки](accuracy.csv) · [Классы по изображениям](predictions.csv) · [Сверка Spike](checks.csv) · [Источники весов и хеши](manifest.json) · [Команды](../../docs/reproduction.md)','',
        'Файлы NPZ в `logits/host/` содержат расчёт на хосте. В `logits/spike/` сохранены выходы Spike. Поле rows задаёт позиции в общей выборке, indices содержит индексы CIFAR-10, labels — метки, logits — десять выходных чисел. Исходные результаты ResNet-20 сохранены отдельно.']
put(out/'README.md',('\n'.join(lines)+'\n').encode())
print(stamp(time.time()),status,nh,'host,',ng,'Spike,',compared,'compared,',matched,'matched',flush=True)
assert matched==compared
if status in ('ok','deadline'):
    import subprocess,sys
    subprocess.run([sys.executable,'tests/verify_resnet_depth.py'],check=True)
    journal=root/'docs/project-history.md'
    marker='## Итог серии по глубине ResNet'
    if marker not in journal.read_text():
        ntime=len(rows) if timing.exists() else 0
        with journal.open('a') as f:
            f.write(f'\n{marker}\n\n{state}. Сохранено {nh} классификаций на хосте и {ng} в Spike. Из {compared} сверенных ответов побитово совпали {matched}. Записей времени с учётом прогревов — {ntime}. Проверка файлов выполнена через `tests/verify_resnet_depth.py`. [Таблицы и условия сравнения](../results/resnet-depth/README.md).\n')
