import time, json, random, shutil
from pathlib import Path
import torch
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL = 'blanchefort/rubert-base-cased-sentiment'
OUT = Path('practice_results')
OUT.mkdir(exist_ok=True)
if not torch.cuda.is_available():
    raise RuntimeError('Включите GPU: Среда выполнения → Сменить среду выполнения → T4 GPU')
subjects = ['расписание', 'личный кабинет', 'учебный курс', 'вебинар', 'экзамен', 'учебный материал', 'сервис поддержки', 'онлайн-занятие', 'учебное задание', 'образовательный портал']
contexts = ['На этой неделе', 'В этом семестре', 'В начале обучения', 'Во время сессии', 'В прошлом месяце', 'На текущем курсе', 'В ходе обучения', 'В этом месяце', 'На прошлой неделе', 'В последнее время']
templates = {'POSITIVE':['мне очень понравился раздел «{}»','раздел «{}» оказался удобным и полезным','я доволен тем, как организован раздел «{}»','раздел «{}» работает отлично'], 'NEGATIVE':['меня разочаровал раздел «{}»','раздел «{}» работает плохо','я недоволен тем, как организован раздел «{}»','раздел «{}» вызывает серьезные неудобства'], 'NEUTRAL':['я открыл раздел «{}»','я получил уведомление про раздел «{}»','я просмотрел раздел «{}»','я перешел в раздел «{}»']}
rows = [(f'{c} {t.format(s)}.', label) for label, ts in templates.items() for t in ts for s in subjects for c in contexts]
random.Random(42).shuffle(rows)
df = pd.DataFrame(rows[:1000], columns=['text','expected'])
df.to_csv(OUT/'reviews.csv',index=False,encoding='utf-8-sig')
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).cuda().eval()
texts = df.text.tolist()
labels = {int(k):str(v).upper() for k,v in model.config.id2label.items()}
assert set(labels.values()) == set(templates), labels
@torch.inference_mode()
def infer(items, batch):
    predictions=[]
    for i in range(0,len(items),batch):
        x=tok(items[i:i+batch],padding=True,truncation=True,max_length=128,return_tensors='pt').to('cuda')
        predictions.extend(model(**x).logits.argmax(dim=-1).cpu().tolist())
    return [labels[i] for i in predictions]
metrics=[]; predictions={}; runs=[]
for batch in [1,8,16,32,64]:
    try:
        infer(texts[:64],batch)
        for repeat in range(3):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter(); pred=infer(texts,batch); torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            runs.append(dict(batch=batch,repeat=repeat+1,seconds=elapsed,peak_mib=torch.cuda.max_memory_allocated()/1024**2,accuracy=sum(a==b for a,b in zip(pred,df.expected))/len(df),error=''))
            predictions[batch]=pred
    except RuntimeError as e:
        runs.append(dict(batch=batch,repeat=repeat+1 if 'repeat' in locals() else 0,error=str(e)))
        torch.cuda.empty_cache()
    print('Batch',batch,'finished')
r=pd.DataFrame(runs); r.to_csv(OUT/'runs.csv',index=False)
for batch,g in r.groupby('batch'):
    ok=g[g.error=='']
    if len(ok)!=3: continue
    sec=float(ok.seconds.median())
    metrics.append(dict(batch=int(batch),seconds=sec,reviews_per_second=1000/sec,peak_mib=float(ok.peak_mib.max()),accuracy=float(ok.accuracy.mean()),agreement=sum(a==b for a,b in zip(predictions[batch],predictions[1]))/1000,errors=int((g.error!='').sum()),time_std=float(ok.seconds.std())))
m=pd.DataFrame(metrics); m.to_csv(OUT/'metrics.csv',index=False)
base=m[m.batch==1].iloc[0]; best=m[m.batch>1].sort_values('seconds').iloc[0]
summary={'gpu':torch.cuda.get_device_name(0),'model':MODEL,'torch':torch.__version__,'baseline':base.to_dict(),'optimized':best.to_dict(),'speedup':float(base.seconds/best.seconds),'time_reduction_percent':float((1-best.seconds/base.seconds)*100)}
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
df['baseline']=predictions[1]; df['optimized']=predictions[int(best.batch)]; df.to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
for col,title in [('seconds','Processing time (s)'),('peak_mib','Peak allocated GPU memory (MiB)'),('accuracy','Accuracy on synthetic labels')]:
    plt.figure(); plt.bar(m.batch.astype(str),m[col]); plt.xlabel('Batch size'); plt.ylabel(title); plt.tight_layout(); plt.savefig(OUT/f'{col}.png',dpi=150); plt.close()
shutil.make_archive('practice_results','zip',OUT)
print(json.dumps(summary,ensure_ascii=False,indent=2))
