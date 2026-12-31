"""按来源、时间等距抽取，没有使用预测结果。生成供目视检查的本机缩略图。"""
from backtest import *
rows=list(csv.DictReader((HERE/'samples.csv').open()))
audit=[]
for ch in ('ch01','ch03','ch04','ch07','ch14'):
    chosen=[]
    for tag,n in [('pos',12),('motion',8),('neg',4)]:
        a=[r for r in rows if r['channel']==ch and r['tag']==tag]
        print(ch,tag,len(a))
        chosen.extend(a[int(len(a)*(i+.5)/n)] for i in range(n))
    imgs=[]
    for i,r in enumerate(chosen):
        audit.append(dict(id=f'{ch}_{i:02}',path=r['path']))
        img=cv2.resize(cv2.imread(str(WEB/r['path'])),(320,240),interpolation=cv2.INTER_AREA)
        imgs.append(cv2.putText(img,str(i),(1,18),0,.6,(0,255,255),2))
    cv2.imwrite(str(OUT/f'{ch}.jpg'),np.vstack([np.hstack(imgs[i:i+4]) for i in range(0,len(imgs),4)]),[1,95])
save('audit.csv',audit)
