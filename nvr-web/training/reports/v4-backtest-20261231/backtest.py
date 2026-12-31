"""离线缓存各候选的逐图输出，图片留在本机。"""
from export_models import WEB,OUT,V4,MODELS,package,digest
from pathlib import Path
import csv,json,sys,os,time,datetime
import cv2,numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(WEB),str(WEB/'training'),str(HERE.parent/'v3-ce-20261230')]
from evaluate import load_split,score
from infer import SRC,detect,check
from replay import inputs,AdaptiveTracker,merge_detail
from hd_e2 import window
from e2_policy import RecentTracks,decide

def save(name,rows):
    with (HERE/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def manifest():
    blocked=set()
    for v in range(1,5):
        for r in csv.DictReader((WEB/f'training-output/v{v}/dataset/manifest.csv').open()):
            if r['split']!='test':
                blocked.update((r['image_sha256'],r.get('input_sha256')))
    rows=[]
    seen=set()
    def add(group,path,ch,tag):
        h=digest(path)
        if group=='capture' and (h in blocked or h in seen):return
        assert h not in blocked and h not in seen
        seen.add(h)
        rows.append(dict(group=group,channel=ch,tag=tag,path=str(path.relative_to(WEB)),sha256=h))
    for v in (2,4):
        d=WEB/f'training-output/v{v}/dataset'
        for n,(ch,gt) in load_split(d,'test')[1].items():
            add(f'v{v}',d/'images/test'/n,ch,'test')
    for ch in ['ch01','ch03','ch04','ch07','ch14']:
        for tag in ('pos','motion','neg'):
            for p in sorted((WEB/'dataset-capture'/tag).glob(f'{ch}_*.jpg')):
                if '20261230_110000'<=p.name[5:20]<'20261231_092500':
                    add('capture',p,ch,tag)
    save('samples.csv',rows)
    print('samples',len(rows),flush=True)
    return rows

def images(m,rows):
    from check_export import load_backend
    infer,_=load_backend(package(m),640,1)
    start=time.monotonic()
    with (OUT/f'{m}.jsonl').open('w') as f:
        for i,r in enumerate(rows):
            p=WEB/r['path']
            check(p,r['sha256'])
            d=infer(cv2.imread(str(p)))
            assert np.isfinite(d).all()
            print(json.dumps([r['path'],d.tolist()]),file=f)
            if i%500==0:
                f.flush()
                print(m,i,round(time.monotonic()-start,1),flush=True)
            time.sleep(.004)

if __name__=='__main__':
    cv2.setNumThreads(1)
    if sys.argv[1]=='samples': manifest()
    else: images(sys.argv[1],list(csv.DictReader((HERE/'samples.csv').open())))
