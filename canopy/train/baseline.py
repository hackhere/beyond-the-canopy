"""Train small CPU baselines from random weights with NumPy, Pillow and FFmpeg."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import csv, json, subprocess, argparse, collections, io, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from canopy.data.download import D, ROOT, readcsv

MODELS=ROOT/'models'
NOISE={'rain','wind','thunderstorm','engine','airplane','chainsaw','helicopter',
       'water_drops','sea_waves','train','crackling_fire','pouring_water'}
def frames(path):
    result=subprocess.run(['ffmpeg','-v','error','-nostdin','-i',str(path),'-vn',
                           '-ac','1','-ar','16000','-f','f32le','-'],check=True,stdout=subprocess.PIPE)
    x=np.frombuffer(result.stdout,dtype='<f4')
    if len(x)<32000:x=np.pad(x,(0,32000-len(x)))
    for i in range(0,len(x)-31999,16000):
        yield i/16000,x[i:i+32000]

def spectrum(x):
    # 32 frequency bands by 12 time bins of log spectral power, then temporal maxima.
    a=np.lib.stride_tricks.sliding_window_view(x,512)[::256][:120]
    p=np.abs(np.fft.rfft(a*np.hanning(512),axis=1)[:,1:])**2
    z=np.log(1e-8+p.reshape(120,32,8).mean(2))
    return np.r_[z.reshape(12,10,32).mean(1).ravel(),z.max(0)]

def picture(p):
    with Image.open(p) as im:
        rgb=np.asarray(ImageOps.exif_transpose(im).convert('RGB').resize((48,48)),dtype=float)/255.
    grey=rgb.mean(axis=2)
    dx,dy=np.gradient(grey)
    mag=np.hypot(dx,dy)
    orientation=np.floor((np.arctan2(dy,dx)%np.pi)*8/np.pi).astype(int)%8
    hist=np.stack([(mag*(orientation==i)).reshape(6,8,6,8).sum((1,3)) for i in range(8)])
    hist/=np.sqrt((hist**2).sum(0)+1e-5)
    return np.r_[rgb.reshape(8,6,8,6,3).mean((1,3)).ravel(),hist.ravel()]

def audio_data():
    refs=collections.defaultdict(list)
    for a in readcsv(D/'wgh/annotation.csv'):
        refs[a['Filename']].append((float(a['Start Time (s)']),float(a['End Time (s)']),a['Species eBird Code']))
    names=['gyhcaf1','mawthr1','grewar3','rewbul','environment']
    rows=[]
    for p in sorted((D/'wgh/media').glob('*.flac')):
        annotations=refs[p.name]
        for t,w in frames(p):
            active={k for start,end,k in annotations if min(t+2,end)-max(t,start)>=.1}
            if not active or not active.issubset(names[:-1]):continue
            rows.append(('field',p.name,p.name,t,spectrum(w),[int(k in active) for k in names]))
    for r in readcsv(D/'esc50/esc50.csv'):
        p=D/'esc50/audio'/r['filename']
        if r['category'] not in NOISE or not p.exists():continue
        t,w=next(frames(p))
        rows.append(('noise',r['src_file'],p.name,t,spectrum(w),[0,0,0,0,1]))
    return names,rows

def image_data(source):
    binary=source=='presence'
    if binary:source='caltech'
    manifest=D/source/'manifest.csv'
    entries=[r for r in readcsv(manifest) if (D/source/r['file']).is_file()]
    if source=='caltech':
        seen={Path(r['file']).name for r in entries}
        starter = D/'starter/labels/camera-traps.csv'
        for pick in readcsv(starter) if starter.is_file() else []:
            if pick['included']=='yes' and pick['file_name'] not in seen and (D/'starter/images'/pick['file_name']).is_file():
                entries.append(dict(file=str(D/'starter/images'/pick['file_name']),
                    label=pick['category'],camera=pick['location'],sequence=pick['seq_id']))
        if binary:
            for r in entries:r['label']='empty' if r['label']=='empty' else 'animal'
    counts=collections.Counter(r['label'] for r in entries)
    names=sorted(k for k,v in counts.items() if v>=3)
    rows=[]
    for r in entries:
        if r['label'] not in names:continue
        p=D/source/r['file']
        feature=picture(p)
        group=r.get('camera') or r.get('observer') or r['sequence']
        rows.append(('photos',group,p.name,0,feature,[int(k==r['label']) for k in names]))
    return names,rows

def grouped_split(rows,y):
    # Preserve every capture/observer group and prefer a split with support in both sets.
    pools=collections.defaultdict(set)
    for region,group,*_ in rows:pools[region].add(group)
    groups=[(r[0],r[1]) for r in rows]
    best=None
    rng=np.random.default_rng(31)
    for _ in range(128):
        held=set()
        for region,ids in pools.items():
            if len(ids)>=2:
                held.update((region,g) for g in rng.permutation(sorted(ids))[:max(1,round(.2*len(ids)))])
        val=np.array([g in held for g in groups])
        if not val.any() or val.all():continue
        score=10*(y[~val].sum(0)>0).sum()+(y[val].sum(0)>0).sum()-abs(val.mean()-.2)
        if best is None or score>best[0]:best=(score,val)
    if best is None:raise ValueError('Need independent groups for validation.')
    return best[1]

def sigmoid(z):return 1/(1+np.exp(-np.clip(z,-35,35)))
def softmax(z):
    e=np.exp(z-z.max(axis=1,keepdims=True))
    return e/e.sum(1,keepdims=True)

def train(task):
    is_audio=task=='audio'
    names,rows=audio_data() if is_audio else image_data(task)
    if len(rows)<10 or len(names)<2:raise ValueError(f'{task}: waiting for more labelled media')
    y=np.array([r[-1] for r in rows],dtype=np.float32)
    val=grouped_split(rows,y)
    if np.any(y[~val].sum(0)==0):raise ValueError(f'{task}: missing training class, fetch more examples')
    X=np.stack([r[-2] for r in rows]).astype('float32')
    mu=X[~val].mean(0)
    sd=X[~val].std(0).clip(min=1e-4)
    X=np.clip((X-mu)/sd,-5,5)
    rng=np.random.default_rng(2026)
    n,d=X.shape
    def init(i,j):return (rng.standard_normal((i,j))*np.sqrt(2/(i+j))).astype('float32')
    params=[init(d,48),np.zeros(48,dtype='float32'),init(48,len(names)),np.zeros(len(names),dtype='float32')]
    def optimize(steps,pars,grad):
        m=[np.zeros_like(q) for q in pars];v=[np.zeros_like(q) for q in pars]
        for t in range(1,steps+1):
            idx=rng.choice(np.flatnonzero(~val),size=min(48,int((~val).sum())),replace=True)
            for j,g in enumerate(grad(idx)):
                m[j]=.9*m[j]+.1*g
                v[j]=.999*v[j]+.001*g*g
                pars[j]-=.002*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-7)
    A,b,B,c=params
    # Masked reconstruction uses only training inputs. All encoder and decoder weights start random.
    U=init(48,d)
    def ae(idx):
        raw=X[idx]; mask=rng.random(raw.shape)<.25
        masked=raw*(~mask)
        h=np.tanh(masked@A+b)
        err=(h@U-raw)*mask/(len(idx)*d)
        delta=(err@U.T)*(1-h*h)
        return [masked.T@delta,delta.sum(0),h.T@err]
    optimize(120,[A,b,U],ae)
    counts=y[~val].sum(0)
    pos=np.clip(((~val).sum()-counts)/counts,.5,12)
    def classify(idx):
        x=X[idx]; target=y[idx]; h=np.tanh(x@A+b);z=h@B+c
        if is_audio:err=(sigmoid(z)-target)*(1+(pos-1)*target)
        else:err=softmax(z)-target
        err/=len(x)
        delta=(err@B.T)*(1-h*h)
        return [x.T@delta+.0001*A,delta.sum(0),h.T@err+.0001*B,err.sum(0)]
    optimize(220,params,classify)
    z=np.tanh(X@A+b)@B+c
    pred=(sigmoid(z)>=.5) if is_audio else (np.eye(len(names))[z.argmax(1)]==1)
    stats={'source':task,'seed':2026,'initialization':'random','self_supervision':'masked input reconstruction',
        'train':int((~val).sum()),'validation':int(val.sum()),'classes':names,
        'train_positives':counts.tolist(),'validation_positives':y[val].sum(0).tolist(),
        'grouping':'recording or ESC source' if is_audio else ('observer' if task=='inaturalist' else 'camera'),
        'warning':'Development split only. Small samples and shared sites can bias results. No independent test.'}
    if is_audio:
        stats['val_micro_f1']=float(2*(pred[val]*y[val]).sum()/(pred[val].sum()+y[val].sum()))
        stats['field_recordings']=len({r[1] for r in rows if r[0]=='field'})
        stats['environment_clips']=sum(r[0]=='noise' for r in rows)
    else:stats['val_accuracy']=float((pred[val].argmax(1)==y[val].argmax(1)).mean())
    MODELS.mkdir(exist_ok=True)
    with (MODELS/(task+'-split.csv')).open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['split','type','group','file','start_sec']+names)
        for isval,r in zip(val,rows):w.writerow(['validation' if isval else 'train',*r[:4],*r[-1]])
    np.savez_compressed(MODELS/(task+'.npz'),A=A,b=b,B=B,c=c,mu=mu,sd=sd,classes=names)
    (MODELS/(task+'.json')).write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats),flush=True)

def predict(task,path):
    with np.load(MODELS/(task+'.npz'),allow_pickle=False) as m:
        inputs=((t,spectrum(w)) for t,w in frames(path)) if task=='audio' else [(0,picture(path))]
        for t,x in inputs:
            x=np.clip((x-m['mu'])/m['sd'],-5,5)
            z=np.tanh(x@m['A']+m['b'])@m['B']+m['c']
            scores=sigmoid(z) if task=='audio' else softmax(z[None])[0]
            print(json.dumps(dict(time=t,scores=dict(zip(m['classes'].tolist(),scores.tolist())))))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=['audio','caltech','inaturalist','swg','presence'])
    ap.add_argument('--predict',type=Path)
    args=ap.parse_args()
    if args.predict:predict(args.task,args.predict)
    else:train(args.task)
