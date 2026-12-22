"""Offline checks for the training data and baseline models."""
import json,csv,subprocess,sys,zipfile
import numpy as np
from pathlib import Path
from PIL import Image
from canopy.data.download import ROOT,D,readcsv
from canopy.train.baseline import picture, frames, spectrum, sigmoid, softmax

def verify():
    for source in ['caltech','swg','inaturalist']:
        path=D/source/'manifest.csv'
        if not path.exists():continue
        paths=[D/source/r['file'] for r in readcsv(path) if (D/source/r['file']).exists()]
        for p in paths:
            with Image.open(p) as im:im.verify()
        print(source,'JPEGs verified',len(paths))
    for path in sorted((ROOT/'models').glob('*.npz')):
        split=readcsv(path.with_name(path.stem+'-split.csv'))
        report=json.loads(path.with_suffix('.json').read_text())
        tr={(r['type'],r['group']) for r in split if r['split']=='train'}
        val={(r['type'],r['group']) for r in split if r['split']=='validation'}
        assert tr and val and tr.isdisjoint(val)
        assert len(split)==report['train']+report['validation']
        assert report['initialization']=='random'
        example=next(a for a in split if a['split']=='validation')
        with np.load(path,allow_pickle=False) as m:
            assert m['classes'].tolist()==report['classes']
            if path.stem=='audio':
                clip = D/'esc50/audio/1-21189-A-10.wav'
                x=spectrum(next(frames(clip if clip.exists() else D/'starter/audio/1-21189-A-10.wav'))[1])
            else:
                p=D/('caltech' if path.stem=='presence' else path.stem)/'images'/example['file']
                if not p.exists():p=D/'starter/images'/example['file']
                x=picture(p)
            z=np.tanh(np.clip((x-m['mu'])/m['sd'],-5,5)@m['A']+m['b'])@m['B']+m['c']
            assert np.all(np.isfinite(z)) and len(z)==len(report['classes'])
        print(path.stem,'reload, forward pass and split separation OK')
    pairfile=D/'mammalps/available.csv'
    if pairfile.exists():
        pair=readcsv(pairfile)[0]
        for key in ['video','audio']:
            subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(D/'mammalps/media'/pair[key]),'-f','null','-'],check=True)
        print('First paired clip and waveform decoded')
    for p in [D/'caltech/labels.zip',D/'swg/boxes.zip']:
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
    print('Both camera annotation archives verified')
if __name__=='__main__':verify()
