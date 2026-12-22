"""Resumable data fetchers for this project. Python 3.12, standard library only."""
import argparse, csv, datetime, hashlib, io, json, os, random, shutil, struct, sys, time
import urllib.request as http
import zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / 'datasets'
W = 'https://zenodo.org/records/16881041/files/'
C = 'https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/'
S = 'https://storage.googleapis.com/public-datasets-lila/swg-camera-traps/'
E = 'https://raw.githubusercontent.com/karolpiczak/ESC-50/master/'
archives = {
 'wgh': (W+'soundscape_data.zip?download=1',9492839299),
 'wgh-unlabelled': (W+'unlabeled_soundscape_data.zip?download=1',40334255538),
 'mammalps': ('https://zenodo.org/records/15588220/files/mammalps_v1.zip?download=1',87857700360)}
files = {
 'wgh/species.csv':W+'species.csv?download=1',
 'wgh/annotation.csv':W+'annotation.csv?download=1',
 'wgh/recording_location.txt':W+'recording_location.txt?download=1',
 'esc50/esc50.csv':E+'meta/esc50.csv', 'esc50/LICENSE':E+'LICENSE',
 'caltech/labels.zip':C+'labels/caltech_camera_traps.json.zip',
 'caltech/boxes.json':C+'labels/caltech_bboxes_20200316.json',
 'caltech/splits.json':C+'CaltechCameraTrapsSplits_v0.json',
 'swg/boxes.zip':S+'swg_camera_traps.bounding_boxes.with_species.zip',
 'swg/labels.zip':S+'swg_camera_traps.zip',
 'ecology/worldcover-N09E075.tif':'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N09E075_Map.tif',
 'ecology/gbif-india.json':'https://api.gbif.org/v1/occurrence/search?country=IN&hasCoordinate=true&taxonKey=212&decimalLatitude=11,11.8&decimalLongitude=76.3,77.2&limit=300',
 'ecology/ooty-weather.json':'https://archive-api.open-meteo.com/v1/archive?latitude=11.41&longitude=76.7&start_date=2020-01-01&end_date=2020-12-31&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=Asia%2FKolkata',
 'ecology/wgh-weather.json':'https://archive-api.open-meteo.com/v1/archive?latitude=10.3&longitude=77.2&start_date=2018-07-01&end_date=2021-01-31&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=Asia%2FKolkata'}

def log(*args):
    print(datetime.datetime.now().isoformat(timespec='seconds'),*args,flush=True)

def enough(n):
    if shutil.disk_usage(ROOT).free < 25_000_000_000+n:
        raise RuntimeError('Paused to keep at least 25 GB free on the project drive.')

def fetch(url,path,span=None):
    path=Path(path)
    if path.is_file() and path.stat().st_size and (not span or path.stat().st_size==span[1]-span[0]+1):return
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+'.part')
    for attempt in range(4):
        try:
            offset=tmp.stat().st_size if tmp.exists() else 0
            start,end=span or (0,None)
            if span and offset>=end-start+1:offset=0
            headers={'User-Agent':'CanopyStudentResearch/1.0','Accept-Encoding':'identity'}
            if span or offset:headers['Range']=f'bytes={start+offset}-{end if end is not None else ""}'
            with http.urlopen(http.Request(url,headers=headers),timeout=90) as resp:
                if resp.status==206:
                    if not resp.headers.get('Content-Range','').startswith(f'bytes {start+offset}-'):raise ValueError('Incorrect byte range')
                elif span:raise ValueError('Server did not return a partial response')
                else:offset=0
                size=int(resp.headers.get('Content-Length',0))
                enough(size)
                with tmp.open('ab' if offset else 'wb') as out:
                    while chunk:=resp.read(65536):out.write(chunk)
            got=tmp.stat().st_size
            if not got or (size and got!=offset+size) or (span and got!=end-start+1):raise EOFError(f'incomplete {got}')
            with tmp.open('rb') as f: first=f.read(12)
            for ext,magic in [('.jpg',b'\xff\xd8'),('.wav',b'RIFF'),('.zip',b'PK'),('.tif',b'II')]:
                if path.suffix.lower()==ext and not first.startswith(magic):
                    tmp.unlink();raise ValueError('Unexpected format')
            tmp.replace(path)
            return
        except Exception as ex:
            if attempt==3 or getattr(ex,'code',0) in [401,403,404] or isinstance(ex,RuntimeError):raise
            time.sleep(30 if getattr(ex,'code',0)==429 else 2**attempt)

def run(jobs,fn,workers=4):
    def safe(item):
        try:fn(item);return True
        except Exception as e: log('FAILED',str(item)[:120],str(e));return False
    errors=0
    log('Starting',len(jobs),'items')
    with ThreadPoolExecutor(workers) as pool:
        for n,ok in enumerate(pool.map(safe,jobs),1):
            errors+=int(not ok)
            if n%20==0 or n==len(jobs):log(n,'of',len(jobs),'failed',errors)
    if errors:raise RuntimeError('Retry to resume failed files.')

def index(key):
    url,size=archives[key]
    base=D/key
    base.mkdir(parents=True,exist_ok=True)
    tail=base/'end.bin'
    fetch(url,tail,(size-65536,size-1))
    buf=tail.read_bytes()
    i=buf.rindex(b'PK\x05\x06')
    pos=struct.unpack_from('<L',buf,i+16)[0]
    if pos==0xffffffff:
        z=buf.rindex(b'PK\x06\x06',0,i)
        pos=struct.unpack_from('<Q',buf,z+48)[0]
    path=base/'index.bin'
    fetch(url,path,(pos,size-1))
    with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as z:
        ordered=sorted(z.infolist(),key=lambda a:a.header_offset)
    items={}
    for n,obj in enumerate(ordered):
        off=obj.header_offset+pos
        last=ordered[n+1].header_offset+pos-1 if n+1<len(ordered) else pos-1
        if not obj.is_dir():
            items[obj.filename]=[off,last,obj.compress_size,obj.file_size,obj.CRC,obj.compress_type]
    (base/'members.json').write_text(json.dumps(items,indent=1),encoding='utf8')
    log(key,len(items),'files',list(items)[:3])
    return items

def extract(key,items,name):
    url,_=archives[key]
    base=D/key
    path=(base/'media'/name).resolve()
    if not path.is_relative_to((base/'media').resolve()): raise ValueError('Invalid file path')
    left,right,compressed,expected,crc,method=items[name]
    if path.exists() and path.stat().st_size==expected:return
    enough(expected+compressed)
    raw=path.with_name(path.name+'.segment')
    fetch(url,raw,(left,right))
    tmp=path.with_name(path.name+'.partial')
    with raw.open('rb') as src, tmp.open('wb') as out:
        header=src.read(30)
        assert header[:4]==b'PK\x03\x04' and method in (0,8)
        src.seek(sum(struct.unpack_from('<HH',header,26)),1)
        dec=zlib.decompressobj(-15) if method else None
        remaining=compressed
        checksum=0
        while remaining:
            chunk=src.read(min(remaining,262144))
            if not chunk:raise EOFError(name)
            remaining-=len(chunk)
            data=dec.decompress(chunk) if dec else chunk
            checksum=zlib.crc32(data,checksum)
            out.write(data)
    if checksum!=crc or tmp.stat().st_size!=expected:
        raw.unlink();raise ValueError('CRC mismatch')
    tmp.replace(path)
    raw.unlink()

def readcsv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('task',choices=['metadata','index','esc50','wgh','mammalps','wgh-unlabelled','esc-archive'])
    ap.add_argument('--limit',type=int,default=None)
    args=ap.parse_args()
    if args.task=='metadata':
        (D/'source-urls.json').write_text(json.dumps({**files,**archives},indent=2))
        run(list(files),lambda k:fetch(files[k],D/k),5)
    elif args.task=='index':run(list(archives),index,3)
    elif args.task=='esc-archive':
        fetch('https://codeload.github.com/karolpiczak/ESC-50/zip/refs/heads/master',D/'esc50'/'master.zip')
    elif args.task=='esc50':
        records=readcsv(D/'esc50/esc50.csv')
        records.sort(key=lambda a:(a['category'] not in ['rain','wind','thunderstorm','engine','airplane','chainsaw','helicopter','water_drops','sea_waves','train','crackling_fire','pouring_water'],int(a['fold']),a['filename']))
        run([a['filename'] for a in records][:args.limit],lambda name:fetch(E+'audio/'+name,D/'esc50/audio'/name),6)
    else:
        key=args.task
        ix=D/key/'members.json'
        members=json.loads(ix.read_text()) if ix.exists() else index(key)
        names=list(members)
        if key=='wgh':
            counts={}
            for a in readcsv(D/'wgh/annotation.csv'):
                counts.setdefault(a['Filename'],[]).append(a['Species eBird Code'])
            target=['gyhcaf1','mawthr1','rewbul','grewar3','kerlau2','barfly1']
            def score(f):
                cnt=counts.get(f,[])
                return sum(min(10,cnt.count(c)) for c in target)
            names.sort(key=score,reverse=True)
            demo=next((D/'starter/audio').glob('WGH*.flac'), None)
            if demo is not None and demo.name in members:
                dest=D/key/'media'/demo.name
                dest.parent.mkdir(exist_ok=True,parents=True)
                if not dest.exists() and zlib.crc32(demo.read_bytes())==members[demo.name][4]:shutil.copyfile(demo,dest)
        elif key=='mammalps':
            names=[n for n in names if n.lower().endswith(('.mp4','.avi','.wav','.flac','.mkv','.csv','.json','.txt','.md')) and '__MACOSX' not in n]
            names.sort(key=lambda n:members[n][3])
        run(names[:args.limit],lambda n:extract(key,members,n),3)

if __name__=='__main__':main()
