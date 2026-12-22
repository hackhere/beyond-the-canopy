"""Build a fresh snapshot and training manifests using complete local files only."""
import csv, json, datetime, collections
from canopy.data.download import D,ROOT,readcsv

def save_csv(name,rows):
    if not rows:return
    with name.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)

def main():
    report=[]
    def entry(name,count,goal,detail):
        report.append([name,str(count),str(goal),detail])
    for name in ['wgh','wgh-unlabelled']:
        ix=D/name/'members.json'
        members=json.loads(ix.read_text()) if ix.exists() else {}
        complete=[{'file':f,'bytes':x[3]} for f,x in members.items() if (D/name/'media'/f).exists()
                  and (D/name/'media'/f).stat().st_size==x[3]]
        save_csv(D/name/'available.csv',complete)
        entry(name,len(complete),len(members) if name=='wgh' else 20,'FLAC recordings. Full index contains '+str(len(members))+' entries.')
    clips=[r for r in readcsv(D/'esc50/esc50.csv') if (D/'esc50/audio'/r['filename']).is_file()]
    save_csv(D/'esc50/available.csv',clips)
    entry('ESC-50',len(clips),2000,'WAV clips. '+str(len({r['category'] for r in clips}))+' categories locally.')
    for name in ['caltech','inaturalist','swg']:
        manifest=D/name/'manifest.csv'
        if not manifest.exists():continue
        items=readcsv(manifest)
        available=[r for r in items if (D/name/r['file']).is_file()]
        save_csv(D/name/'available.csv',available)
        entry(name,len(available),len(items),'Selected images. '+', '.join(f'{k} {v}' for k,v in collections.Counter(r['label'] for r in available).items()))
    pairs=D/'mammalps/pairs.csv'
    if pairs.exists():
        rows=readcsv(pairs);done=[a for a in rows if all((D/'mammalps/media'/a[key]).exists() for key in ['video','audio'])]
        save_csv(D/'mammalps/available.csv',done)
        entry('MammAlps',len(done),len(rows),'Complete synchronized pairs in chosen subset.')
    for name in ['gbif-india','wgh-weather','ooty-weather']:
        p=D/'ecology'/(name+'.json')
        if p.exists():
            data=json.loads(p.read_text(encoding='utf8'))
            entry(name,len(data.get('results',data.get('daily',{}).get('time',[]))),'regional','occurrences' if 'results' in data else 'daily weather rows')
    for name in ['ecology/worldcover-N09E075.tif','caltech/boxes.json','swg/labels.zip','swg/boxes.zip','caltech/labels.zip']:
        entry(name,int((D/name).exists()),1,'File present' if (D/name).exists() else 'Incomplete')
    header=['# Local dataset inventory','',f'Last refreshed {datetime.datetime.now().astimezone().isoformat(timespec="seconds")}.',
            'Run `python -m canopy.data.status` to update. Only completed local media count. The target can be a subset. See SOURCES.md.',
            '', '| Source | Ready | Target | Unit |','|---|---:|---:|---|']
    text='\n'.join(header+['| '+' | '.join(row)+' |' for row in report])+'\n'
    (D/'STATUS.md').write_text(text,encoding='utf8')
    print(text)
if __name__=='__main__':main()
