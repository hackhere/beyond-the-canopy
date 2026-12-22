"""Download matching MammAlps video and audio from the original benchmark splits."""
from canopy.data.download import D, extract, run, readcsv, json, csv, log
from collections import defaultdict
import argparse

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--all',action='store_true',help='Get all 6,135 AV pairs from benchmark 1')
    args=ap.parse_args()
    base=D/'mammalps'
    items=json.loads((base/'members.json').read_text())
    names=['benchmark_1/metadata/'+s+'.csv' for s in ['train','val','test']]
    run(names,lambda name:extract('mammalps',items,name),2)
    groups=defaultdict(list)
    for split,fn in zip(['train','val','test'],names):
        for row in readcsv(base/'media'/fn):
            path=row['video_path']
            vid='benchmark_1/clips/'+path
            aud='benchmark_1/audios/'+path[:-3]+'wav'
            length=float(row['end_s'])-float(row['start_s'])
            if not args.all and length<1.5:continue
            key=(split,row['species'])
            groups[key].append(dict(split=split,species=row['species'],activity=row['activity'],actions=row['actions'],
                seconds=length,video=vid,audio=aud,bytes=items[vid][2]+items[aud][2]))
    for k in groups:groups[k].sort(key=lambda a:a['bytes'])
    pairs=[group[i] for i in range(max(map(len,groups.values()))) for (split,label),group in groups.items()
           if i<len(group) and (args.all or i<({'train':35,'val':10,'test':10}[split]))]
    with (base/'pairs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
    log('Requested pairs',len(pairs),'compressed bytes',sum(x['bytes'] for x in pairs))
    def pair(a):
        for col in ['audio','video']:extract('mammalps',items,a[col])
    run(pairs,pair,2)

if __name__=='__main__':main()
