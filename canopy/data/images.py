"""Label-balanced, reproducible subsets. Only public, licensed data."""
import argparse, csv, json, random, time, zipfile, urllib.parse
from collections import Counter, defaultdict
from canopy.data.download import D, ROOT, fetch, readcsv, run, log

def manifest(name,records):
    path=D/name/'manifest.csv'
    if not records:raise ValueError('No records matched')
    with path.open('w',newline='',encoding='utf-8') as out:
        writer=csv.DictWriter(out,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    log(name,Counter(r['label'] for r in records))

def subset(name,records,labels,k):
    random.Random(71).shuffle(records)
    by=defaultdict(list)
    used=set()
    for row in records:
        label=row['label']
        if label not in labels or row['sequence'] in used:continue
        by[label].append(row)
        used.add(row['sequence'])
    out=[by[c][i] for i in range(k) for c in labels if len(by[c])>i]
    manifest(name,out)
    return out

def caltech(k):
    with zipfile.ZipFile(D/'caltech/labels.zip') as z:d=json.load(z.open(z.namelist()[0]))
    cats={a['id']:a['name'] for a in d['categories']}
    labels=defaultdict(list)
    for a in d['annotations']:labels[a['image_id']].append(cats[a['category_id']])
    records=[]
    for m in d['images']:
        if len(labels[m['id']])!=1:continue
        fn=m['file_name']
        records.append(dict(file='images/'+fn,label=labels[m['id']][0],sequence=m['seq_id'],camera=m['location'],
          date=m['date_captured'],credit=m['rights_holder'],licence='CDLA-Permissive-1.0',
          url='https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/'+fn,
          notice='Modified subset of Caltech Camera Traps annotation metadata'))
    return subset('caltech',records,['empty','bobcat','coyote','raccoon','deer','bird'],k)

def inat(k):
    codes=['rewbul','gyhcaf1','mawthr1','grewar3','kerlau2','barfly1']
    names={a['Species eBird Code']:a['Scientific Name'] for a in readcsv(D/'wgh/species.csv')}
    grouped=defaultdict(list)
    for code in codes:
        url='https://api.inaturalist.org/v1/observations?'+urllib.parse.urlencode(dict(taxon_name=names[code],
            quality_grade='research',photo_license='cc0,cc-by',photos='true',per_page=45,order_by='votes',place_id=6681))
        file=D/'inaturalist'/(code+'.json')
        try:
            fetch(url,file)
            entries=json.loads(file.read_text(encoding='utf8'))['results']
        except Exception as ex:log(code,ex);continue
        for ob in entries:
            if ob['taxon']['name']!=names[code]:continue
            for ph in ob['photos']:
                if ph.get('license_code') not in ['cc0','cc-by'] or ph.get('hidden'):continue
                grouped[code].append(dict(file='images/'+str(ph['id'])+'.jpg',label=code,scientific_name=names[code],
                    sequence=ob['id'],observer=ob['user']['id'],date=ob.get('observed_on'),credit=ph['attribution'],licence=ph['license_code'],
                    url=ph['url'].replace('/square.','/medium.'),source='https://www.inaturalist.org/observations/'+str(ob['id'])))
                break
        log(code,len(grouped[code]))
        time.sleep(1)
    rows=[grouped[c][i] for i in range(min(k,45)) for c in codes if i<len(grouped[c])]
    manifest('inaturalist',rows)
    return rows

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=['caltech','inaturalist','swg'])
    parser.add_argument('--per-class',type=int,default=100)
    a=parser.parse_args()
    if a.name=='swg':
        from canopy.data.swg import get_swg
        rows=get_swg(a.per_class)
    else:rows=(caltech if a.name=='caltech' else inat)(a.per_class)
    def download_image(row):
        local=(D/a.name/row['file']).resolve()
        if not local.is_relative_to((D/a.name/'images').resolve()):raise ValueError('invalid image path')
        fetch(row['url'],local)
    run(rows,download_image,4 if a.name!='inaturalist' else 2)
if __name__=='__main__':main()
