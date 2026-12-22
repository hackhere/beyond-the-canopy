from collections import defaultdict
import zipfile, json
from canopy.data.download import D,S,fetch

def get_swg(k):
    from canopy.data.images import subset
    file=D/'swg/boxes.zip'
    fetch(S+'swg_camera_traps.bounding_boxes.with_species.zip',file)
    with zipfile.ZipFile(file) as z:data=json.load(z.open(z.namelist()[0]))
    classes={a['id']:a['name'] for a in data['categories']}
    labels=defaultdict(list)
    for item in data['annotations']:
        labels[item['image_id']].append((classes[item['category_id']],item.get('bbox')))
    chosen=['eurasian_wild_pig','sambar','silver_pheasant','common_palm_civet','empty']
    rows=[]
    for im in data['images']:
        name=im['file_name']
        boxes=labels[im['id']]
        if not name.startswith('public/') or im.get('corrupt') or not boxes:continue
        label=boxes[0][0]
        if label not in chosen or any(a[0]!=label for a in boxes):continue
        if label!='empty' and not all(b for _,b in boxes):continue
        rows.append(dict(file='images/'+im['id']+'.jpg',label=label,sequence=im['seq_id'],camera=im['location'],
          date=im['datetime'],boxes_xywh=json.dumps([box for _,box in boxes if box]),
          width=im['width'],height=im['height'],url=S+name,credit='Saola Working Group 2021',
          licence='CDLA-Permissive-1.0',notice='Modified subset of SWG 2018-2020 annotations'))
    return subset('swg',rows,chosen,k)
