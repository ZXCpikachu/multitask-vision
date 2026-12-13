import argparse
import json
import random
import urllib.request
import zipfile
from pathlib import Path
from src.utils import MAPPING, NAMES, dump


def download(root):
    root.mkdir(exist_ok=True, parents=True)
    for name in ['annotations/annotations_trainval2017','zips/train2017','zips/val2017']:
        path = root/(name.split('/')[-1]+'.zip')
        if not path.exists():
            tmp = path.with_suffix('.part')
            urllib.request.urlretrieve('https://images.cocodataset.org/'+name+'.zip', tmp)
            tmp.replace(path)
        with zipfile.ZipFile(path) as archive:
            archive.extractall(root)


def split_rows(root, subset, rng):
    source = root/'annotations'/f'instances_{subset}.json'
    if not source.exists():
        raise FileNotFoundError(f'{source}: установите COCO 2017 или явно задайте --download')
    data = json.loads(source.read_text(encoding='utf8'))
    rows = {im['id']: dict(image_id=im['id'], file=subset+'/'+im['file_name'],
                           annotations=[], other=0) for im in data['images']}
    for a in data['annotations']:
        row = rows[a['image_id']]
        if a['category_id'] not in MAPPING:
            row['other'] += 1
            continue
        x,y,w,h = a['bbox']
        if w > 0 and h > 0:
            row['annotations'].append(dict(box=[x,y,x+w,y+h], labels=MAPPING[a['category_id']],
                                           ids=a['id'], iscrowd=a.get('iscrowd',0)))
    result = list(rows.values())
    rng.shuffle(result)
    return result


def stats(rows):
    counts = dict.fromkeys(NAMES, 0)
    crowd = 0
    for row in rows:
        for a in row['annotations']:
            if a['iscrowd']:
                crowd += 1
            else:
                counts[NAMES[a['labels']]] += 1
    return dict(images=len(rows), classes=counts, crowd_ignored=crowd,
                negative=sum(not r['annotations'] for r in rows),
                other_background=sum(r['other'] for r in rows))


def prepare(root, seed, train, val, test, kind='COCO2017'):
    rng = random.Random(seed)
    rows = split_rows(root, 'train2017', rng)
    parts = dict(train=rows[:train], val=rows[train:train+val],
                 test=split_rows(root,'val2017',rng)[:test])
    seen = set()
    report = dict(dataset=kind, seed=seed, mapping=MAPPING)
    for key, items in parts.items():
        for r in items:
            if r['image_id'] in seen:
                raise ValueError('Overlapping image IDs')
            seen.add(r['image_id'])
            if not (root/r['file']).is_file():
                raise FileNotFoundError(r['file'])
        report[key] = stats(items)
        dump(root/f'{key}.json', items)
    dump(root/'dataset_stats.json', report)
    print(report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='COCO 2017 manifests')
    p.add_argument('--data-root', type=Path, default=Path('data/coco'))
    p.add_argument('--seed', type=int, default=42)
    for name, count in [('train',5000),('val',1000),('test',1000)]:
        p.add_argument('--max-'+name, type=int, default=count)
    p.add_argument('--download', action='store_true', help='Download full COCO archives (~20 GB)')
    a = p.parse_args()
    if a.download:
        download(a.data_root)
    prepare(a.data_root,a.seed,a.max_train,a.max_val,a.max_test)
