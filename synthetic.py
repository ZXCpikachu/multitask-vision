"""Deterministic software fixture, no real COCO images."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from prepare_data import prepare
from src.utils import dump


def frame(i):
    img = np.full((360,640,3),(49,34,25),np.uint8)
    for x in range(0,640,40):
        cv2.line(img,(x,0),(x,360),(61,46,36))
    for y in range(0,360,40):
        cv2.line(img,(0,y),(640,y),(61,46,36))
    cv2.putText(img,'SYNTHETIC   /   %03d'%i,(22,42),0,.74,(220,215,200),2)
    ann = []
    if i%7:
        for j in range(5):
            x,y = 35+j*119+(i%23), 146+int(53*np.sin(i*.08+j))
            cv2.rectangle(img,(x,y),(x+68,y+84),[(215,168,45),(86,197,158),(88,120,240),
                                                  (193,104,181),(45,190,235)][j],-1)
            ann.append(dict(id=10*i+j,image_id=i,category_id=[1,2,3,6,8][j],
                            bbox=[x,y,68,84],iscrowd=0))
    return img,ann


def generate(root):
    for subset,ids in [('train2017',range(6)),('val2017',range(6,10))]:
        images,annotations = [],[]
        (root/subset).mkdir(parents=True,exist_ok=True)
        for i in ids:
            img,ann = frame(i)
            name = f'{i}.jpg'
            assert cv2.imwrite(str(root/subset/name),img)
            images.append(dict(id=i,file_name=name))
            annotations.extend(ann)
        dump(root/'annotations'/f'instances_{subset}.json',dict(images=images,annotations=annotations))
    prepare(root,42,4,2,4,'synthetic')
    writer = cv2.VideoWriter(str(root/'demo.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),25,(640,360))
    if not writer.isOpened():
        raise IOError('MP4 writer')
    for i in range(125):
        writer.write(frame(i)[0])
    writer.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('runs/fixture'))
    generate(parser.parse_args().output)

