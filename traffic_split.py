"""Build the traffic-focused COCO split using the first 2 GiB of train2017.zip."""
import argparse
import urllib.request
import random
import re
import struct
import zipfile
import zlib
from pathlib import Path
from prepare_data import split_rows, stats, dump

root = Path("data/coco")
base = "https://s3.amazonaws.com/images.cocodataset.org/"


def download():
    root.mkdir(exist_ok=True,parents=True)
    for name in ("annotations/annotations_trainval2017.zip","zips/val2017.zip"):
        dest = root/Path(name).name
        if not dest.exists():
            tmp = dest.with_suffix(".tmp")
            urllib.request.urlretrieve(base+name,tmp)
            tmp.replace(dest)
    with zipfile.ZipFile(root/"annotations_trainval2017.zip") as archive:
        for subset in ("train2017","val2017"):
            archive.extract(f"annotations/instances_{subset}.json",root)
    size = 67108864
    for i in range(32):
        dest = root/f"chunk{i}.part"
        if dest.exists() and dest.stat().st_size==size:
            continue
        req = urllib.request.Request(base+"zips/train2017.zip",
                                      headers={"Range":f"bytes={i*size}-{(i+1)*size-1}"})
        with urllib.request.urlopen(req,timeout=120) as response:
            if response.status!=206:
                raise IOError("Expected partial response")
            data = response.read(size+1)
            if len(data)!=size:
                raise IOError("Incomplete chunk")
            dest.write_bytes(data)


def prepare():
    rng = random.Random(42)
    rows = split_rows(root,"train2017",rng)
    available = set()
    pending = b""
    for i in range(32):
        chunk = root/f"chunk{i}.part"
        assert chunk.stat().st_size == 67108864, chunk
        pending += chunk.read_bytes()
        pos = 0
        while len(pending)-pos >= 30:
            magic,_,flags,method,_,_,crc,length,raw,n,e = struct.unpack_from("<4s5H3I2H",pending,pos)
            assert magic==b"PK\x03\x04" and not flags&8
            start = pos+30+n+e
            if start+length>len(pending):
                break
            name = pending[pos+30:pos+30+n].decode()
            pos = start+length
            if name.endswith("/"):
                continue
            assert re.fullmatch(r"train2017/\d{12}\.jpg",name)
            content = pending[start:pos]
            if method==8:
                content = zlib.decompress(content,-15)
            assert len(content)==raw and zlib.crc32(content)==crc
            available.add(name)
            path=root/name
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                path.write_bytes(content)
        pending = pending[pos:]
    rows = [r for r in rows if r["file"] in available]
    val, pool = rows[:320],rows[320:]
    def group(row):
        labels = {a["labels"] for a in row["annotations"] if not a["iscrowd"]}
        return 2 if labels-{0} else int(bool(labels))
    vehicles, people, background = [[r for r in pool if group(r)==k] for k in (2,1,0)]
    train = vehicles[:2304]+people[:1152]+background[:384]
    rng.shuffle(train)
    test = split_rows(root,"val2017",rng)[:500]
    with zipfile.ZipFile(root/"val2017.zip") as z:
        for r in test:
            z.extract(r["file"],root)
    seen=set()
    summary=dict(dataset="COCO2017",seed=42,available=len(rows))
    for split,part in dict(train=train,val=val,test=test).items():
        for row in part:
            assert row["image_id"] not in seen
            seen.add(row["image_id"])
        dump(root/(split+".json"),part)
        summary[split]=stats(part)
    dump(root/"dataset_stats.json",summary)
    print(summary)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download",action="store_true",help="Download about 3.2 GB")
    if parser.parse_args().download:
        download()
    prepare()
