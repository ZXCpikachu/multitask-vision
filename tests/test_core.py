import json
import cv2
import numpy as np
import torch
import yaml
from pathlib import Path
from torchvision.ops import generalized_box_iou_loss
from src.model import MultiTaskDetector
from src.targets import assign, decode
from src.losses import losses
from src.postprocess import inverse, suppress
from src.data import letterbox
from src.metrics import match, Metrics
from src.utils import load
from synthetic import generate
from train import train
from video import stream

torch.set_num_threads(3)


def target(boxes=(),labels=(),crowd=(),ids=()):
    return dict(boxes=torch.tensor(boxes,dtype=torch.float).reshape(-1,4),
                labels=torch.tensor(labels,dtype=torch.long),
                iscrowd=torch.tensor(crowd or [0]*len(labels),dtype=torch.long),
                ids=torch.tensor(ids or list(range(len(labels))),dtype=torch.long))


def test_shapes():
    net = MultiTaskDetector().eval()
    calls = []
    for block in net.backbone:
        block.register_forward_hook(lambda *args:calls.append(1))
    with torch.no_grad():
        result = net(torch.zeros(1,3,416,416))
    assert len(calls)==3
    for level,size in zip(result,(52,26,13),strict=True):
        assert [tuple(x.shape) for x in level]==[(1,c,size,size) for c in (1,4,5)]
        assert level[1].min()>0


def test_conflicts():
    t = target([[0,0,40,40],[5,5,35,35],[5,5,35,35]],[1,2,3],ids=[0,5,4])
    o,_,l,miss,total = assign(torch.tensor([[20.,20.],[4.,4.]]),torch.tensor([8,8]),t)
    assert o.tolist()==[1,0] and l[0]==3 and (miss,total)==(2,3)


def test_ranges():
    for radius,level in [(64,0),(65,1),(128,1),(129,2)]:
        t = target([[200-radius]*2+[200+radius]*2],[1])
        o,*_ = assign(torch.full((3,2),200.),torch.tensor([8,16,32]),t)
        assert o.sum()==1 and o[level]==1


def test_crowd():
    t = target([[0,0,20,20]],[0],[1])
    o,*_ = assign(torch.tensor([[4.,4.],[28.,28.]]),torch.tensor([8,8]),t)
    assert o.tolist()==[-1,0]


def test_empty_and_grad():
    model = MultiTaskDetector().eval()
    x = torch.randn(1,3,96,96)
    loss,parts,*_ = losses(model(x),[target()])
    assert parts[2:]==[0,0]
    loss.backward()
    assert model.cls[-1].weight.grad.abs().sum()==0
    model.zero_grad()
    losses(model(x),[target([[8,8,66,66]],[2])])[0].backward()
    for head in [model.det,model.cls]:
        g = head[-1].weight.grad
        assert torch.isfinite(g).all() and g.abs().sum()>0


def test_giou_decode():
    b = decode(torch.tensor([[8.,8.]]),torch.tensor([8]),torch.ones(1,4))
    assert b.tolist()==[[0,0,16,16]]
    assert generalized_box_iou_loss(b,b).item()<1e-6
    assert generalized_box_iou_loss(b,b+32)>1


def test_roundtrip():
    for b in [target()['boxes'],target([[1,2,290,36]],[0])['boxes']]:
        _,boxes,m = letterbox(np.zeros((79,301,3),np.uint8),416,b)
        torch.testing.assert_close(inverse(boxes,m),b,atol=1e-5,rtol=1e-5)


def test_nms():
    r = suppress(torch.tensor([[0.,0.,5.,5.]]*3+[[2.,2.,2.,4.]]),
                 torch.tensor([.9,.8,.7,.95]),torch.tensor([1,1,2,3]))
    assert r['labels'].tolist()==[1,2]


def test_matching():
    t = target([[0,0,10,10],[20,20,50,50]],[1,1],[0,1])
    p = dict(boxes=torch.tensor([[0.,0.,10.,10.]]*3+[[22.,22.,25.,25.]]),
             labels=torch.tensor([1,1,2,1]),scores=torch.tensor([.8,.7,.9,.6]))
    assert match(p,t)==([(1,1)],2,0)
    assert match(p,t,False)==([(1,2)],2,0)
    metric = Metrics()
    metric.update([p],[t])
    r,cm,_ = metric.compute()
    assert r['ap50']==1 and r['accuracy']==0 and cm[1,2]==1 and r['f1']==.5


def test_integration(tmp_path):
    generate(tmp_path)
    cfg = yaml.safe_load(Path('configs/base.yaml').read_text())
    cfg.update(size=96,device='cpu',epochs=1)
    out = tmp_path/'run'
    train(cfg,tmp_path,out)
    cfg['epochs'] = 2
    train(cfg,tmp_path,out,out/'last.pt')
    assert load(out/'last.pt','cpu')[1]['epoch']==2
    result = out/'result.mp4'
    rows,_ = stream(tmp_path/'demo.mp4',out/'best.pt','cpu',result,logs=out)
    assert len(rows)==125
    assert json.loads((out/'predictions.jsonl').read_text().splitlines()[-1])['frame_id']==124
    capture = cv2.VideoCapture(str(result))
    assert capture.read()[0]
    capture.release()


def test_prefetched_targets(tmp_path):
    from src.engine import loader, prepared
    generate(tmp_path)
    batches = loader(tmp_path,'val',dict(size=96,batch=2,workers=0))
    x,targets,_,_,assigned = next(prepared(batches,96))
    with torch.no_grad():
        outputs = MultiTaskDetector().eval()(x)
        reference = losses(outputs,targets)
        cached = losses(outputs,targets,assigned=assigned)
        torch.testing.assert_close(reference,cached)


def test_display_duplicates():
    from src.postprocess import filter_duplicates
    def box(label,x,r,score):
        return dict(class_id=label,bbox=[x,0,r,100],score=score)
    car = box(2,0,100,.60)
    part = box(2,25,48,.63)
    next_car = box(2,91,191,.56)
    people = [box(0,0,40,.72),box(0,26,66,.64)]
    result = filter_duplicates([car,part,next_car,*people])
    assert part not in result and car in result and next_car in result
    assert all(p in result for p in people)
    assert filter_duplicates([])==[]


def test_playback_speed(monkeypatch):
    import video
    now = [0.01]
    monkeypatch.setattr(video,'perf_counter',lambda:now[0])
    monkeypatch.setattr(video,'sleep',lambda dt:now.__setitem__(0,now[0]+dt))
    for speed in (.25,.5,1,2,4):
        now[0] = .005
        assert abs(video.pace(0,25,lambda:speed,lambda:False)-.04/speed)<1e-8
    now[0] = .01
    assert video.pace(0,25,lambda:0,lambda:False)==.01
    assert video.pace(0,25,lambda:.25,lambda:True)==.01
    assert video.pace(0,25,lambda:.25 if now[0]<.03 else 2,lambda:False)==.03
