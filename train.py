import argparse
from pathlib import Path
import torch
import yaml
from src.engine import epoch, loader
from src.training import DEFAULTS, ModelEMA, make_scheduler, validate_training_config
from src.utils import MAPPING, NAMES, device, dump, seed_all, table, load
from src.model import MultiTaskDetector
from src.visualize import history_plots


def resume_mismatch(cfg, saved):
    for k in ('size','batch','seed','obj','box','cls','lr','weight_decay','pretrained'):
        if cfg[k] != saved[k]:
            return k
    if cfg['scheduler'] != saved.get('scheduler', 'step'):
        return 'scheduler'
    if cfg['warmup_epochs'] != saved.get('warmup_epochs', 0):
        return 'warmup_epochs'
    if cfg['scheduler'] == 'cosine' and cfg['epochs'] != saved.get('epochs'):
        return 'epochs'
    if cfg['ema_decay'] != saved.get('ema_decay', 0.0):
        return 'ema_decay'
    return None


def train(cfg, root, out, resume=None):
    cfg = dict(cfg)
    for k,v in DEFAULTS.items():
        cfg.setdefault(k, v)
    validate_training_config(cfg)
    out.mkdir(parents=True,exist_ok=True)
    dev = device(cfg['device'])
    seed_all(cfg['seed'])
    tr, va = loader(root,'train',cfg,True), loader(root,'val',cfg)
    if resume:
        model, state = load(resume,dev)
        mismatch = resume_mismatch(cfg,state['config'])
        if mismatch:
            raise ValueError('Resume configuration mismatch: '+mismatch)
    else:
        model = MultiTaskDetector(pretrained=cfg['pretrained']).to(dev)
    params = model.parameters()
    if cfg.get('prefetch_targets'):
        import cv2
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        model.to(memory_format=torch.channels_last)
        params = [dict(params=model.backbone.parameters(),lr=cfg['lr']*.1),
                  dict(params=[v for k,v in model.named_parameters() if not k.startswith('backbone.')])]
    opt = torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    schedule = make_scheduler(opt,cfg)
    scaler = torch.amp.GradScaler('cuda',enabled=cfg['amp'] and dev.type=='cuda',init_scale=1024)
    ema = ModelEMA(model,cfg['ema_decay']) if cfg['ema_decay'] > 0 else None
    rows, start, best, stale = [], 0, -float('inf'), 0
    if resume:
        if 'raw_model' in state:
            model.load_state_dict(state['raw_model'])
        if ema:
            ema.module.load_state_dict(state['model'])
            ema.updates = int(state.get('ema_updates',0))
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['scheduler'])
        if state['scaler'] and scaler.is_enabled():
            scaler.load_state_dict(state['scaler'])
        rows,start,best,stale = (state[k] for k in ('history','epoch','best','stale'))
        del state
    dump(out/'config.json',cfg)
    dump(out/'mapping.json',dict(mapping=MAPPING,names=NAMES))
    eval_model = ema.module if ema else model
    for i in range(start+1,cfg['epochs']+1):
        seed_all(cfg['seed']+i)
        a,_ = epoch(model,tr,cfg,dev,opt,scaler,ema=ema)
        b,(metrics,_,_) = epoch(eval_model,va,cfg,dev)
        row = dict(epoch=i,lr=opt.param_groups[-1]['lr'],map=metrics['map'],ap50=metrics['ap50'])
        for prefix, values in [('train_',a),('val_',b)]:
            row.update({prefix+k:v for k,v in values.items()})
        print(row,flush=True)
        rows.append(row)
        schedule.step()
        improved = row['map'] > best
        best, stale = max(best,row['map']), 0 if improved else stale+1
        raw_model = model.state_dict()
        checkpoint = dict(model=eval_model.state_dict() if ema else raw_model,
                          raw_model=raw_model,ema_updates=ema.updates if ema else 0,
                          optimizer=opt.state_dict(),scheduler=schedule.state_dict(),
                          scaler=scaler.state_dict(),mapping=MAPPING,names=NAMES,
                          config=cfg,epoch=i,best=best,stale=stale,history=rows)
        for name in (['last','best'] if improved else ['last']):
            torch.save(checkpoint,out/'pending.pt')
            (out/'pending.pt').replace(out/(name+'.pt'))
        table(out/'history.csv',rows)
        history_plots(out,rows)
        if stale >= cfg['patience']:
            break


def main():
    p = argparse.ArgumentParser(description='Joint detector training')
    p.add_argument('--config',type=Path,default=Path('configs/base.yaml'))
    p.add_argument('--data-root',type=Path,default=Path('data/coco'))
    p.add_argument('--run-dir',type=Path,default=Path('runs/base'))
    p.add_argument('--resume',type=Path)
    cfg = yaml.safe_load(Path('configs/base.yaml').read_text())
    for k,v in cfg.items():
        spec = dict(action=argparse.BooleanOptionalAction) if isinstance(v,bool) else dict(type=type(v))
        p.add_argument('--'+k.replace('_','-'),**spec)
    a = p.parse_args()
    cfg.update(yaml.safe_load(a.config.read_text()))
    cfg.update({k:v for k,v in vars(a).items() if k in cfg and v is not None})
    if cfg['size']%32 or cfg['size'] < 64:
        p.error('size must be a multiple of 32 >=64')
    try:
        train(cfg,a.data_root,a.run_dir,a.resume)
    except torch.cuda.OutOfMemoryError as e:
        raise RuntimeError('Недостаточно VRAM. Уменьшите --batch до 2 или 1.') from e


if __name__ == '__main__':
    main()
