import runpy
import sys
import pytest
import torch
from src.utils import load, device


@pytest.mark.parametrize('script',['train','gui','video','benchmark','evaluate','experiments',
                                   'prepare_data','report','capture_gui','synthetic'])
def test_help(script,monkeypatch):
    monkeypatch.setattr(sys,'argv',[script+'.py','--help'])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(script+'.py',run_name='__main__')
    assert exc.value.code==0


def test_bad_mapping(tmp_path):
    path = tmp_path/'invalid.pt'
    torch.save({'mapping':{}},path)
    with pytest.raises(ValueError):
        load(path,'cpu')


def test_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    assert device('auto').type=='cpu'
    with pytest.raises(RuntimeError):
        device('cuda')
