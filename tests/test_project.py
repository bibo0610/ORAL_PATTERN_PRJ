from pathlib import Path
import sys,io
import pytest
import pandas as pd
from PIL import Image
import torch
from fastapi.testclient import TestClient
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'Project1_Backend'),str(ROOT/'Project3_Notebooks/src')]
from main import create_app
from inference import OralClassifier
from modeling import CLASSES,build_model
from data_pipeline import validate_raw,scan,clean_split
import data_pipeline

def image_bytes():
    b=io.BytesIO(); Image.new('RGB',(64,64),'white').save(b,'PNG'); return b.getvalue()

def test_api_real_cnn(tmp_path,monkeypatch):
    # Synthetic weights verify plumbing only, not classification accuracy.
    torch.set_num_threads(2)
    path=tmp_path/'model.pth'
    torch.save({'arch':'custom_cnn','classes':list(CLASSES),'state_dict':build_model('custom_cnn').state_dict()},path)
    monkeypatch.setenv('ORAL_MODEL_PATH',str(path))
    with TestClient(create_app()) as c:
        assert c.get('/health').json()['model']=='custom_cnn'
        assert len(c.get('/classes').json()['classes'])==6
        r=c.post('/predict',files={'file':('test.png',image_bytes(),'image/png')}); assert r.status_code==200
        data=r.json(); assert len(data['scores'])==6; assert abs(sum(x['score'] for x in data['scores'])-1)<1e-5
        assert c.post('/predict',files={'file':('bad.png',b'bad','image/png')}).status_code==400
        assert c.post('/predict').status_code==422
        assert c.post('/predict',files={'file':('big.png',b'x'*(10*1024*1024+1),'image/png')}).status_code==413

def test_layout_and_split(tmp_path,monkeypatch):
    # Create synthetic fixtures only within pytest temporary directory.
    monkeypatch.setattr(data_pipeline,'ROOT',tmp_path/'project')
    raw=data_pipeline.ROOT/'data/raw'
    for j,label in enumerate(CLASSES):
        d=raw/label/'original'; d.mkdir(parents=True)
        for i in range(20): Image.new('RGB',(16,16),(j*30,i*5,20)).save(d/f'{i}.png')
        (d/'duplicate.png').write_bytes((d/'0.png').read_bytes())
    assert set(map(len,validate_raw().values()))=={21}
    df,invalid=scan(); manifest,removed=clean_split(df)
    assert len(df)==126 and len(manifest)==120 and len(removed)==6 and invalid.empty
    assert manifest.sha256.is_unique and set(manifest.split)=={'train','val','test'}
    assert all(set(g.label)==set(CLASSES) for _,g in manifest.groupby('split'))

def test_train_eval_export(tmp_path):
    from training import run_experiment,compare,export_best
    torch.set_num_threads(2)
    root=tmp_path/'Project3_Notebooks'; raw=root/'data/raw'; processed=root/'data/processed'; processed.mkdir(parents=True)
    rows=[]
    for j,cls in enumerate(CLASSES):
        d=raw/cls; d.mkdir(parents=True)
        for i,s in enumerate(('train','val','test')):
            p=d/f'{s}.png'; Image.new('RGB',(64,64),(j*30,i*60,10)).save(p)
            rows.append(dict(path=f'{cls}/{p.name}',label=cls,class_id=j,sha256=f'{j}-{i}',split=s))
    pd.DataFrame(rows).to_csv(processed/'manifest.csv',index=False)
    r=run_experiment('custom_cnn',epochs=1,batch=6,pretrained=False,root=root)
    assert 0<=r['test_macro_f1']<=1 and (root/'results/custom_cnn/confusion_matrix.png').exists()
    # Do not invent results for other models; comparison must refuse incomplete experiments.
    with pytest.raises(FileNotFoundError): compare(root)


def test_reject_augmented_and_missing_classes(tmp_path):
    for cls in CLASSES:
        folder=tmp_path/cls; folder.mkdir()
        Image.new('RGB',(16,16)).save(folder/'image.png')
    (tmp_path/'caries'/'augmented').mkdir()
    with pytest.raises(ValueError,match='augmented'):
        validate_raw(tmp_path)
    (tmp_path/'caries'/'augmented').rmdir()
    (tmp_path/'ulcers').rename(tmp_path/'unknown')
    with pytest.raises(ValueError,match='missing'):
        validate_raw(tmp_path)
