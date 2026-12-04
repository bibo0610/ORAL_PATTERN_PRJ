"""Run three models on the same frozen split, choose checkpoint by validation macro-F1."""
from pathlib import Path
import random, json, time, hashlib, shutil
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from PIL import Image,ImageOps
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,classification_report,confusion_matrix
import matplotlib.pyplot as plt
from modeling import CLASSES,ARCHS,build_model,image_transform
ROOT=Path(__file__).resolve().parents[1]

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

class OralDataset(Dataset):
    def __init__(self,df,root,train=False): self.df=df.reset_index(drop=True); self.root=Path(root); self.transform=image_transform(train)
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        with Image.open(self.root/r.path) as im: x=self.transform(ImageOps.exif_transpose(im).convert('RGB'))
        return x,int(r.class_id)

def load_split(root=ROOT,batch=16,seed=42):
    df=pd.read_csv(root/'data/processed/manifest.csv'); assert df.sha256.is_unique
    assert set(df.split)=={'train','val','test'}
    assert all(set(g.class_id)==set(range(len(CLASSES))) for _,g in df.groupby('split'))
    return {s:DataLoader(OralDataset(df[df.split==s],root/'data/raw',s=='train'),batch_size=batch,shuffle=s=='train',num_workers=0,generator=torch.Generator().manual_seed(seed),pin_memory=torch.cuda.is_available()) for s in ('train','val','test')}

def metrics(y,p):
    precision,recall,f1,_=precision_recall_fscore_support(y,p,labels=list(range(len(CLASSES))),average='macro',zero_division=0)
    return dict(accuracy=float(accuracy_score(y,p)),macro_precision=float(precision),macro_recall=float(recall),macro_f1=float(f1))

def epoch(model,loader,device,optimizer=None):
    model.train(optimizer is not None); loss_sum=0.; y=[]; p=[]; scores=[]; criterion=nn.CrossEntropyLoss()
    with torch.set_grad_enabled(optimizer is not None):
        for x,t in loader:
            x,t=x.to(device),t.to(device)
            if optimizer is not None: optimizer.zero_grad(set_to_none=True)
            logits=model(x); loss=criterion(logits,t)
            if optimizer is not None: loss.backward(); optimizer.step()
            loss_sum+=loss.item()*len(t); probs=logits.detach().softmax(1).cpu(); y.extend(t.cpu().tolist()); p.extend(probs.argmax(1).tolist()); scores.extend(probs.max(1).values.tolist())
    return {'loss':loss_sum/len(y),**metrics(y,p)},y,p,scores

def manifest_hash(root): return hashlib.sha256((root/'data/processed/manifest.csv').read_bytes()).hexdigest()

def run_experiment(arch,epochs=10,batch=16,lr=1e-4,seed=42,pretrained=True,root=ROOT):
    if arch not in ARCHS or epochs<1: raise ValueError('Invalid experiment configuration')
    root=Path(root); seed_everything(seed); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loaders=load_split(root,batch,seed); model=build_model(arch,pretrained=pretrained and arch!='custom_cnn').to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',patience=2,factor=.5)
    out=root/'results'/arch; out.mkdir(parents=True,exist_ok=True); (root/'models').mkdir(exist_ok=True)
    best_path=root/'models'/f'{arch}.pth'; best=-1.; history=[]; start=time.perf_counter()
    config=dict(arch=arch,epochs=epochs,batch=batch,lr=lr,seed=seed,pretrained=pretrained and arch!='custom_cnn',manifest_sha256=manifest_hash(root))
    for i in range(1,epochs+1):
        tr,*_=epoch(model,loaders['train'],device,optimizer); va,*_=epoch(model,loaders['val'],device)
        history.append({'epoch':i,**{'train_'+k:v for k,v in tr.items()},**{'val_'+k:v for k,v in va.items()}})
        print(f'{arch} | {i}/{epochs} | train loss {tr["loss"]:.4f} | val macro F1 {va["macro_f1"]:.4f}',flush=True)
        if va['macro_f1']>best:
            best=va['macro_f1']; torch.save({'arch':arch,'classes':list(CLASSES),'state_dict':model.state_dict(),'config':config},best_path)
        scheduler.step(va['macro_f1'])
    h=pd.DataFrame(history); h.to_csv(out/'history.csv',index=False)
    model.load_state_dict(torch.load(best_path,map_location=device,weights_only=True)['state_dict'])
    te,y,p,s=epoch(model,loaders['test'],device)
    val,*_=epoch(model,loaders['val'],device)
    result={**config,'val_macro_f1':val['macro_f1'],**{'test_'+k:v for k,v in te.items()},'training_seconds':time.perf_counter()-start}
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    report=classification_report(y,p,labels=list(range(len(CLASSES))),target_names=CLASSES,zero_division=0)
    (out/'classification_report.txt').write_text(report,encoding='utf-8')
    matrix=confusion_matrix(y,p,labels=list(range(len(CLASSES))))
    pd.DataFrame(matrix,index=CLASSES,columns=CLASSES).to_csv(out/'confusion_matrix.csv')
    fig,ax=plt.subplots(figsize=(8,6)); ax.imshow(matrix,cmap='Greys'); ax.set(xticks=range(len(CLASSES)),yticks=range(len(CLASSES)),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='True'); ax.tick_params(axis='x',labelrotation=35)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)): ax.text(j,i,matrix[i,j],ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,key in zip(axes,['loss','macro_f1']):
        ax.plot(h.epoch,h['train_'+key],label='Train'); ax.plot(h.epoch,h['val_'+key],label='Validation',linestyle='--'); ax.set(xlabel='Epoch',ylabel=key); ax.legend()
    fig.tight_layout(); fig.savefig(out/'learning_curve.png',dpi=150); plt.close(fig)
    pred=loaders['test'].dataset.df[['path','label','class_id']].copy(); pred['prediction']=[CLASSES[i] for i in p]; pred['score']=s; pred['correct']=np.array(y)==np.array(p); pred.to_csv(out/'test_predictions.csv',index=False)
    return result

def compare(root=ROOT):
    root=Path(root); rows=[]
    for arch in ARCHS:
        p=root/'results'/arch/'metrics.json'
        if not p.exists(): raise FileNotFoundError(f'Run experiment first: {arch}')
        rows.append(json.loads(p.read_text()))
    df=pd.DataFrame(rows)
    if set(df.manifest_sha256)!={manifest_hash(root)}: raise ValueError('Experiments do not share current split; rerun them.')
    for col in ('epochs','batch','lr','seed'):
        if df[col].nunique()!=1: raise ValueError(f'Inconsistent experiment setting: {col}')
    df=df.sort_values('val_macro_f1',ascending=False,kind='stable'); df.to_csv(root/'results/model_comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,5)); df.set_index('arch')[['test_accuracy','test_macro_precision','test_macro_recall','test_macro_f1']].plot.bar(ax=ax); ax.set_ylim(0,1); ax.set_ylabel('Score'); fig.tight_layout(); fig.savefig(root/'results/model_comparison.png',dpi=150); plt.close(fig)
    return df

def export_best(root=ROOT):
    root=Path(root); best=compare(root).iloc[0]; src=root/'models'/f'{best.arch}.pth'; dst=root.parent/'Project1_Backend/models/selected_model.pth'; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst); return dst
