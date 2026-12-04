"""Validate, clean and split one canonical original RGB dataset."""
from pathlib import Path
import hashlib
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ('calculus','caries','gingivitis','hypodontia','toothDiscoloration','ulcers')
EXT = {'.jpg','.jpeg','.png','.bmp','.webp'}

def validate_raw(raw=None):
    raw = Path(raw or ROOT / 'data/raw')
    if not raw.is_dir():
        raise FileNotFoundError(f'Dataset folder not found: {raw}')
    missing = [cls for cls in CLASSES if not (raw / cls).is_dir()]
    extra = sorted(p.name for p in raw.iterdir() if p.is_dir() and p.name not in CLASSES)
    if missing or extra:
        raise ValueError(f'Expected six class directories in {raw}; missing={missing}, extra={extra}')
    files_by_class = {}
    for cls in CLASSES:
        folder = raw / cls
        augmented = [p for p in folder.rglob('*') if p.is_dir() and 'augment' in p.name.casefold()]
        if augmented:
            raise ValueError(f'Unexpected augmented folder: {augmented[0]}')
        files = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in EXT)
        if not files:
            raise ValueError(f'No images in class: {folder}')
        files_by_class[cls] = files
    return files_by_class

def scan(raw=None):
    raw=Path(raw or ROOT/'data/raw'); rows=[]; invalid=[]
    files_by_class=validate_raw(raw)
    for idx,cls in enumerate(CLASSES):
        for p in files_by_class[cls]:
            try:
                with Image.open(p) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB'); im.load()
                    w,h=im.size
                    digest=hashlib.sha256(f'{w}x{h}:'.encode()+im.tobytes()).hexdigest()
                rows.append(dict(path=p.relative_to(raw).as_posix(),label=cls,class_id=idx,width=w,height=h,sha256=digest))
            except (OSError,ValueError,Image.DecompressionBombError) as exc: invalid.append(dict(path=str(p.relative_to(raw)),error=str(exc)))
    df=pd.DataFrame(rows)
    if df.empty or set(df.label)!=set(CLASSES): raise ValueError('Missing valid images/classes. Run dataset setup first.')
    return df,pd.DataFrame(invalid,columns=['path','error'])

def clean_split(df,seed=42):
    # Remove all conflicting exact-content groups; keep one copy of same-label duplicates.
    conflicts=df.groupby('sha256').class_id.nunique(); bad=set(conflicts[conflicts>1].index)
    clean=df[~df.sha256.isin(bad)].drop_duplicates('sha256').copy()
    train,temp=train_test_split(clean,test_size=.30,stratify=clean.class_id,random_state=seed)
    val,test=train_test_split(temp,test_size=.5,stratify=temp.class_id,random_state=seed)
    manifest=pd.concat([part.assign(split=name) for name,part in [('train',train),('val',val),('test',test)]],ignore_index=True)
    assert manifest.sha256.is_unique
    assert all(set(g.class_id)==set(range(len(CLASSES))) for _,g in manifest.groupby('split'))
    return manifest,df[~df.path.isin(manifest.path)].copy()

def main():
    df,invalid=scan(); manifest,removed=clean_split(df)
    out=ROOT/'data/processed'; out.mkdir(parents=True,exist_ok=True)
    for name,frame in [('inventory',df),('invalid',invalid),('removed_duplicates',removed),('manifest',manifest)]:
        frame.to_csv(out/f'{name}.csv',index=False)
    print(pd.crosstab(manifest.label,manifest.split,margins=True))
    print('Exact duplicates removed; near-duplicates and patient overlap are not ruled out.')

if __name__=='__main__': main()
