from contextlib import asynccontextmanager
from io import BytesIO
from fastapi import FastAPI,File,HTTPException,UploadFile
from PIL import Image,ImageOps,UnidentifiedImageError
from inference import CLASSES,LABELS_VI,OralClassifier
MAX_BYTES=10*1024*1024; MAX_PIXELS=25_000_000

def create_app(factory=OralClassifier):
    @asynccontextmanager
    async def lifespan(app):
        app.state.classifier=factory(); yield
    app=FastAPI(title='Oral Pattern Recognition API',version='1.0.0',lifespan=lifespan)
    @app.get('/health')
    def health():
        c=app.state.classifier; return {'status':'ok','model':c.arch,'model_source':c.source}
    @app.get('/classes')
    def classes(): return {'classes':[dict(class_id=i,label=c,label_vi=LABELS_VI[i]) for i,c in enumerate(CLASSES)]}
    @app.post('/predict')
    def predict(file:UploadFile=File(...)):
        data=file.file.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES: raise HTTPException(413,'Image exceeds 10 MiB')
        try:
            with Image.open(BytesIO(data)) as im:
                if im.format not in ('JPEG','PNG','WEBP'): raise HTTPException(415,'Only JPEG, PNG, WEBP supported')
                if im.width*im.height>MAX_PIXELS: raise HTTPException(413,'Image exceeds 25 megapixels')
                rgb=ImageOps.exif_transpose(im).convert('RGB')
        except (OSError,ValueError,UnidentifiedImageError,Image.DecompressionBombError): raise HTTPException(400,'Invalid image')
        return app.state.classifier.predict(rgb)
    return app
app=create_app()
