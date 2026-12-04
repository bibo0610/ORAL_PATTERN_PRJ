from pathlib import Path
import os,sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Project3_Notebooks/src'))
from modeling import CLASSES,LABELS_VI,build_model,image_transform
from PIL import ImageOps

class OralClassifier:
    def __init__(self):
        folder=Path(__file__).resolve().parent/'models'; selected=folder/'selected_model.pth'
        path=Path(os.getenv('ORAL_MODEL_PATH',str(selected if selected.exists() else folder/'best_crossvit_baseline.pth')))
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        if 'state_dict' in checkpoint:
            if tuple(checkpoint['classes'])!=CLASSES: raise ValueError('Checkpoint label order mismatch')
            self.arch=checkpoint['arch']; state=checkpoint['state_dict']; self.source='new_experiment'
        else:
            self.arch='crossvit_9_240'; state=checkpoint; self.source='legacy_demo'
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model=build_model(self.arch); self.model.load_state_dict(state,strict=True); self.model.to(self.device).eval()
        self.transform=image_transform()

    @torch.inference_mode()
    def predict(self,image):
        x=self.transform(ImageOps.exif_transpose(image).convert('RGB')).unsqueeze(0).to(self.device)
        probs=self.model(x).softmax(1)[0].cpu().tolist()
        scores=[dict(class_id=i,label=CLASSES[i],label_vi=LABELS_VI[i],score=probs[i]) for i in sorted(range(len(CLASSES)),key=lambda i:probs[i],reverse=True)]
        return dict(model=self.arch,model_source=self.source,prediction=scores[0],scores=scores,disclaimer='Educational prototype only; not a medical diagnosis. No healthy or unknown class.')
