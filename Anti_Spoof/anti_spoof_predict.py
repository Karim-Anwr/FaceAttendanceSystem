import os
import torch
import torch.nn.functional as F
import cv2
from Anti_Spoof.model_lib.MiniFASNet import MiniFASNetV1, MiniFASNetV2, MiniFASNetV1SE, MiniFASNetV2SE
from Anti_Spoof.data_io import transform as trans
from Anti_Spoof.utility import parse_model_name, get_kernel

MODEL_MAPPING = {
    'MiniFASNetV1': MiniFASNetV1,
    'MiniFASNetV2': MiniFASNetV2,
    'MiniFASNetV1SE': MiniFASNetV1SE,
    'MiniFASNetV2SE': MiniFASNetV2SE
}

class AntiSpoofPredict:
    def __init__(self, model_dir, device_id=0):
        self.device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
        self.models=[]
        self.transform = trans.Compose([trans.ToTensor()])
        self.load_all_models(model_dir)

    def load_all_models(self, model_dir):
        for fname in os.listdir(model_dir):
            if not fname.endswith(".pth"): continue
            path = os.path.join(model_dir,fname)
            try:
                h,w,model_type,_ = parse_model_name(fname)
                kernel = get_kernel(h,w)
                model = MODEL_MAPPING[model_type](conv6_kernel=kernel).to(self.device)
                state = torch.load(path,map_location=self.device)
                if list(state.keys())[0].startswith("module."):
                    state={k[7:]:v for k,v in state.items()}
                model.load_state_dict(state)
                model.eval()
                self.models.append((model,h,w))
            except Exception as e:
                print(f"❌ Failed to load {fname}: {e}")

    def predict(self,img):
        if not self.models: raise RuntimeError("No anti-spoof models loaded.")
        result_real=0.0
        for model,h,w in self.models:
            try:
                resized = cv2.resize(img,(w,h))
                img_t = self.transform(resized).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    pred = model(img_t)
                    pred = F.softmax(pred, dim=1).cpu().numpy()
                result_real += pred[0,1]
            except:
                continue
        return result_real/len(self.models)

    def is_real(self,img,threshold=0.5):
        return self.predict(img)>threshold
