"""Nap mang BiFold (U-Net nho cu HOAC SigLIP+LoRA co cau lenh) va du doan 4 diem tren anh 160x120.
   pred = load_model('bifold_sig.pt');  uv = pred.predict(img_uint8_120x160x3, 'fold the cloth ...');  xy = np.c_[uv, np.ones(4)] @ pred.A"""
import numpy as np, torch
from bifold_common import PHRASE
DIRS = ('up', 'down', 'left', 'right')
def dir_of_text(text):
    """cau lenh -> huong gap trong anh (0 up, 1 down, 2 left, 3 right); cau lenh la mot trong cac cau trong PHRASE, neu khong thi bao loi (khong doan bua)."""
    t = (text or '').strip()
    for i, k in enumerate(DIRS):
        if t in PHRASE[k]: return i
    raise ValueError('Cau lenh gap khong hop le: ' + repr(t))
class Pred:
    def __init__(self, path):
        ck = torch.load(path, weights_only=False, map_location='cpu'); self.A = ck['A']; self.sig = 'siglip' in ck
        if self.sig:
            from bifold_siglip import BiFoldSig, decode
            self.net = BiFoldSig(pretrained=True, img=ck['img'], siglip=ck['siglip']); self.net.load_state_dict(ck['state'], strict=False); self.dec = decode; self.sx, self.sy = ck['img'] / 160, ck['img'] / 120
        else:
            from bifold_net import BiFoldNet, decode
            self.ncls = ck.get('ncls', 0); self.net = BiFoldNet(ncls=self.ncls); self.net.load_state_dict(ck['state']); self.dec = decode; self.sx = self.sy = 1.0
        self.net.eval()
    def predict(self, img, text=None):
        x = torch.tensor(img).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            if self.sig: lg = self.net(x, [text or 'fold the cloth'])
            elif self.ncls: lg = self.net(x, torch.tensor([dir_of_text(text)]))
            else: lg = self.net(x)
            uv = self.dec(lg)[0].numpy(); self.last = lg[0].float().cpu().numpy()      # logits 4 heatmap (de ve len video)
        uv[:, 0] /= self.sx; uv[:, 1] /= self.sy
        return uv
def load_model(path): return Pred(path)
