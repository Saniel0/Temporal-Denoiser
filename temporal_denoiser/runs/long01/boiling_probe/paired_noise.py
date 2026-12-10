from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from temporal_denoiser.model.temporal_filter import model_from_checkpoint

torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.065)
step = torch.load("temporal_denoiser/runs/long01/preview_step02750.ckpt",map_location="cpu",weights_only=True)
model=model_from_checkpoint(step).to("cuda").eval()
def chw(a):
    if a.ndim==2:
        a=a[...,None]
    return torch.as_tensor(np.asarray(a,dtype=np.float32), device="cuda").permute(2,0,1)[None]
@torch.inference_mode()
def measure(path):
    crop = slice(96,288)
    with np.load(path,allow_pickle=False) as z:
        rays=z["samples_8spp"][:,:,crop,crop].copy()
        guides=[z[k][:,crop,crop].copy() for k in ("albedo","normal","depth","roughness","motion_vectors")]
        ref=z["reference"][:,crop,crop].copy()
    for spp in (1,4):
        state=None
        residuals=[]
        for t,frame_rays in enumerate(rays):
            noisy = torch.cat([chw(frame_rays[i:i+spp].mean(0,dtype=np.float32)) for i in (0,4)])
            features=torch.cat([chw(g[t]) for g in guides],dim=1).expand(2,-1,-1,-1)
            frame=torch.cat([noisy,features],dim=1)
            if state is None:
                state=model.initial_state(frame)
            pred,state=model(frame,state)
            residuals.append(F.avg_pool2d(torch.log1p(pred)-torch.log1p(chw(ref[t])),8,8))
        r=torch.stack(residuals)
        for lag in (1,4):
            d=r[4+lag:]-r[4:-lag]
            a,b=d.unbind(1)
            ratio=((a-b).square().sum()/(a.square().sum()+b.square().sum())).item()
            print(path.stem, spp,lag,ratio,flush=True)
for seed in ("128","073","192","203"):
    measure(Path("data/train_rtx3090")/("train_v2_"+seed+".npz"))
