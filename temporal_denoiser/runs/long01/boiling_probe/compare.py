from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import flip_evaluator
from src.metrics.evaluator import auto_exposure_for_reference
from temporal_denoiser.model.temporal_filter import model_from_checkpoint, frame_scale, reprojection, warp

torch.cuda.set_per_process_memory_fraction(.16)
torch.set_num_threads(2)
frozen = torch.load("temporal_denoiser/runs/long01/preview_step02750.ckpt", map_location="cpu", weights_only=True)
model = model_from_checkpoint(frozen).to("cuda").eval()
offsets = []
hook = model.offset.register_forward_hook(lambda m, args, value: offsets.append(6*value.tanh()))
FIELDS = ("albedo","normal","depth","roughness","motion_vectors")
def tensor(image):
    if image.ndim == 2:
        image = image[...,None]
    return torch.as_tensor(np.asarray(image,dtype=np.float32),device="cuda").permute(2,0,1)[None]
def blur(image):
    return F.avg_pool2d(F.pad(F.avg_pool2d(F.pad(image,(2,2,2,2),mode="replicate"),5,1),(2,2,2,2),mode="replicate"),5,1)
def array(t):
    return t[0].permute(1,2,0).contiguous().cpu().numpy()
@torch.inference_mode()
def measure(seq, spp, other, exposure):
    pieces = defaultdict(list)
    coarse = defaultdict(list)
    full_err = {}
    old_result = last_geometry = state = None
    ref = seq["reference"]
    stride = 2 if len(ref) < 10 else 8
    for t in range(len(ref)):
        rgb = tensor(seq["samples_4spp"][t,:spp].mean(axis=0,dtype=np.float32))
        features = [tensor(seq[field][t]) for field in FIELDS]
        alb, normal, depth, roughness, flow = features
        frame = torch.cat([rgb,*features],dim=1)
        if state is None:
            state = model.initial_state(frame)
        pred, state = model(frame,state)
        shifted, inside = reprojection(flow+offsets.pop())
        z = torch.log1p(depth.clamp(0,10000))
        current_geometry = torch.cat((normal,z),dim=1)
        proposed = pred
        if old_result is not None:
            scale = frame_scale(rgb).clamp_min(1e-8)
            logp = torch.log1p(pred/scale)
            previous_geometry = warp(last_geometry,shifted)
            geom_diff = previous_geometry-current_geometry
            gate = inside * torch.exp(-6*geom_diff[:,3:].abs()-2*geom_diff[:,:3].square().sum(1,keepdim=True))
            delta = blur(torch.log1p(warp(old_result,shifted)/scale) - logp)
            gate = gate * torch.exp(-4*delta.abs().mean(1,keepdim=True))
            proposed = torch.expm1((logp + .5*gate*delta.clamp(-.20,.20)).clamp_min(0))*scale
        old_result, last_geometry = proposed, current_geometry
        reference = tensor(ref[t])
        logref = torch.log1p(reference)
        predictions = {"current":pred, "probe":proposed}
        predictions.update({name:tensor(frames[t]) for name,frames in other.items()})
        for name, out in predictions.items():
            err = torch.log1p(out)-logref
            coarse[name].append(F.avg_pool2d(err,8,8))
            gx = err[:,:,:,1:]-err[:,:,:,:-1]
            gy = err[:,:,1:,:]-err[:,:,:-1,:]
            pieces[name,"grad"].append(.5*(gx.abs().mean()+gy.abs().mean()).item())
            if t:
                grid, inside_surface = reprojection(flow)
                mask = inside_surface * (1-tensor(seq["disocclusion"][t]))
                temporal = (err-warp(full_err[name],grid)).abs()*mask
                pieces[name,"warp"].append((temporal.sum()/(3*mask.sum()).clamp_min(1)).item())
            full_err[name] = err
            if t%stride == 0:
                value=flip_evaluator.evaluate(ref[t].astype("f4")*exposure,array(out)*exposure,"HDR",inputsRGB=False,applyMagma=False,computeMeanError=True)[1]
                pieces[name,"flip"].append(float(value))
    for name, maps in coarse.items():
        m = torch.cat(maps)
        for lag in (1,4):
            pieces[name,"patch"+str(lag)].append((m[lag:]-m[:-lag]).abs().mean().item())
    return {name:[float(np.mean(pieces[name,metric])) for metric in ("patch1","patch4","warp","grad","flip")] for name in coarse}

def read_seq(archive):
    return {k:archive[k] for k in (*FIELDS,"reference","samples_4spp","disocclusion")}
print("Ordered columns: patch1, patch4, warp, grad, HDR-FLIP",flush=True)
rows=defaultdict(list)
for path in sorted(Path("temporal_denoiser/cache/stage4_val_1729").glob("*.npz")):
    with np.load(path) as a:
        seq=read_seq(a)
    expo=auto_exposure_for_reference(seq["reference"].astype("f4"))
    for spp in (1,4):
        scores=measure(seq,spp,{},expo)
        for key,val in scores.items():
            rows[spp,key].append(val)
for spp in (1,4):
    a,b=[np.array(rows[spp,k]) for k in ("current","probe")]
    print("validation",spp,len(a),a.mean(0),b.mean(0),"change%",100*(b.mean(0)/a.mean(0)-1),"improved counts",(b<a).sum(0),flush=True)
for path in sorted(Path("data/test").glob("*.npz")):
    if path.stem not in ("03_moving_light_shadows", "04_glossy_specular_reflections", "10_volumetric_fog_godrays"):
        continue
    with np.load(path) as arch:
        seq=read_seq(arch)
    with np.load(Path("results/cache")/(path.stem+"_4spp.npz")) as cache:
        other={"OptiX":cache["pred_OptiX_Temporal"], "NPPD-Large":cache["pred_NPPD_Large"]}
        expo=float(cache["exposure"][0])
    print("test",path.stem,measure(seq,4,other,expo),flush=True)
