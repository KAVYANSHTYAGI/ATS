"""Does average-pooling the predicted flow (no retraining) change validation error?
Use: python output_pooling.py DATA_ROOT name=checkpoint.pt ..."""
import sys, numpy as np, torch, torch.nn.functional as F
from atl.data.dsec import VAL_SEQS, DSECFlowDataset, collate
from atl.models import UNet
from atl.ops import voxel_grid
from atl.motion import PixelTrajectories
N={}
for a in sys.argv[2:]:
    n,p=a.split("="); m=UNet(15,2,64); m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True)["model"]); N[n]=m.eval()
ds=DSECFlowDataset(sys.argv[1],VAL_SEQS,windows="gt"); R={n:{} for n in N}
with torch.no_grad():
    for q in range(100):
        it=collate([ds[int((q+.5)*len(ds)/100)]]); ev=it["events"]; x=voxel_grid(ev.xy,ev.t,ev.p,ev.b,1,15,480,640); v=it["valid"][0]
        for n,m in N.items():
            f=PixelTrajectories(m(x),K=1).flow_field(1,480,640)
            for s in (1,8,16,32):
                g=f if s==1 else F.interpolate(F.avg_pool2d(f,s),size=(480,640),mode="bilinear",align_corners=False)
                R[n].setdefault(s,[]).append(float((g[0]-it["flow"][0]).norm(dim=0)[v].mean()))
for n in N: print(n,{s:round(float(np.mean(e)),3) for s,e in R[n].items()})
