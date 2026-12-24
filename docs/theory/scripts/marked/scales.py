"""Scales only (no training result): mean |grad F| of the ground-truth flow, and 1/G of the focus term at the best constant flow, zero flow, and patchwise GT."""
import numpy as np, torch
from atl.data.dsec import DSECSequence
from atl.core.events import EventPacket
from atl.motion import PixelTrajectories
from atl.objectives.mpcm import MotionPriorCMaxLoss
R='/home/tyagi/atl_project/data/dsec/train/'

for s in ('zurich_city_09_a','zurich_city_10_b','zurich_city_01_a','zurich_city_02_a','thun_00_a'):
    q=DSECSequence(R+s); T=[]; iG=[]; rmsdiv=[]
    for i in np.linspace(3,len(q)-4,5).astype(int):
        d=q[i]; g=torch.as_tensor(d['flow']).float(); m=torch.as_tensor(d['valid']).bool(); g=g if g.shape[0]==2 else g.permute(2,0,1)
        a=(g[:,1:]-g[:,:-1]).abs()[:,m[1:]&m[:-1]]; b=(g[:,:,1:]-g[:,:,:-1]).abs()[:,m[:,1:]&m[:,:-1]]; T.append([float(a.mean()+b.mean()),float(a.median()+b.median())])
        xy,t,p=torch.stack([torch.as_tensor(d['x']).float(),torch.as_tensor(d['y']).float()],1),torch.as_tensor(d['t']).float(),torch.as_tensor(d['p']).float(); j=torch.randperm(len(t))[:200000].sort().values; xy,t,p=xy[j],t[j],p[j]
        ev=EventPacket(xy,t,torch.where(p>0,1.,-1.),torch.zeros(len(t),dtype=torch.long),1,480,640); med=g[:,m].median(1).values
        r=[]
        for f in (torch.zeros(2),med):
            c=f[:,None,None].expand(2,480,640)[None].clone(); 
            r.append(float(MotionPriorCMaxLoss(t_ref=.5,num_knn=1,smooth_weight=0)(ev,PixelTrajectories(c.flip(1),K=1))['focus']))
        iG.append(r)
    T,iG=np.array(T),np.array(iG); print(s,'GT flow TV mean %.3f median %.3f'%tuple(T.mean(0)),'| 10*TV %.2f'%(10*T[:,0].mean()),'| 1/G zero, median-GT flow: %.3f %.3f'%tuple(iG.mean(0)),flush=True)
