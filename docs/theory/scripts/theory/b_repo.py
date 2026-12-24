# B with the repo's own official_iwe + Sobel: zoom collapse on edge scene, t_ref fixed 0 vs averaged reciprocal over random t_ref
import sys,torch,numpy as np
sys.path.insert(0,'/home/tyagi/atl_release');torch.set_num_threads(2)
from atl.objectives.mpcm import official_iwe
from atl.objectives.base import sobel
from types import SimpleNamespace as NS
torch.manual_seed(0)
H=W=200;N=200000
def scene(noise,R=60):
    e=torch.randint(0,4,(N,));s=torch.rand(N)*2*R-R;o=torch.tensor([-R,R,-R,R.__float__()]) if False else None
    x=torch.where(e<2,s,torch.where(e==2,-R*1.,R*1.));y=torch.where(e==0,-R*1.,torch.where(e==1,R*1.,s))
    p=torch.stack([x,y],1);a=0.5;c,q=np.cos(a),np.sin(a);p=p@torch.tensor([[c,-q],[q,c]],dtype=torch.float32)
    return p+noise*torch.randn(N,2)+100
for noise in (0.,1.):
    xy=scene(noise);t=torch.rand(N);ev=NS(height=H,width=W,t=t,b=torch.zeros(N,dtype=torch.long),p=torch.ones(N),batch_size=1)
    def G(z,tr):
        w=100+(xy-100)*torch.exp(z*(t-tr))[:,None]   # event at t moved to tr under log-zoom rate -z (contracts events t<tr for z>0)
        gx,gy=sobel(official_iwe(ev,w,torch.tensor(tr),False,True,1.0));I=official_iwe(ev,w,torch.tensor(tr),False,True,1.0)
        return (gx.abs()+gy.abs()).mean().item(),I.pow(2).mean().item()
    trs=[(i+.5)/20 for i in range(20)]
    g0=[G(0.,tr) for tr in trs];gf=G(0.,0.)
    for z in (-1.,-3.,-10.,-30.,-300.):
        g=[G(z,tr) for tr in trs];s=G(z,0.)
        print('noise',noise,'z',z,'| fixed tref=0: L1 gain %.3f energy gain %.1f'%(s[0]/gf[0],s[1]/gf[1]),'| random tref: E[1/G] ratio %.3f  E[G] ratio %.3f'%(np.mean([1/a for a,_ in g])/np.mean([1/a for a,_ in g0]),np.mean([a for a,_ in g])/np.mean([a for a,_ in g0])))
