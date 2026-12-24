import math, torch, numpy as np
from atl.core.events import EventPacket
from atl.motion.trajectories import PixelTrajectories
from atl.objectives.mpcm import MotionPriorCMaxLoss, official_iwe
from atl.objectives.base import sobel
from atl.objectives.ats import AnchoredExact
def packet(xy,t,p,H,W):
    o=torch.argsort(t); n=len(t)
    return EventPacket(xy[o].float(),t[o].float(),p[o].float(),torch.zeros(n,dtype=torch.long),1,H,W)
def noise(lam,H,W,g,integer=False):
    """homogeneous Poisson, lam per pixel PER POLARITY per window"""
    n=int(torch.poisson(torch.tensor(2.*lam*H*W),generator=g))
    xy=torch.rand(n,2,generator=g)*torch.tensor([W-1e-3,H-1e-3])
    if integer: xy=xy.floor()
    t=torch.rand(n,generator=g); p=(torch.rand(n,generator=g)<.5).float()*2-1
    return xy,t,p
def motion(fx,fy,H,W,tile=4):
    """fx,fy callables of pixel coords -> displacement per window"""
    ys,xs=torch.meshgrid(torch.arange(H).float(),torch.arange(W).float(),indexing='ij')
    return PixelTrajectories(torch.stack([fy(xs,ys)+0*xs,fx(xs,ys)+0*xs])[None],1,'polynomial',tile)
def G_code(ev,mot,r,m=0,split=True):
    """same lines as MotionPriorCMaxLoss.__call__, with an interior crop m; returns G, TV term, warped"""
    L=MotionPriorCMaxLoss(t_ref=r,polarity_split=split); H,W=ev.height,ev.width
    tr=torch.tensor(float(r)); lut,edges=L.lut_flow(mot,H,W,tr)
    b=(torch.searchsorted(edges,ev.t.contiguous())-1).clamp(0,L.num_bins-1)
    iy=(ev.xy[:,1]//4).long().clamp(0,lut.shape[2]-1); ix=(ev.xy[:,0]//4).long().clamp(0,lut.shape[3]-1)
    w=ev.xy+lut[ev.b,b,iy,ix]
    I=official_iwe(ev,w,tr,split,True,1.0); gx,gy=sobel(I)
    a=gx.abs()+gy.abs()
    if m: a=a[:,m:-m,m:-m]
    from atl.objectives.cmax import charbonnier_tv
    f=lut.permute(0,1,4,2,3).reshape(L.num_bins,2,lut.shape[2],lut.shape[3])
    if m: I=I[:,m:-m,m:-m]
    return float(a.mean()),float(.003*charbonnier_tv(f)),float(I.var(dim=(-2,-1)).mean())
# moments
m0=lambda r:.5+r*(1-r)
m2=lambda r:(1+3*r*(1-r))/3
q1=lambda r:(2*r-1)*(1+2*r-2*r*r)/6
def q2(r):
    f=lambda u:u*u/2-2*u**3/3+u**4/4
    return f(r)-f(1-r)
RS=[.05,.15,.25,.35,.45,.55,.65,.75,.85,.95]
KR=math.sqrt(32*16/math.pi)
def jinc(z):
    return float(2*torch.special.bessel_j1(torch.tensor(float(z)))/z) if z>0 else 1.
