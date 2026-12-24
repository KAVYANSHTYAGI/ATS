"""Flicker event synthesis on the real loss code. Pattern f (H,W) attached to the scene, moved by v px/window."""
from base_common import *
import math, torch, numpy as np
H=W=192; C=24
RSF=[.1,.3,.5,.7,.9]
def smooth_field(corr,g,H=H+80,W=W+80):
    k=torch.fft.fftfreq(H)[:,None]**2+torch.fft.rfftfreq(W)[None]**2
    x=torch.fft.irfft2(torch.fft.rfft2(torch.randn(H,W,generator=g))*torch.exp(-2*math.pi**2*corr**2*k),s=(H,W))
    return x/x.std()
def pattern(kind,g,contrast=.35,corr=8.):
    """mean event count per px per burst per polarity, on a canvas padded by 40"""
    if kind=='flat': return torch.ones(H+80,W+80)
    z=smooth_field(corr,g)
    if kind=='texture': f=(1+contrast*z).clamp(min=0)
    elif kind=='blobs': f=(z>1.0).float()
    elif kind=='patches': f=(z>0).float()
    return f/f.mean()
def flicker(f,rate,v,g,n=10,time='burst',width=.004,integer=True,regular=False):
    """rate = events/px/polarity/window. Each polarity bursts n times; ON and OFF half a period apart.
    time: burst | within (uniform in its own period = same per-period counts, no 100 Hz) | shuffle (uniform over the window)"""
    xs=[];ts=[];ps=[]; ph=.2
    HH,WW=f.shape
    for s,off in ((1.,0.),(-1.,.5)):
        for k in range(n):
            m=f*rate/n
            c=(m+torch.rand(HH,WW,generator=g)).floor().long() if regular else torch.poisson(m,generator=g).long()
            i=torch.repeat_interleave(torch.arange(HH*WW),c.reshape(-1)); N=len(i)
            x=torch.stack([(i%WW).float(),(i//WW).float()],1)+torch.rand(N,2,generator=g)-40
            t=(k+ph+off)/n+width*torch.randn(N,generator=g)
            if time=='within': t=(k+ph+off)/n+(torch.rand(N,generator=g)-.5)/n
            if time=='shuffle': t=torch.rand(N,generator=g)
            t=t%1.0
            x=x+t[:,None]*torch.tensor(v)
            if integer: x=(x).floor()
            q=(x>=0).all(1)&(x[:,0]<=W-1)&(x[:,1]<=H-1)
            xs.append(x[q]);ts.append(t[q]);ps.append(torch.full((int(q.sum()),),s))
    return torch.cat(xs),torch.cat(ts),torch.cat(ps)
def trans(v): return motion(lambda x,y:v[0]+0*x,lambda x,y:v[1]+0*x,H,W)
def herdm(l,kA,v):
    k=2*math.pi/l;A=kA/k
    return motion(lambda x,y:v[0]-A*torch.sin(k*x),lambda x,y:v[1]-A*torch.sin(k*y),H,W)
def ev_loss(ev,m,rs=RSF):
    q=np.array([G_code(ev,m,r,C) for r in rs]); return (1/q[:,0]).mean(),(1/q[:,0]).mean()+q[:,1].mean(),q[:,2].mean()
def ats(ev,mot,h,seed,n=15000):
    o=AnchoredExact(h=h,n_anchors=n,seed=seed,visibility=False); s,a=o.log_scores(ev,mot); xy=ev.xy[a]
    k=((xy>C)&(xy<W-C)).all(1); return s[k]
