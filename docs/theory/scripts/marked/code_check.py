"""AnchoredExact(marked=True) against the formula  log(eps + (1/W) sum_{j != i, p_j = p_i} G_h(x_i - x_j - v_j (t_i - t_j)))."""
import torch, math
from atl.core.events import EventPacket
from atl.motion import PixelTrajectories
from atl.objectives.ats import AnchoredExact
torch.manual_seed(0); H=W=48; n=1500; h=1.5
t,_=torch.sort(torch.rand(n)); xy=torch.rand(n,2)*30+9; p=(torch.rand(n)<.4).float()*2-1; b=torch.zeros(n,dtype=torch.long)
ev=EventPacket(xy,t,p,b,1,H,W); c=torch.zeros(1,2,H,W); c[:,0]=3; c[:,1]=5; mo=PixelTrajectories(c,K=1); v=mo.velocity(xy,t,b)
o=AnchoredExact(h=h,tau=1.,n_anchors=None,smooth_anchors=False,dequantize=False,visibility=False,marked=True,cut=6.)
s,a=o.log_scores(ev,mo); d=(xy[:,None]-xy[None])-v[None]*(t[:,None]-t[None])[...,None]
K=torch.exp(-(d**2).sum(-1)/2/h/h)/(2*math.pi*h*h); K.fill_diagonal_(0); same=(p[:,None]==p[None])
W0=n-1
for name,M in (('marked',K*same),('unmarked',K)):
    f=torch.log(.01/H/W+M.sum(1)/W0); print(name,'max |code - formula| =',float((s-f).abs().max()))
