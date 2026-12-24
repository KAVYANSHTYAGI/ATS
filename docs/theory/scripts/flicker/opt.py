"""Gradient descent on the real losses from the truth and from a wrong start; 16 px control grid. Final EPE to the truth."""
from valley import *
import sys
v=(10.,4.); Tv=torch.tensor([v[1],v[0]])
def model(c): return PixelTrajectories(torch.nn.functional.interpolate(c,size=(H,W),mode='bilinear',align_corners=False),1,'polynomial',4)
def run(ev,kind,start,steps=150,lr=.4,seed=0):
    torch.manual_seed(seed); c=(Tv+torch.tensor(start)).view(1,2,1,1).expand(1,2,12,12).clone().requires_grad_(); op=torch.optim.Adam([c],lr=lr)
    f=MotionPriorCMaxLoss(); a=AnchoredExact(h=1.,n_anchors=15000,visibility=False)
    from atl.objectives.cmax import charbonnier_tv
    for i in range(steps):
        m=model(c); L=f(ev,m)['loss'] if kind=='focus' else a(ev,m)['loss']+.003*charbonnier_tv(m.tile_c)
        op.zero_grad(); L.backward(); op.step()
    with torch.no_grad():
        m=model(c); d=(m.tile_c[0]-Tv.view(2,1,1)).norm(dim=0)[6:-6,6:-6]; q=ev_loss(ev,m); t=ev_loss(ev,trans(v))
        at=float((ats(ev,trans(v),1.,0)-ats(ev,m,1.,0)).mean())
    return float(d.mean()),q[1]-t[1],at
g=torch.Generator().manual_seed(11); f=pattern('patches',torch.Generator().manual_seed(7),corr=16.)
E_=edges(3.,g)
def add(b): return packet(*[torch.cat(z) for z in zip(E_,b)],H,W)
n=noise(5.,H,W,g)
S={'edges':packet(*E_,H,W),'edges+flicker5':add(flicker(f,5.,v,g,integer=False,regular=False)),
 'edges+flicker5 no100Hz':add(flicker(f,5.,v,g,time='within',integer=False,regular=False)),'edges+uniform5':add(n)}
print('scene | loss | start error (dy,dx) | final EPE px | full focus loss end-truth (<0: loss prefers wrong) | ATS truth-end (>0 truth)')
for s,ev in S.items():
    for kind in ('focus','ats'):
        for st in ((0.,0.),(0.,8.)):
            r=run(ev,kind,st); print(s,'|',kind,'|',st,'| %.2f | %+.4f | %+.4f'%r,flush=True)
