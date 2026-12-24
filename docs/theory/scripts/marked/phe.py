"""Degenerate solutions of the event photometric error with a free image. Uses the repository's photometric_error where 2-D."""
import numpy as np, torch
from atl.core.events import EventPacket
from atl.motion import PixelTrajectories
from atl.objectives.photometric import photometric_error
C=.2; H=W=80
def packet(x,y,t,p):
    o=np.argsort(t,kind='stable'); T=lambda a:torch.tensor(np.asarray(a)[o],dtype=torch.float32); n=len(t)
    return EventPacket(torch.stack([T(x),T(y)],1),T(t),T(p),torch.zeros(n,dtype=torch.long),1,H,W)
def phe(ev,vx,vy,Lm):
    c=torch.zeros(1,2,H,W); probe=PixelTrajectories(torch.stack([torch.ones(H,W),torch.zeros(H,W)])[None],K=1).velocity(ev.xy[:1],ev.t[:1],ev.b[:1])[0]
    ix=0 if probe[0]>.5 else 1; c[:,ix]=torch.as_tensor(vx,dtype=torch.float32); c[:,1-ix]=torch.as_tensor(vy,dtype=torch.float32)
    class M:                                   # velocity read at the raw pixel, as in the paper (eq. 2)
        velocity=staticmethod(lambda x,t,b: torch.stack([c[0,ix][x[:,1].long(),x[:,0].long()],c[0,1-ix][x[:,1].long(),x[:,0].long()]],1))
    s,n=photometric_error(ev,M,torch.as_tensor(Lm,dtype=torch.float32)[None],C); return float(s/n)/C
Y,X=np.mgrid[0:H,0:W].astype(float)
print('1. ramp, true v=(20,0): loss/C')
dt=C/(.1*20); xs,ys,ts=np.meshgrid(np.arange(25,55),np.arange(25,55),np.arange(0,1,dt),indexing='ij'); ev=packet(xs.ravel(),ys.ravel(),ts.ravel(),-np.ones(ts.size))
for v,gx in (((20,0),(.1,0)),((0,20),(0,.1)),((-20,0),(-.1,0)),((5,5),(.2,.2)),((0,0),(.1,0))): print('   v',v,'image ramp',gx,'%.4f'%phe(ev,*v,gx[0]*X+gx[1]*Y))
print('2. one usable pair per pixel, random polarity and times, image = fixed ramp along y unrelated to anything')
r=np.random.default_rng(0); xs,ys=np.meshgrid(np.arange(20,60),np.arange(20,60),indexing='ij'); n=xs.size; t1=r.random(n)*.4; t2=t1+.2+r.random(n)*.4; p=r.choice([-1.,1.],n); s=.1
ev=packet(np.r_[xs.ravel(),xs.ravel()],np.r_[ys.ravel(),ys.ravel()],np.r_[t1,t2],np.r_[p,p]); vy=np.zeros((H,W)); vy[ys.ravel(),xs.ravel()]=-p*C/(s*(t2-t1)); print('   loss/C %.2e'%phe(ev,np.zeros((H,W)),vy,s*Y),' (zero flow: %.3f)'%phe(ev,np.zeros((H,W)),np.zeros((H,W)),s*Y))
