from common import *
T=(np.arange(200000)+.5)/200000
def quad(f,a,b,points=None): return [f(T).mean()]
for r in [0,.2,.5,.9,1]:
    w=lambda t:1-np.abs(t-r)
    print(r,m0(r)-quad(w,0,1,points=[r])[0],m2(r)-quad(lambda t:w(t)**2,0,1,points=[r])[0],q1(r)-quad(lambda t:w(t)*(r-t),0,1,points=[r])[0],q2(r)-quad(lambda t:w(t)**2*(r-t),0,1,points=[r])[0])
# kernel constants from the actual code: single events, dt weight 1
H=W=21; acc=[]
def D(xy):
    n=len(xy); ev=EventPacket(xy,torch.full((n,),.5),torch.ones(n),torch.arange(n),n,H,W)
    I=official_iwe(ev,xy,torch.tensor(.5),False,True,1.); gx,gy=sobel(I); return I,gx,gy
u=(torch.arange(32)+.5)/32; uu=torch.cartesian_prod(u,u)+10
for nm,xy in [('subpixel',uu),('integer',torch.tensor([[10.,10.]]))]:
    I,gx,gy=D(xy)
    print(nm,'kappa',(gx**2).sum((1,2)).mean().item(),(gy**2).sum((1,2)).mean().item(),'C1',(gx.abs()+gy.abs()).sum((1,2)).mean().item(),'K2',(I**2).sum((1,2)).mean().item())
import os,atl; print(atl.__file__)
