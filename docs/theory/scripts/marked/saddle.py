"""(v=0, any image) and (constant image, any v): gradients of the photometric error, repository code."""
import torch
from atl.core.events import EventPacket
from atl.objectives.photometric import photometric_error
torch.manual_seed(0); H=W=32; n=600
x=torch.randint(6,26,(n,2)).float(); t,_=torch.sort(torch.rand(n)); ev=EventPacket(x,t,torch.where(torch.rand(n)<.5,1.,-1.),torch.zeros(n,dtype=torch.long),1,H,W)
def run(v0,L0):
    v=v0.clone().requires_grad_(); L=L0.clone().requires_grad_()
    class M: velocity=staticmethod(lambda x,t,b: v[x[:,1].long(),x[:,0].long()])
    s,k=photometric_error(ev,M,L[None]); (s/k).backward(); return 'loss/C %.3f |dL| %.2e |dv| %.2e'%(float(s/k)/.2,L.grad.norm(),v.grad.norm())
z=torch.zeros(H,W,2); R=torch.randn(H,W)*.05; V=z+torch.tensor([3.3,1.7])
print('v=0, image const ',run(z,torch.zeros(H,W))); print('v=0, image random',run(z,R)); print('v!=0, image const',run(V,torch.zeros(H,W))); print('v!=0, random     ',run(V,R))
