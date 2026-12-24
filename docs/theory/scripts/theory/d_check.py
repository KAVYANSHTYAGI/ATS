import sys,torch,numpy as np
sys.path.insert(0,'/home/tyagi/atl_release');torch.set_num_threads(2)
from atl.objectives.mpcm import official_iwe
from atl.objectives.base import sobel
from atl.ops.reference import ats_pair_sums
from types import SimpleNamespace as NS
torch.manual_seed(0);H=W=128
def edge_scene(N):
    t=torch.rand(N);k=torch.randint(0,6,(N,));y=10+108*torch.rand(N);return torch.stack([12.+k*20+10*(t-.5),y],1),t   # moving vertical edges, v=(10,0)
def G(xy,t,v,tr=.5):
    N=len(t);ev=NS(height=H,width=W,t=t,b=torch.zeros(N,dtype=torch.long),p=torch.ones(N),batch_size=1)
    gx,gy=sobel(official_iwe(ev,xy+(tr-t)[:,None]*torch.tensor([v,0.]),torch.tensor(tr),False,True,1.));return (gx.abs()+gy.abs()).mean().item()
xy,t=edge_scene(200000)
f={v:G(xy,t,v) for v in (10.,5.,0.)}
print('MPCM focus; subsample fraction r: E[G_r]/(r G), E[1/G_r]*r*G, then loss contrast 1/G(v=0) / 1/G(truth)')
for r in (1.,.3,.1,.03,.01,.003):
    out={}
    for v in f:
        g=[]
        for _ in range(20):
            i=torch.randperm(200000)[:int(200000*r)];g.append(G(xy[i],t[i],v))
        g=np.array(g);out[v]=(g.mean()/r/f[v],(1/g).mean()*r*f[v],(1/g).mean())
    print(r,{v:(round(o[0],3),round(o[1],3)) for v,o in out.items()},'contrast %.3f'%(out[0.][2]/out[10.][2]))
g=np.array([f[10.],f[5.]*.2]);print('batch split: joint 1/mean',1/g.mean(),' mean of 1/G',(1/g).mean(),'grad weight ratios (Gbar/G)^2',(g.mean()/g)**2)
# ATS
N=3000;xy,t=edge_scene(N);xy=xy.double();t=t.double();b=torch.zeros(N,dtype=torch.long);h=1.5;eps=.01/H/W
u=torch.randn(N,2).double()*h
def ls(v,anc,src=None):
    vv=v.clone().requires_grad_(True)
    S=ats_pair_sums(xy,t,vv,b,anc,h,1.,anchor_xy=(xy+u)[anc]) if src is None else None
    return torch.log(eps+S/((N-1)*2*np.pi*h*h)),vv
v=torch.tensor([[8.,0.]]).double().expand(N,2)
l,vv=ls(v,torch.arange(N));gf,=torch.autograd.grad(-l.mean(),vv);l=l.detach();Lf=-l.mean()
M=300;Ls=[];gs=torch.zeros_like(gf);sq=0;K=1500
for _ in range(K):
    i=torch.randperm(N)[:M];la,vv=ls(v,i);g,=torch.autograd.grad(-la.mean(),vv);Ls.append(-la.mean().item());gs+=g/K;sq+=((g-gf)**2).sum().item()/K
Ls=np.array(Ls);print('ATS anchors: full',Lf.item(),'mean sub',Ls.mean(),'+-',Ls.std()/K**.5,'var',Ls.var(),'formula',(l.var()/M*(1-M/N)).item())
print('grad: ||mean-full||^2',((gs-gf)**2).sum().item(),'expected from noise',sq/K,'||full||^2',(gf**2).sum().item(),'nonzero source rows in one draw',(g.abs().sum(1)>0).float().mean().item(),'M/N',M/N)
# source subsampling
xa=xy+u
d=xa[:,None]-xy[None]-v[None]*(t[:,None]-t[None])[...,None];Km=torch.exp(-(d**2).sum(-1)/2/h/h)/(2*np.pi*h*h);Km.fill_diagonal_(0)
for r in (1,.3,.1,.03):
    e=[]
    for _ in range(100):
        w=torch.zeros(N).double();w[torch.randperm(N)[:int(r*N)]]=1;c=w.sum()-w;e.append(torch.log(eps+(Km@w)/c).mean().item())
    print('ATS source fraction',r,'E loss %.4f'%-np.mean(e))
