"""which part of the gain is smooth herding and which is the 4-px look-up-table comb?  Gaussian-field prediction for 3 warps + real MC for exact warp"""
from mc_noise import *
from longwave import Efold
from atl.ops import splat
def blur(I):
    side=math.exp(-.5);k=torch.tensor([side,1.,side])/(1+2*side);I=torch.nn.functional.pad(I[:,None],(1,)*4,mode='reflect')
    return torch.nn.functional.conv2d(torch.nn.functional.conv2d(I,k.view(1,1,1,3)),k.view(1,1,3,1))[:,0]
def disp(mode,mot,X,t,r,cache):
    if mode=='exact':
        z=torch.zeros(len(X),dtype=torch.long); tt=torch.full((len(X),),float(t)); p=X
        for _ in range(60): p=X-mot.displacement(p,z,tt)
        return mot._coeff_at(p,z)[:,0]*(r-t)
    c=4 if mode=='lut4' else 1
    if mode not in cache: cache[mode]=MotionPriorCMaxLoss(t_ref=r,lut=c).lut_flow(mot,H,W,torch.tensor(float(r)))[0]
    b=min(int(t*15),14); return cache[mode][0,b,(X[:,1]//c).long(),(X[:,0]//c).long()]
def fields(mode,mot,r,q=2,nt=30):
    a=(torch.arange(W*q)+.5)/q; X=torch.cartesian_prod(a,a); z=torch.zeros(len(X),dtype=torch.long); mu=0;s2=0;u=1/q**2/nt;cache={}
    for t in (torch.arange(nt)+.5)/nt:
        y=X+disp(mode,mot,X,float(t),r,cache); w=1-abs(float(t)-r)
        mu=mu+splat(y,torch.full((len(X),),w*u),z,1,H,W,kernel='bilinear'); s2=s2+splat(y,torch.full((len(X),),w*w*u),z,1,H,W,kernel='bilinear')
    gx,gy=sobel(blur(mu)); return gx[:,M:-M,M:-M],gy[:,M:-M,M:-M],blur(s2)[:,M:-M,M:-M].clamp(min=1e-9)
def ratio(fs,lam):
    n=np.mean([1/float((Efold(lam*f[0],(1.8147*lam*f[2]).sqrt())+Efold(lam*f[1],(1.8147*lam*f[2]).sqrt())).mean()) for f in fs]); d=np.mean([1/(2*math.sqrt(2*1.8147*lam*m2(r)/math.pi)) for r in rs]); return n/d
if __name__=='__main__':
    print('E[1/G] ratio wrong/zero (Gaussian field), lam per pol =.25 1 4 16 64 ; crossing lam')
    for l,kA in ((32,.5),(64,.3),(64,.5),(64,.7),(96,.5),(96,.9)):
        k=2*math.pi/l;A=kA/k; mot=motion(lambda x,y:-A*torch.sin(k*x),lambda x,y:-A*torch.sin(k*y),H,W)
        for mode in ('exact','lut1','lut4'):
            fs=[fields(mode,mot,r) for r in rs]
            v=[ratio(fs,x) for x in (.25,1,4,16,64)]
            lo,hi=1e-3,1e3
            for _ in range(40):
                mid=math.sqrt(lo*hi)
                if ratio(fs,mid)<1: hi=mid
                else: lo=mid
            print(l,kA,mode,[round(float(x),4) for x in v],'lam_c %.3f'%hi,flush=True)
