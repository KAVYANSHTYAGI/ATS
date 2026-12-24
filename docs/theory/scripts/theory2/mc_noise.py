from common import *
import sys,time
torch.set_num_threads(6)
H=W=192; g=torch.Generator().manual_seed(1); M=12
rs=[.05,.25,.5,.75,.95]
def gauss_pred(mot,lam,r):
    """Gaussian-field prediction for the actual warp: mu=Sobel(E IWE), sigma^2=kappa*warped w^2 mass (smoothed); dense deterministic pseudo-events"""
    q=4; nt=30
    a=(torch.arange(W*q//2)+.5)/(q//2); X=torch.cartesian_prod(a,a)
    out=[]
    L=MotionPriorCMaxLoss(t_ref=r); tr=torch.tensor(float(r)); lut,edges=L.lut_flow(mot,H,W,tr)
    ys=[];ws=[]
    ts=(torch.arange(nt)+.5)/nt
    from atl.ops import splat
    mu=torch.zeros(1,H,W); s2=torch.zeros(1,H,W); u=1/(q//2)**2/nt
    ix=(X[:,0]//4).long();iy=(X[:,1]//4).long(); z=torch.zeros(len(X),dtype=torch.long)
    for t in ts:
        b=min(int(t*15),14); y=X+lut[0,b,iy,ix]; ww=1-abs(float(t)-r)
        mu+=splat(y,torch.full((len(X),),ww*u),z,1,H,W,kernel='bilinear'); s2+=splat(y,torch.full((len(X),),ww*ww*u),z,1,H,W,kernel='bilinear')
    def blur(I):
        side=math.exp(-.5);k=torch.tensor([side,1.,side])/(1+2*side);I=torch.nn.functional.pad(I[:,None],(1,)*4,mode='reflect')
        return torch.nn.functional.conv2d(torch.nn.functional.conv2d(I,k.view(1,1,1,3)),k.view(1,1,3,1))[:,0]
    gx,gy=sobel(blur(mu)); sg=(1.8147*lam*blur(s2)).clamp(min=1e-9).sqrt()
    def Ef(m,s): z=m/s/math.sqrt(2); return s*math.sqrt(2/math.pi)*torch.exp(-z*z)+m*torch.erf(z)
    a=(Ef(lam*gx,sg)+Ef(lam*gy,sg))[:,M:-M,M:-M]
    return float(a.mean())
if __name__=='__main__':
    zero=motion(lambda x,y:0*x,lambda x,y:0*x,H,W)
    print('lam l kA A | simG0 sqrtlaw | ratio E[1/G] sim, gauss | dTV | full-loss diff | var ratio sim | G ratio at r=.5 sim | flow rms')
    for l in (32,64,96):
        k=2*math.pi/l
        for kA in (.5,.9,2.,4.):
            A=kA/k; mot=motion(lambda x,y:-A*torch.sin(k*x),lambda x,y:-A*torch.sin(k*y),H,W)
            for lam in (.25,1,4,16,64):
                reps=max(1,min(6,int(16/lam)))
                R={'z':[],'w':[]}
                for rep in range(reps):
                    ev=packet(*noise(lam,H,W,g),H,W)
                    R['z'].append([G_code(ev,zero,r,M) for r in rs]); R['w'].append([G_code(ev,mot,r,M) for r in rs])
                z=np.array(R['z']).mean(0); w=np.array(R['w']).mean(0)
                pr=np.array([gauss_pred(mot,lam,r) for r in rs]); pz=np.array([2*math.sqrt(2*1.8147*lam*m2(r)/math.pi) for r in rs])
                lz=(1/z[:,0]).mean(); lw=(1/w[:,0]).mean(); dtv=w[:,1].mean()-z[:,1].mean()
                print(f"{lam:6} {l:3} {kA:3} {A:5.1f} | {z[:,0].mean():7.3f} {pz.mean():7.3f} | {lw/lz:6.4f} {(1/pr).mean()/(1/pz).mean():6.4f} | {dtv:.4f} | {lw+dtv-lz:+.4f} | {w[:,2].mean()/z[:,2].mean():6.3f} | {w[2,0]/z[2,0]:.4f} | {A*1.0:.1f}",flush=True)
