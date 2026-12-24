"""long-wave formula vs Monte Carlo with an ANALYTIC 1-D herding flow (no tiles, no look-up table), real IWE+Sobel code"""
from mc_noise import *
import longwave as lw
lw.KAP=1.8147
g=torch.Generator().manual_seed(11); l=96;k=2*math.pi/l
def warp(xy,t,A,r):
    p=xy[:,0].double(); x=p.clone(); lo=x-abs(A)-1; hi=x+abs(A)+1
    for _ in range(45):
        m=(lo+hi)/2; f=m-t*A*torch.sin(k*m)-x; hi=torch.where(f>0,m,hi); lo=torch.where(f>0,lo,m)
    y=xy.clone(); y[:,0]=(x+(r-t)*(-A*torch.sin(k*(lo+hi)/2))).float(); return y
print('kA lam s | 1/G ratio (5 t_ref) MC (se) | long-wave formula')
for kA in (.5,.9):
    A=kA/k
    for lam in (.25,1,4,16):
        reps=int({.25:60,1:40,4:16,16:5}[lam]); q=[]
        for rep in range(reps):
            ev=packet(*noise(lam,H,W,g),H,W); a=[];b=[]
            for r in rs:
                for L,y in ((a,ev.xy),(b,warp(ev.xy,ev.t,A,r))):
                    I=official_iwe(ev,y,torch.tensor(r),True,True,1.); gx,gy=sobel(I); L.append(float((gx.abs()+gy.abs())[:,6:-6,6:-6].mean()))
            q.append(np.mean([1/x for x in b])/np.mean([1/x for x in a]))
        s=lam*k*k; f=[lw.F(s,kA,r) for r in rs]
        print(kA,lam,round(s,4),'| %.4f (%.4f) | %.4f'%(np.mean(q),np.std(q)/reps**.5,np.mean([1/x[0] for x in f])/np.mean([1/x[1] for x in f])),flush=True)
