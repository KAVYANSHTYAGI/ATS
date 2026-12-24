# A: 1-D line, truth = static or zoom, p_t = gaussian mixture; smoothed vs plain score, eps floor bound, N=2 collapse, non-cocycle tie
import numpy as np
x=np.linspace(-60,60,6001);dx=x[1]-x[0]
G=lambda z,s:np.exp(-z*z/2/s/s)/np.sqrt(2*np.pi)/s
c=np.array([-20,-7,3,15.]);a=np.array([.3,.2,.3,.2]);s0=0.6
ts=(np.arange(21)+.5)/21
def dens(scale,extra): # mixture transported about 0 with factor scale, then conv var extra
    s=np.sqrt((s0*scale)**2+extra**2); return (a[:,None]*G(x[None]-(c*scale)[:,None],s)).sum(0)
hs=.8  # true log-zoom
def score(hz,h,smooth,eps=0):
    S=0
    for t in ts:
        P=dens(np.exp(hs*t),h if smooth else 0)
        q=np.mean([dens(np.exp(hs*s+hz*(t-s)),h) for s in ts],0)
        S+=np.sum(P*np.log(eps+q+1e-300))*dx/len(ts)
    return S
grid=np.linspace(-.4,2.,49)
for h in (.5,1,2,4):
    f=[score(z,h,True) for z in grid]; f0=[score(z,h,False) for z in grid]
    print('h',h,'argmax smoothed',grid[np.argmax(f)].round(3),'plain',grid[np.argmax(f0)].round(3))
print('eps floor (length 120):  eps*L, argmax, max excess over truth, bound')
for frac in (1e-2,1e-1,1,5):
    e=frac/120; f=np.array([score(z,1.,True,e) for z in grid]); t=score(hs,1.,True,e)
    d=np.mean([np.sum(e*(P:=dens(np.exp(hs*tt),1.))/(e+P))*dx for tt in ts])
    print(frac,grid[f.argmax()].round(3),'%.2e'%(f.max()-t),'%.2e'%np.log1p(d))
# free q: worst case over ALL q is water filling
P=dens(1,1.)
for frac in (1e-2,1e-1,1):
    e=frac/120; lo,hi=1e-6,10
    for _ in range(100):
        m=(lo+hi)/2
        if np.sum(np.maximum(P/m-e,0))*dx>1: lo=m
        else: hi=m
    q=np.maximum(P/m-e,0); print('waterfill excess',frac,'%.3e'%(np.sum(P*np.log((e+q)/(e+P)))*dx),'bound %.3e'%np.log1p(np.sum(e*P/(e+P))*dx))
# exact finite N: contraction T(y)=lam*y static truth, N sources, E S_N by Monte Carlo
r=np.random.default_rng(0)
for N in (2,5,20,100,1000):
    R=min(200000//N,40000)*2; X=r.choice(c,p=a,size=(R,N-1))+s0*r.standard_normal((R,N-1)); xa=r.choice(c,p=a,size=R)+s0*r.standard_normal(R)+r.standard_normal(R)
    L=np.linspace(0,1.1,23); m=[]
    for l in L:
        u=-(xa[:,None]-l*X)**2/2; k=u.max(1); m.append(np.mean(k+np.log(np.exp(u-k[:,None]).mean(1))))
    print('finite N',N,'best lam',L[np.argmax(m)].round(2),'gain over truth %.4f'%(max(m)-m[20]))
