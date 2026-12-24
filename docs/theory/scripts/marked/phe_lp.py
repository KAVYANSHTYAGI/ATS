"""Best image for a given 1-D flow by linear programming: what does the photometric error with a free image prefer? (needs scipy)"""
import numpy as np
from scipy.optimize import linprog
import scipy.sparse as sp
C=.2; r=np.random.default_rng(0)
# ---------------- 1-D, best image for a given flow by linear programming
M=200; off=70
def crossings(sig,t):                          # ideal log pixel with threshold C, random initial reference
    ref=sig[0]+C*(r.random()-.5); out=[]
    for tt,z in zip(t,sig):
        while z-ref>=C: ref+=C; out.append((tt,1.))
        while ref-z>=C: ref-=C; out.append((tt,-1.))
    return out
def simulate(Lraw,px,NT=2001):
    t=np.linspace(0,1,NT); E=[]
    for x0 in px:
        e=crossings(Lraw(x0,t),t); E+= [(x0,e[i][0],e[i-1][0],e[i][1]) for i in range(1,len(e))]
    return np.array(E)
def best(E,v):                                 # min over images of mean |eps| / C ; v: function of pixel
    vx=np.array([v(a) for a in E[:,0]]); a=E[:,0]+(1-E[:,1])*vx+off; b=E[:,0]+(1-E[:,2])*vx+off; n=len(E); R=np.arange(n)
    def B(z): i=np.floor(z).astype(int); w=z-i; return sp.csr_matrix((np.r_[1-w,w],(np.r_[R,R],np.r_[i,i+1])),(n,M))
    A=B(a)-B(b); I_=sp.identity(n); y=E[:,3]*C
    q=linprog(np.r_[np.zeros(M),np.ones(n)],A_ub=sp.vstack([sp.hstack([A,-I_]),sp.hstack([-A,-I_])]),b_ub=np.r_[y,-y],bounds=[(-20,20)]*M+[(0,None)]*n,method='highs')
    return q.fun/n/C
if __name__=='__main__':
    px=np.arange(0,60); tex=lambda z:.5*np.sin(2*np.pi*z/23.)+.35*np.sin(2*np.pi*z/11.7+1)
    vs=(-30,-12,0,3,6,9,12,15,20,30,45)
    def table(name,Lraw): E=simulate(Lraw,px); print(name,'events/px %.1f'%(len(E)/len(px)),' '.join(f"v={v}:{best(E,lambda _:v):.3f}" for v in vs),flush=True); return E
    print('3. 1-D, min over images, loss/C (true v = 12)'); table('  texture        ',lambda x,t:tex(x-12*t))
    table('  ramp           ',lambda x,t:.05*(x-12*t)); 
    fl=lambda n,A:(lambda t:A*np.sin(2*np.pi*n*t))
    for n,A in ((10,.15),(3,.3)): table(f'  texture+flicker n={n} A={A}',lambda x,t:tex(x-12*t)+fl(n,A)(t))
    print('4. static scene (true v = 0) under a lamp')
    for n in (10,3):
        E=table(f'  lamp n={n}',lambda x,t:fl(n,.15)(t)+0*t)
        for V in (20.,30.,60.):
            wl=V/n; rr=[best(E,lambda x:V*np.sign(np.sin(2*np.pi*(x/wl+q))+1e-9)) for q in (0,.125,.25,.375)]; print(f"     zigzag flow +-{V:.0f}, period {wl:.1f} px: {min(rr):.3f}")
        u,c=np.unique(E[:,0],return_counts=True); x0=u[c.argmax()]
        print('     isolated pixel: ',' '.join(f"v={V}:{best(E[E[:,0]==x0],lambda _:V):.3f}" for V in (0,10,20,30,60)),flush=True)
    print('5. rigid wrong flow v=30, n=10 lamp, true v=0: effect of the width of the lit area')
    for w in (30,60,120,240):
        M=w+170; E=simulate(lambda x,t:fl(10,.15)(t),np.arange(w)); print(f"     width {w}: v=30 {best(E,lambda _:30.):.3f}  v=12 {best(E,lambda _:12.):.3f}  zigzag +-30 {best(E,lambda x:30*np.sign(np.sin(2*np.pi*(x/3+.125))+1e-9)):.3f}",flush=True)
