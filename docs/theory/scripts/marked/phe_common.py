"""Flux theorem: with one common flicker phase and threshold offset, no translation profits, whatever the image; with a random offset per pixel some fitting of timing noise remains."""
import numpy as np, phe_lp as q
C=q.C
def E_common(w,n=10,A=.25,jit=0.):
    t=np.linspace(0,1,4001); out=[]
    for x in range(w):
        o=0.+jit*(q.r.random()-.5)*C; ref=o; e=[]
        for tt,z in zip(t,A*np.sin(2*np.pi*n*t)):
            while z-ref>=C: ref+=C; e.append((tt,1.))
            while ref-z>=C: ref-=C; e.append((tt,-1.))
        out+=[(x,e[i][0],e[i-1][0],e[i][1]) for i in range(1,len(e))]
    return np.array(out)
for jit in (0.,.25,1.):
    for w in (40,120):
        q.M=w+170; E=E_common(w,jit=jit); print('offset spread',jit,'width',w,'ev/px %.1f'%(len(E)/w),' '.join(f"v={v}:{q.best(E,lambda _:float(v)):.3f}" for v in (12,17,30,41)),'zigzag30: %.3f'%q.best(E,lambda x:30*np.sign(np.sin(2*np.pi*(x/3+.125))+1e-9)),flush=True)
