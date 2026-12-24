"""Fine speed grid, and a direct test of the bound  gain(u) <= -KL(u) + (2/floor(n)) E_pbar TV_t[G_u]"""
from avg1d import *
def full(n,phase,us,beta0=.8,NT=1200,lag=None):
    t=(np.arange(NT)+.5)/NT; ph=(n*t+phase)[:,None]-(0 if lag is None else lag*x/200)
    a=np.exp(-(((ph%1)-.5)/.12)**2)*np.ones((1,len(x))); a=a/a.mean(0)*beta0
    nu=(1-beta0)*m+a*f; rate=nu.sum(1)*dx; pi=rate/rate.mean(); p=nu/rate[:,None]
    k=np.fft.rfftfreq(len(x),dx)*2*np.pi; g=np.exp(-k*k*h*h/2); F=np.fft.rfft(p,axis=1); inv=lambda z:np.fft.irfft(z,len(x)); fl=1e-10
    P=inv(F*g); pbar=(pi[:,None]*p).mean(0); Q0=np.maximum(inv((pi[:,None]*F).mean(0)*g),0)+fl; res=[]
    for u in us:
        s=(pi[:,None]*F*np.exp(1j*np.outer(t,k)*u)).mean(0); Q=np.maximum(inv(s*np.exp(-1j*np.outer(t,k)*u)*g),0)+fl
        L=np.log(Q/Q0); gain=(pi*((P*L).sum(1)*dx)).mean(); kl=-(pi*((Q0*L).sum(1)*dx)).mean()
        Gy=inv(np.fft.rfft(L,axis=1)*g); tv=np.abs(np.diff(Gy,axis=0)).sum(0); b=2/np.floor(max(n,1))*(pbar*tv).sum()*dx-kl
        res.append((gain,kl,b))
    return np.array(res)
print('n | best u, best gain over 4 phases | bound violated? | at u=.5,3: gain, bound')
us=np.r_[np.linspace(-.4,.4,81),.5,1,3,-3]
for lag in (None,1.):
  for n in (1,2,3,5,10,20):
    R=[full(n,p,us,lag=lag) for p in (0,.25,.5,.75)]; G=np.stack([r[:,0] for r in R]); i,j=np.unravel_index(G.argmax(),G.shape)
    print('phase-lagged' if lag else 'common phase',n,f"u={us[j]:+.3f} gain={G.max():.2e}",'violations',int(sum((r[:,0]>r[:,2]+1e-7).sum() for r in R)),'|',' ; '.join(f"{R[0][q,0]:+.4f} {R[0][q,2]:+.4f}" for q in (81,83)),flush=True)
