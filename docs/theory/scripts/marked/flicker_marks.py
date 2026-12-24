"""(a) polarity wave: exact gain against a^2 sinc^2(n-u/l)/4; (b) K2 for marks: antiphase lamps, marked and unmarked, bound."""
import numpy as np
from identity import *
print('--- (a) travelling polarity wave, uniform total density')
l=25.; h=.5; at=np.exp(-2*np.pi**2*h*h/l/l)
for a in (.3,1.):
  for n in (1,3,10):
    e=.5*(1+a*np.sin(2*np.pi*(x/l-n*t[:,None]))); P=np.stack([e,1-e],1)/L; r0=score(P,0,h)
    row=[]
    for u in (2.,5.,n*l*.98,n*l):
        r=score(P,u,h); row.append(f"u={u:.0f}: {r[0]-r0[0]:.5f} vs {(a*at)**2/4*np.sinc(n-u/l)**2:.5f}")
    print(f"a={a} n={n}",' ; '.join(row),' unmarked gain',f"{score(P,n*l,h)[1]-r0[1]:.1e}")
print('1-log2 =',1-np.log(2))
print('--- (b) steady textured edges + lamp area with ON/OFF antiphase bursts, phase lag across scene, 60% lamp events')
rng=np.random.default_rng(3); NT=1500; t=(np.arange(NT)+.5)/NT
import identity; identity.t=t
def bumps(m,w): return sum(rng.random()*np.exp(-(((x-c+L/2)%L)-L/2)**2/2/w/w) for c in rng.uniform(0,L,m))
mp,mm,f=bumps(8,1.),bumps(8,1.),bumps(5,6.); tot=(mp+mm).sum()*dx; mp,mm=.4*mp/tot,.4*mm/tot; f=.6*f/f.sum()/dx
def make(n,ph,lag):
    q=(n*t+ph)[:,None]-lag*x/L; w=lambda s:np.exp(-(((q+s)%1)-.5)**2/2/.08**2); A,B=w(0),w(.5)
    A/=A.mean(0);B/=B.mean(0); return np.stack([mp+f*A/2,mm+f*B/2],1)
us=np.r_[np.linspace(-1,1,81),2.,3.,5.,-3.]
for lag in (0.,1.):
  for n in (1,2,5,10):
    best=[[-9,0],[-9,0]]; viol=0; k5=[]
    for ph in (0,.25,.5,.75):
        R=make(n,ph,lag); rate=R.sum((1,2))*dx; pi=rate/rate.mean(); P=R/rate[:,None,None]; g=np.exp(-k*k*h*h/2)
        Ph=np.maximum(I(F(P)*g),1e-14); pb=(pi[:,None,None]*P).mean(0); res=[]
        for u in np.r_[0.,us]:
            Q=np.maximum(I((pi[:,None,None]*F(P)*np.exp(1j*k*u*t[:,None,None])).mean(0)[None]*np.exp(-1j*k*u*t[:,None,None])*g),1e-14)
            res.append((Q,))
            S=[(pi[:,None,None]*Ph*np.log(Q)).sum((1,2)).mean()*dx,(pi[:,None]*Ph.sum(1)*np.log(Q.sum(1))).sum(1).mean()*dx]
            if u==0 and len(res)==1: S0=S; Q0=Q; J=(pi*((Ph*np.log(Ph/Q0)).sum((1,2))-(Ph.sum(1)*np.log(Ph.sum(1)/Q0.sum(1))).sum(1))*dx).mean()
            else:
                for z in (0,1):
                    if S[z]-S0[z]>best[z][0]: best[z]=[S[z]-S0[z],u]
                if u in (.5,5.,1.):
                    lg=np.log(Q/Q0); D=-(pi*((Q0*lg).sum((1,2))*dx)).mean(); G=I(F(lg)*g); tv=np.abs(np.diff(G,axis=0)).sum(0); b=2/n*(pb*tv).sum()*dx-D
                    viol+=S[0]-S0[0]>b+1e-6; 
                    if ph==0 and u in(1.,5.): k5.append(f"u={u:.0f} margin M {S0[0]-S[0]:.4f} U {S0[1]-S[1]:.4f}")
    print(f"lag {lag} n={n:2d} | marked best u {best[0][1]:+.3f} gain {best[0][0]:.1e} | unmarked {best[1][1]:+.3f} {best[1][0]:.1e} | mark price at truth {J:.3f} | {k5} | bound violations {viol}",flush=True)
