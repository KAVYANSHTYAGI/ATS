"""Polarity flip at mid window: gain of the half-period jump, curvature ratio, and phi^2/8 price of a turn."""
import numpy as np
from identity import *
h=1.; Hb=lambda a:-(a*np.log(a)+(1-a)*np.log(1-a)); d=10.
g=lambda c:np.exp(-(((x-c+L/2)%L)-L/2)**2/2/.5**2); nz=lambda z:z/z.sum()/dx
gh=np.exp(-k*k*h*h/2)
def S(P,sh):                       # sources at s land at x + sh(s)-sh(t) correction; sh: displacement error in label space
    Q=np.maximum(I((F(P)*np.exp(-1j*k*sh[:,None,None])).mean(0)[None]*np.exp(1j*k*sh[:,None,None])*gh),1e-300); return (np.maximum(I(F(P)*gh),0)*np.log(Q)).sum((1,2)).mean()*dx
for alpha in (.5,.25):
    before=(t<alpha)[:,None]
    for name,on,off in (('one bar',nz(g(40)),nz(g(50))),('grating',nz(sum(g(20*j) for j in range(5))),nz(sum(g(20*j+10) for j in range(5))))):
        Pm=.5*np.stack([np.where(before,on,off),np.where(before,off,on)],1); Pu=(Pm.sum(1,keepdims=True))
        jump=np.where(t<alpha,0.,d); z=np.zeros(NT)
        c=lambda P,u:(S(P,z)-S(P,u*t))/u**2
        print(f"alpha {alpha} {name}: marked gain of jump {S(Pm,jump)-S(Pm,z):.4f} (H_b={Hb(alpha):.4f}, half {Hb(alpha)/2:.4f}); unmarked {S(Pu,jump)-S(Pu,z):.4f}; curvature marked/unmarked {c(Pm,.3)/c(Pu,.3):.3f} vs {alpha**3+(1-alpha)**3:.3f}")
psi=(np.arange(400000)+.5)/400000*2*np.pi
for deg in (5,10,30,90,180):
    f=np.radians(deg); r0,r1=np.cos(psi),np.cos(psi-f); a,b=np.abs(r0),np.abs(r1); fl=r0*r1<0; q=np.clip(a/(a+b),1e-15,1-1e-15)
    Z=((a+b)/2).mean(); mark=((a+b)/2*fl*Hb(q)).mean()/Z; rate=((a+b)/2*(np.log(2)-Hb(q))).mean()/Z
    print(f"turn {deg} deg at mid-window, isotropic edges: polarity price {mark:.4f} (phi^2/8={f*f/8:.4f}), rate-change price (both scores) {rate:.4f}")
