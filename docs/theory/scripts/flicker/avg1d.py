"""1-D population check of the flicker-averaging theorem (ATS). Static truth (comoving frame), steady events m, flicker f, h=1."""
import numpy as np
x=np.arange(-60,260,.5);dx=.5;h=1.
G=lambda s:np.exp(-s*s/(2*h*h))/np.sqrt(2*np.pi*h*h)
def bumps(c,w,a): 
    y=sum(ai*np.exp(-(x-ci)**2/(2*wi**2)) for ci,wi,ai in zip(c,w,a)); return y/(y.sum()*dx)
rng=np.random.default_rng(0)
c=np.linspace(20,180,24); m=bumps(c,[2]*24,rng.random(24)); f=bumps(rng.uniform(20,180,10),[7]*10,rng.random(10))
def run(n,phase=.0,beta0=.8,us=np.linspace(-6,6,121),wave='burst',NT=600):
    t=(np.arange(NT)+.5)/NT
    a=np.exp(-((((n*t+phase)%1)-.5)/.12)**2) if wave=='burst' else 1+np.sin(2*np.pi*(n*t+phase))
    a=a/a.mean()*beta0; rate=(1-beta0)+a; pi=rate/rate.mean(); beta=a/rate      # rates (events), time density, share
    F=np.fft.rfft; k=np.fft.rfftfreq(len(x),dx)*2*np.pi; Fm,Ff=F(m),F(f); g=np.exp(-k*k*h*h/2); inv=lambda z:np.fft.irfft(z,len(x))
    P=np.maximum(inv(((1-beta)[:,None]*Fm+beta[:,None]*Ff)*g),1e-12)
    out=[]
    for u in us:                       # zoom-free wrong speed u: source at s lands at x+u(t-s)
        pw=lambda q:(pi*q*np.exp(1j*k[:,None]*u*t)).mean(1)
        A,B=pw(1-beta),pw(beta); sh=np.exp(-1j*np.outer(t,k)*u)
        Q=np.maximum(inv((A*Fm+B*Ff)*g*sh),1e-12)
        out.append((pi*((P*np.log(Q)).sum(1)*dx)).mean())
    out=np.array(out); i0=len(us)//2; Q0=P*0+(pi[:,None]*P).mean(0); Gam=(pi*((P*np.log(P/Q0)).sum(1)*dx)).mean()
    j=out.argmax(); return us[j],out[j]-out[i0],Gam
if __name__=='__main__':
    print('beta .8, cycles n: best wrong speed (px/window), gain over truth (nats), Gamma=KL price at truth')
    for wave in ('burst','sin'):
        for n in (.5,1,1.5,2,3,5,10,10.5,20):
            R=[run(n,p,wave=wave) for p in (0,.25,.5,.75)]; r=max(R,key=lambda z:z[1]); print(wave,n,'worst phase: u*=%.2f gain=%.5f Gamma=%.4f'%r,flush=True)
