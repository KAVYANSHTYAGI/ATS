"""Chain rule, MI identity, margin inequality and tie examples on a 1-D torus (FFT, exact up to grid)."""
import numpy as np
N=512; L=100.; dx=L/N; x=np.arange(N)*dx; k=np.fft.fftfreq(N,dx)*2*np.pi; NT=120; t=(np.arange(NT)+.5)/NT
F=lambda z:np.fft.fft(z,axis=-1); I=lambda z:np.fft.ifft(z,axis=-1).real
rng=np.random.default_rng(1)
def smooth(): 
    z=rng.normal(size=N); z=I(F(z)*np.exp(-k*k*4)); return z/z.std()
def score(P,u,h):            # P: (NT,2,N) sub-densities; wrong speed u (static truth); returns S_marked, S_unmarked, E KL_Bern pieces
    g=np.exp(-k*k*h*h/2); A=(F(P)*np.exp(1j*k*u*t[:,None,None])).mean(0)
    Q=np.maximum(I(A[None]*np.exp(-1j*k*u*t[:,None,None])*g),1e-300); Ph=np.maximum(I(F(P)*g),1e-300)
    q,p=Q.sum(1),Ph.sum(1); SM=(Ph*np.log(Q)).sum((1,2)).mean()*dx; S=(p*np.log(q)).sum(1).mean()*dx
    e,z=Ph/p[:,None],Q/q[:,None]; J=(Ph*np.log(e/z)).sum((1,2)).mean()*dx; Hm=-(Ph*np.log(e)).sum((1,2)).mean()*dx
    return SM,S,J,Hm
if __name__=='__main__':
    for name,mod in (('polarity stationary',0),('polarity alternating n=5',5)):
        f=np.exp(smooth()*.5); f/=f.sum()*dx; eta=1/(1+np.exp(1.5*smooth()))
        e=np.stack([eta+(np.minimum(eta,1-eta)*np.sin(2*np.pi*mod*ti) if mod else 0*eta) for ti in t])
        P=np.stack([f*e,f*(1-e)],1)
        print(name)
        r0=score(P,0,1.)
        for u in (0,2,5,20):
            r=score(P,u,1.); print(f"  u={u:3d} chain-rule residual {r[0]-(r[1]-r[2]-r[3]):+.1e} | margin unmarked {r0[1]-r[1]:.4f} marked {r0[0]-r[0]:.4f} | KL_mark at theta {r[2]:.4f}")
    f=np.ones(N)/L; eta=.5+.4*np.sin(2*np.pi*3*x/L); P=np.stack([np.stack([f*eta,f*(1-eta)])]*NT)
    r0=score(P,0,1.); r=score(P,4,1.); print('uniform density, varying polarity share: margin unmarked %.2e, marked %.4f'%(r0[1]-r[1],r0[0]-r[0]))
