"""When ATS is NOT robust: flicker pattern fixed on the sensor (threshold mismatch) with share beta; scene events move at 30 px/window. 1-D population."""
import numpy as np
dx=.5;x=np.arange(-80,300,dx);h=1.;rng=np.random.default_rng(1);k=np.fft.rfftfreq(len(x),dx)*2*np.pi
F=np.fft.rfft;I=lambda z:np.fft.irfft(z,len(x)); g=np.exp(-k*k*h*h/2)
b=lambda c,w,a:(lambda y:y/(y.sum()*dx))(sum(ai*np.exp(-(x-ci)**2/2/w**2) for ci,ai in zip(c,a)))
m=b(rng.uniform(30,190,12),2,rng.random(12)); n=200;t=(np.arange(n)+.5)/n;v=30.
smooth=((x>30)&(x<190)).astype(float)
for nu2 in (0,.05,.3,1.):
    s=smooth*np.clip(1+np.sqrt(nu2)*rng.standard_normal(len(x)//2+1).repeat(2)[:len(x)],0,None); s/=s.sum()*dx   # 1-px pixel gains
    row=[]
    for beta in (.1,.3,.5,.8):
        P=np.maximum(I(((1-beta)*F(m)*np.exp(-1j*np.outer(t,k)*v)+beta*F(s))*g),1e-11); best=[]
        us=np.arange(-10,41,1.)
        for u in us:
            c=((1-beta)*F(m)*np.exp(-1j*np.outer(t,k)*(v-u))+beta*F(s)*np.exp(1j*np.outer(t,k)*u)).mean(0)
            Q=np.maximum(I(c*np.exp(-1j*np.outer(t,k)*u)*g),1e-11); best.append((P*np.log(Q)).sum(1).mean()*dx)
        best=np.array(best); row.append(f"beta={beta}: u*={us[best.argmax()]:.0f} S(0)-S(30)={best[10]-best[40]:+.3f}")
    print('pixel gain variance',nu2,'|',' | '.join(row))
