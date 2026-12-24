"""Long-wave limit: lam->inf, k->0, s=lam k^2 fixed. Exact for linear trajectories p+t c(p), c=-(kA/k) sin(kp)."""
from common import *
import sys
KAP=float(sys.argv[1]) if len(sys.argv)>1 else 2.0
from math import erf
def Efold(mu,sg):
    z=mu/sg/math.sqrt(2); e=torch.erf(z)
    return sg*math.sqrt(2/math.pi)*torch.exp(-z*z)+mu*e
n=4000; ph=(torch.arange(n,dtype=torch.float64)+.5)/n*2*math.pi
def mom(r):
    t=(torch.arange(20000,dtype=torch.float64)+.5)/20000; w=1-(t-r).abs()
    return [float(x.mean()) for x in (w,w*t,w*w,w*w*t)]
def F(s,a,r,two=False):
    """G/sqrt(lam); 1-D herding (x only), a=kA<1; returns wrong, truth"""
    M0,M1,N0,N1=mom(r); cp=-a*torch.cos(ph); cpp=a*torch.sin(ph)      # derivatives wrt phase
    J=1+r*cp
    rho=(M0+M1*cp)/J; v=KAP*(N0+N1*cp)/J
    drho=((M1*J-(M0+M1*cp)*r)/J**2)*cpp/J        # d rho / d(phase y)
    mu=8*math.sqrt(s)*drho; sg=v.sqrt()
    if two: raise NotImplementedError
    g=((Efold(mu,sg)+sg*math.sqrt(2/math.pi))*J).mean()
    return float(g),2*math.sqrt(2*KAP*N0/math.pi)
def loss(s,a):
    w=[F(s,a,r) for r in RS]; return np.mean([1/x[0] for x in w])/np.mean([1/x[1] for x in w])
if __name__=='__main__':
    # small amplitude threshold with averaging over t_ref: numerically and by formula
    r=(np.arange(2000)+.5)/2000
    m2_=m2(r); q_=q1(r)**2; Q_=np.array([q2(x) for x in r])**2
    # relative gain of G per <c'^2>: 1-D herding: 16 s q^2/(kap m2) - q2^2/(8 m2^2);  E[1/G] weights 1/sqrt(m2)
    a_=np.sum(16*q_/(KAP*m2_)/np.sqrt(m2_)); b_=np.sum(Q_/(8*m2_**2)/np.sqrt(m2_))
    print('s_c formula (2D-isotropic or 1D same)=',b_/a_,' coefficients per <c\'^2>: alpha',a_/np.sum(1/np.sqrt(m2_)),'beta',b_/np.sum(1/np.sqrt(m2_)))
    for a in [.1,.3,.5,.7,.9,.99]:
        lo,hi=1e-5,1.
        for _ in range(50):
            mid=math.sqrt(lo*hi)
            if loss(mid,a)<1: hi=mid
            else: lo=mid
        print('kA',a,'s_c',hi,'lam_c at l=48,64,96,128:',[round(hi*(l/2/math.pi)**2,2) for l in (48,64,96,128)],'loss ratio at s=.01,.03,.1,.3,1,10:',[round(loss(s,a),3) for s in (.01,.03,.1,.3,1,10)])
