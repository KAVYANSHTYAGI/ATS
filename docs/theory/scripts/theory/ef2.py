import numpy as np
g=lambda z,s:np.exp(-z*z/2/s/s)/np.sqrt(2*np.pi)/s
L=60.;dx=.05;x=np.arange(-20,80,dx)+dx/2;nt=30;ts=(np.arange(nt)+.5)/nt
rng=np.random.default_rng(3);c=np.arange(-60,130,6.)+rng.uniform(-2,2,32);a=rng.uniform(.2,2,32);a[12:16]*=4
yy_=np.arange(-250,320,.01);mm_=np.concatenate([.05+(a[:,None]*g(q[None]-c[:,None],.7)).sum(0) for q in np.array_split(yy_,20)]);m=lambda y:np.interp(y,yy_,mm_)
om=lambda z:((z>=0)&(z<=L)).astype(float)
def blur(f,h):
    if h==0:return f
    n=int(6*h/dx);k=g(np.arange(-n,n+1)*dx,h);k/=k.sum();return np.convolve(f,k,'same')
def run(back,jac,lam,mode,h):
    # back(x,t,s)=T_{t->s}x ; returns (mass, score) of joint density estimate
    n=np.array([lam(x,s).sum()*dx for s in ts]);N=n.mean();S=mass=0;P0=0
    for i,t in enumerate(ts):
        A=np.zeros_like(x);e=np.zeros_like(x)
        for j,s in enumerate(ts):
            z=back(x,t,s);A+=lam(z,s)*jac(t,s)/nt;e+=(n[j] if 'count' in mode else 1)*om(z)/nt
        if mode=='none': q=blur(A,h)/N*n[i]
        elif 'anchor' in mode: q=blur(A,h)/np.maximum(e,1e-3)*(n[i] if 'count' in mode else 1)
        else: q=blur(A*om(x)/np.maximum(e,1e-9)*(n[i] if 'count' in mode else 1),h)   # source side: weight 1/e along label, drop outside at t
        P=blur(lam(x,t)*om(x),h);mass+=q.sum()*dx/nt/N;S+=(P*np.log(q+1e-12)).sum()*dx/nt/N
    return mass,S
vs=15.;lam=lambda z,s:m(z-vs*s)*om(z)
for h in (0,1.,3.):
  for mode in ('none','anchor-count','anchor-time','source-count','source-time'):
    r=[run(lambda X,t,s,v=v:X-v*(t-s),lambda t,s:1.,lam,mode,h) for v in np.arange(12,18.1,.5)]
    z=[run(lambda X,t,s,w=w:(X-30)*np.exp(-w*(t-s))+30-vs*(t-s),lambda t,s,w=w:np.exp(-w*(t-s)),lam,mode,h) for w in (-1.,-.3,.3,1.)]
    print('h',h,mode,'argmax v',12+.5*np.argmax([q[1] for q in r]),'mass range transl [%.3f %.3f]'%(min(q[0] for q in r),max(q[0] for q in r)),'zooms mass',[round(q[0],3) for q in z],'S-S*',[round(q[1]-r[6][1],3) for q in z])
print('--- detached exposure: d/dv of E log A at truth vs d/dv E log e (nats per px/window), uniform-time, h=0')
def parts(v):
    a1=b1=N=0
    for t in ts:
        A=sum(lam(x-v*(t-s),s) for s in ts)/nt;e=sum(om(x-v*(t-s)) for s in ts)/nt;P=lam(x,t)
        a1+=(P*np.log(A+1e-300)*(P>0)).sum();b1+=(P*np.log(e+1e-300)*(P>0)).sum();N+=P.sum()
    return a1/N,b1/N
p,q=parts(vs+.5),parts(vs-.5);print('d ElogA %.5f  d Elog e %.5f  1/(3L)=%.5f'%(p[0]-q[0],p[1]-q[1],1/3/L))
print('--- E: hot pixels, eps=.01/L');xx=np.arange(0,400,.1);h=1.;eps=.01/400
def gm(cs,s):return np.mean([g(xx-c,s) for c in cs],0)
sc=rng.uniform(60,300,25);hot=rng.uniform(40,360,3);v=30.;s=np.sqrt(h*h+.5**2);T=(np.arange(40)+.5)/40
for b in (.01,.05,.1,.3):
    K=0;D=0;Z=0
    for t in T[::4]:
        P=(1-b)*gm(sc+v*t,s)+b*gm(hot,h);Q=(1-b)*gm(sc+v*t,s)+b*np.mean([gm(hot+v*(t-u),h) for u in T],0);Q0=(1-b)*np.mean([gm(sc+v*u,s) for u in T],0)+b*gm(hot,h)
        K+=(P*np.log(P/Q)).sum()*.1/10;D+=(P*np.log((P+eps)/(Q+eps))).sum()*.1/10;Z+=(P*np.log((P+eps)/(Q0+eps))).sum()*.1/10
    print('beta',b,'excess at truth KL %.4f floored %.4f'%(K,D),'universal bound %.4f'%(b*(1+np.log(1+b/(np.sqrt(2*np.pi)*h*eps)))),'smear approx b*log(v/(h*4.13)) %.4f'%(b*np.log(v/4.13)),'zero-motion %.4f'%Z)
print('--- nonstationary: activity drifts, truth static, theta follows drift');K=0
P=[g(xx-200-20*t,10) for t in T];Q=np.mean(P,0);print('S(theta)-S(truth)=I(t;Y)=',np.mean([(p*np.log(p/Q)).sum()*.1 for p in P if True]))
