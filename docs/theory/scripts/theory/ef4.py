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
        P=blur(lam(x,t)*((x>=MG)&(x<=L-MG)),h);mass+=q.sum()*dx/nt/N;S+=(P*np.log(q+1e-12)).sum()*dx/nt/N
    return mass,S

MG=6.;vs=15.;lam=lambda z,s:m(z-vs*s)*om(z)
def go(L_,h,mode,vv):
    return vv[int(np.argmax([run(lambda X,t,s,v=v:X-v*(t-s),lambda t,s:1.,lam,mode,h)[1] for v in vv]))]
print('seeds: argmax v (truth 15) L=60')
for seed in range(4):
    rng=np.random.default_rng(seed);c=np.arange(-60,130,6.)+rng.uniform(-2,2,32);a=rng.uniform(.2,2,32)
    mm_=np.concatenate([.05+(a[:,None]*g(q[None]-c[:,None],.7)).sum(0) for q in np.array_split(yy_,20)])
    for h in (1.,2.,4.): print(seed,h,{md:float(go(L,h,md,np.arange(0,31,1.))) for md in ('none','anchor-count','source-count','source-time')},flush=True)
