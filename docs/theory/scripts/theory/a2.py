import numpy as np
r=np.random.default_rng(1)
print('one isotropic 2-D blob s0=1,h=1: sources contracted to lam*x; argmax_lam E log mean K (n sources)')
for n in (1,3,10,30,100,1000):
    R=max(400000//n,3000);X=r.standard_normal((R,n,2));xa=np.sqrt(2)*r.standard_normal((R,2));L=np.linspace(0,1.1,23);m=[]
    for l in L:
        u=-((xa[:,None]-l*X)**2).sum(-1)/2;k=u.max(1);m.append(np.mean(k+np.log(np.exp(u-k[:,None]).mean(1))))
    print(n,'lam*',L[np.argmax(m)].round(2),'gain %.4f'%(max(m)-m[20]))
k,A,a=.5,3.,.7;n=2000000;y=((np.arange(n)+.5)/n-.5)*2*np.pi/k
yy=(2*np.arctan2(np.sin(k*y/2)*np.exp(-k*A*a),np.cos(k*y/2)))/k;q=np.tanh(k*A*a/2)
print('Fourier coeffs of pushed uniform:',[np.cos(j*k*yy).mean().round(5) for j in (1,2,3)],[round(q**j,5) for j in (1,2,3)])
