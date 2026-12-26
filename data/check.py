"""Independent diagnostics against the notebook's dense propagator."""
import sys
from pathlib import Path
import json
import numpy as np
from scipy.special import entr
from scipy.integrate import quad
from scipy.optimize import brentq
if not __debug__:
    raise SystemExit("Run without -O to enable numerical checks")
out=Path(sys.argv[2])
cells=json.loads((Path(sys.argv[1])/'fermionic_entanglement.ipynb').read_text())['cells']
for i in [1,2,4]:
    exec(''.join(cells[i]['source']))

def load(name):
    a=np.loadtxt(out/(name+'.csv'),delimiter=',',skiprows=1)
    assert np.isfinite(a).all()
    return a

def verify(row):
    m,n,g,b,t,tau,s,r,a,sd,sm=row
    m=int(m)
    sim=PageCurveSimulation(m,500,g,1,b)
    c=sim.evolve_correlation_matrix(t)[:m,:m]
    k=np.arange(1,m+1)
    u=np.sqrt(2/(m+1))*np.sin(np.pi*np.outer(k,k)/(m+1))
    p=np.clip((u.T @ c @ u).diagonal().real,0,1)
    vals=[sim.von_neumann_entropy(c)/m,sim.particle_number(c)/m,np.mean(entr(p)+entr(1-p))]
    np.testing.assert_allclose(vals,[s,r,sd],rtol=0,atol=1e-8)
    print('Dense check passed',m,g,t,s,a,sd,sm)

curves=load('curves')
assert curves.shape==(1200,11)
size=curves[curves[:,1]==10000]
short=curves[curves[:,1]==500]
for runs in [size.reshape(4,200,11),short.reshape(4,100,11)]:
    for x in runs:
        i=np.argmax(abs(x[:,6]-x[:,8]))
        verify(x[i])
        assert np.all(np.diff(1-x[:,7])>=-1e-8)
        print('max gap at fixed t / fixed emission',max(abs(x[:,6]-x[:,8])),max(abs(x[:,6]-x[:,10])))
    for frac in [.1,.4]:
        if min(1-runs[:,-1,7])>frac:
            v=[float(np.interp(frac,1-x[:,7],x[:,6])) for x in runs]
            print('interpolation',frac,v,'spread',np.ptp(v))
    print('max gap size or coupling',max(np.ptp(runs[:,:,6],axis=0)))
c=load('controls').reshape(2,4,4,11)
np.testing.assert_allclose(c[0,:,:,4:],c[1,:,:,4:],rtol=0,atol=1e-8)
print('matched times residuals',c[0,:,:,6]-c[0,:,:,8])
grid=load('grid')
np.testing.assert_array_equal(grid[:,4], np.arange(205) / 4)
verify(grid[-1])
print('fine grid',grid[np.argmin(grid[:,6]-grid[:,8])])
bath=load('bath').reshape(5,175,11)
for x in bath:
    print('bath',x[0,1],x[:,6].max(),max(abs(x[:,6]-bath[-1,:,6])),x[-1,6])
p=brentq(lambda q: quad(lambda k: np.sin(k)**2*np.exp(-q*np.sin(k)**2)*(-q*np.sin(k)**2-np.log(-np.expm1(-q*np.sin(k)**2))),0,np.pi)[0],.5,2)
print('continuous stationary point',p,AnalyticalPageCurve.analytical_von_neumann_entropy(p))
assert abs(p-1.15584)<1e-5

# Hold the predicted mode decay and physical time fixed as bandwidth varies.
# Early enough that the result is insensitive to doubling the bath.
import csv
with open(out/'bandwidth.csv','w',newline='') as file:
    w=csv.writer(file)
    w.writerow(['N','bath','g','t','entropy','modes','diagonal'])
    for b in (2.,4.,8.):
        g=np.sqrt(b/16)
        t=5000/199
        k=np.arange(1,51)
        u=np.sqrt(2/51)*np.sin(np.pi*np.outer(k,k)/51)
        n=np.exp(-t/204*np.sin(k*np.pi/51)**2)
        a=np.mean(entr(n)+entr(1-n))
        for bath_size in (500,1000):
            sim=PageCurveSimulation(50,bath_size,g,1,b)
            c=sim.evolve_correlation_matrix(t)[:50,:50]
            p=np.clip((u.T @ c @ u).diagonal().real,0,1)
            sd=np.mean(entr(p)+entr(1-p))
            s=sim.von_neumann_entropy(c)/50
            if bath_size==500:
                ref=s
            else:
                assert abs(s-ref)<1e-9
            if b==4:
                assert abs(s-.1486171146)<1e-9
            print('bandwidth',bath_size,b,s,a,sd)
            w.writerow([bath_size,b,g,t,s,a,sd])
