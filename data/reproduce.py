"""Rebuild the portfolio data. Only use trusted local thesis notebooks."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.fft import dst
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize_scalar
from scipy.special import entr

root = Path(sys.argv[1])
out = Path(sys.argv[2])
if not __debug__:
    raise SystemExit("Run without -O to enable numerical checks")
if not (root / "mps_page_curve_tutorial.ipynb").is_file():
    raise SystemExit("The six-site benchmark needs the MPS notebook from calculations.zip")
out.mkdir(exist_ok=True, parents=True)

def notebook(name, indices):
    cells = json.loads((root / (name + '.ipynb')).read_text())['cells']
    scope = {}
    for i in indices:
        exec(compile(''.join(cells[i]['source']), f'{name} cell {i}', 'exec'), scope)
    return scope

f = notebook('fermionic_entanglement', [1,2,4])
Sim = f['PageCurveSimulation']
rlm = f['AnalyticalPageCurve'].analytical_von_neumann_entropy

def modes(m, tau):
    p = np.exp(-tau*np.sin(np.pi*np.arange(1,m+1)/(m+1))**2)
    return (entr(p)+entr(1-p)).mean()

for fn in [rlm, lambda t: modes(50,t)]:
    peak = minimize_scalar(lambda t: -fn(t), bounds=(0,5), method='bounded')
    print('tau, S/M:', peak.x, -peak.fun)
    assert abs(modes(100000,peak.x)-rlm(peak.x)) < 1e-5

def series(m,n,g,bath,times):
    # Same hopping matrix as PageCurveSimulation, using only its three diagonals.
    bonds = np.r_[np.full(m-1,-1.), -g, np.full(n-1,-float(bath))]
    e,v = eigh_tridiagonal(np.zeros(m+n), bonds, lapack_driver='stemr')
    top = v[:m].astype(complex)
    del v
    sim = Sim(m,n,g,1.,bath)
    # The real symmetric sine transform diagonalises the isolated open chain.
    sine = dst(np.eye(m), type=1, norm='ortho')
    for t in times:
        # The initially occupied orbitals are exactly the first m columns.
        block = (top * np.exp(-1j*t*e)) @ top.T
        c = block @ block.conj().T
        if n <= 500 and t in times[[0,len(times)//4,-1]]:
            dense = sim.evolve_correlation_matrix(t)[:m,:m]
            np.testing.assert_allclose(c,dense,atol=1e-10,rtol=0)
        vals = np.linalg.eigvalsh(c)
        assert vals.min() > -1e-9 and vals.max() < 1+1e-9
        tau = 4*g*g*t/((m+1)*bath)
        s = sim.von_neumann_entropy(c)/m
        rem = sim.particle_number(c)/m
        # Independent check using singular values of the occupied block.
        p = np.clip(np.linalg.svd(block,compute_uv=False)**2,0,1)
        assert abs(s-(entr(p)+entr(1-p)).mean()) < 1e-9
        diag = np.clip(np.diag(sine @ c @ sine.T).real,0,1)
        sd = (entr(diag)+entr(1-diag)).mean()
        assert sd >= s-1e-10
        rates = np.sin(np.pi*np.arange(1,m+1)/(m+1))**2
        match = brentq(lambda u: np.mean(np.exp(-u*rates))-rem,0,1e5) if rem<1-1e-12 else 0
        yield [m,n,g,bath,t,tau,s,rem,modes(m,tau),sd,modes(m,match)]

with (out/'curves.csv').open('w',newline='') as file:
    writer = csv.writer(file)
    header = 'M N g bath t tau entropy remaining modes diagonal matched'.split()
    writer.writerow(header)
    for m,n,g,bath,times in [
        *((50,500,g,5,np.linspace(0,100,100)) for g in [.4,.55,.65,.8]),
        *((m,10000,.5,4,np.linspace(0,20*m,200)) for m in [20,30,50,70])
    ]:
        rows=list(series(m,n,g,bath,times))
        print('sample maximum:', max(rows,key=lambda row:row[6]))
        writer.writerows([[round(float(x),10) for x in row] for row in rows])

# Figure 6 and additional controlled comparisons, kept separate from Figs 4 and 5.
for name, configs in [
    ("bath", [(50,n,.65,1,np.linspace(0,350,175)) for n in [75,100,200,300,10000]]),
    ("controls", [(50,n,g,5,np.array([.06,.12,.18,.24])*255/(4*g*g))
                   for n in [500,1000] for g in [.4,.55,.65,.8]]),
    ("grid", [(50,1000,.5,4,np.linspace(0,51,205))])]:
    with (out/(name+'.csv')).open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(header)
        for args in configs:
            rows=list(series(*args))
            print(name,args[:4],min(rows,key=lambda r:r[6]-r[8]))
            writer.writerows([[round(float(x),10) for x in row] for row in rows])

a = notebook('mps_page_curve_tutorial',[1,5,7,9,11,13,15,16,18,19,21,22])
exact,tebd,ref = a['svn_ed'],a['svn_mps1'],a['peschel_1']['S_vN']
assert max(abs(exact-ref)) < 1e-10 and max(abs(tebd-ref)) < .01
np.testing.assert_allclose(a['m_mps1'], a['m_ed'], rtol=0, atol=1e-3)
np.savetxt(out/'benchmark.csv',np.c_[a['times1'],exact,ref,tebd],delimiter=',',header='t,exact,correlation,tebd',comments='',fmt='%.12g')
