"""Compare the documented reproduction against the numerical reference."""
from pathlib import Path
import numpy as np

for name in ['curves','bath','grid','controls','bandwidth','benchmark']:
    filename = name + '.csv'
    def read(folder):
        return np.loadtxt(Path(folder)/filename, delimiter=',', skiprows=1)
    np.testing.assert_allclose(read('results'), read('reference'),rtol=0,atol=1e-8)
    print(filename, 'passed')
