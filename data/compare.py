"""Compare the documented reproduction against the numerical reference."""
from pathlib import Path
import numpy as np

for name in ['curves','bath','grid','controls','bandwidth','benchmark']:
    filename = name + '.csv'
    with (Path('results') / filename).open() as actual, (Path('reference') / filename).open() as expected:
        if actual.readline().strip() != expected.readline().strip():
            raise ValueError(f"{filename} has unexpected columns")
        rows = np.loadtxt(actual, delimiter=',', ndmin=2)
        reference = np.loadtxt(expected, delimiter=',', ndmin=2)
    np.testing.assert_allclose(rows, reference, rtol=0, atol=1e-8, equal_nan=False)
    print(filename, 'passed')
