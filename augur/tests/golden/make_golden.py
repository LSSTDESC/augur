"""Regenerate the fixtures that ``test_golden.py`` compares against.

    AUGUR_DIR=/path/to/augur python augur/tests/golden/make_golden.py [case ...]

Rerun only when a change is meant to alter the outputs, and say why in the commit.
"""
import os
import sys
import tempfile

import numpy as np

from augur.tests.test_golden import CASES, GOLDEN_DIR, run_case

if __name__ == '__main__':
    for tag in sys.argv[1:] or CASES:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = run_case(tag, tmpdir)
        np.savez(os.path.join(GOLDEN_DIR, f'{tag}.npz'), **out)
        print(tag, {key: val.shape for key, val in out.items()})
