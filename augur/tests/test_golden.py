"""Golden regression tests.

Each case runs a small deterministic config through `generate` and `Analyze`
(5pt_stencil) and compares the outputs with the arrays stored in
``golden/<case>.npz``: the data vector, the full SACC covariance, the Fisher
matrix, the Fisher matrix with priors and the Fisher bias.

Most other tests check shapes and errors rather than numbers; these are what
tell a pure refactor apart from a change in results. If a change is meant to
alter the outputs, regenerate the fixtures with ``golden/make_golden.py`` and
say why in the commit message.
"""
import os
from copy import deepcopy

import numpy as np
import pyccl
import pytest

from augur.analyze import Analyze
from augur.generate import generate
from augur.utils.config_io import parse_config

GOLDEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'golden')
CASES = {
    '1bin': 'golden_1bin_3x2pt_gaus.yml',
    'srd_reduced': 'golden_srd_reduced_3x2pt.yml',
    'tjpcov': 'golden_tjpcov_3x2pt.yml',
}
# Package versions move the CAMB case by up to 2e-7 (CAMB 1.5.8 -> 1.6.5); the injected
# bugs these tests catch move some output by 1e-2 or more.
RTOL = 1e-5
# needed for ARM vs x86 rounding differences in the CAMB sigma_R integral
SIGMAR_EPSREL = 1e-7


def run_case(tag, tmpdir):
    """Run generate + Analyze on a golden config and return its outputs."""
    config = parse_config(os.path.join(GOLDEN_DIR, CASES[tag]))
    config['fiducial_sacc_path'] = os.path.join(tmpdir, 'fid.sacc')
    pyccl.gsl_params.INTEGRATION_SIGMAR_EPSREL = SIGMAR_EPSREL
    try:
        lk, S, tools, req_params = generate(deepcopy(config), return_all_outputs=True,
                                            write_sacc=True)
        ana = Analyze(deepcopy(config), likelihood=lk, tools=tools,
                      req_params=req_params)
        out = {'data_vector': lk.get_data_vector(), 'covariance': S.covariance.covmat,
               'fisher': ana.get_fisher_matrix(method='5pt_stencil', save_txt=False),
               'fisher_with_priors': ana.Fij_with_gprior,
               'fisher_bias': ana.get_fisher_bias(save_txt=False)}
    finally:
        pyccl.gsl_params.reload()
    return {key: np.asarray(val, dtype=np.float64) for key, val in out.items()}


@pytest.mark.parametrize('tag', CASES)
def test_golden(tag, tmp_path):
    out = run_case(tag, str(tmp_path))
    gold = np.load(os.path.join(GOLDEN_DIR, f'{tag}.npz'))
    assert sorted(out) == sorted(gold.files)
    for key in gold.files:
        np.testing.assert_allclose(out[key], gold[key], rtol=RTOL, atol=0.0,
                                   err_msg=f'[{tag}] {key} drifted')
