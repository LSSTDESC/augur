"""Super-sample covariance of the galaxy C_ell (cov_options.ssc)."""
import copy
import os
import warnings

import healpy as hp
import numpy as np
import pyccl as ccl
import pytest
import sacc

pytest.importorskip('pymaster')

from tjpcov.covariance_fourier_ssc import FourierSSCHaloModel  # noqa: E402
from tjpcov.covariance_fourier_ssc_fsky import FourierSSCHaloModelFsky  # noqa: E402

from augur.generate import generate  # noqa: E402
from augur.generate_utils import namaster as nm  # noqa: E402
from augur.tests.test_namaster_windows import _config  # noqa: E402
from augur.utils.cov_utils import TJPCovSSC  # noqa: E402

NSIDE = 16
NBAND = 4


def _cap(theta_max_deg):
    theta, _ = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    return (np.degrees(theta) < theta_max_deg).astype(float)


def _sacc():
    S = sacc.Sacc()
    z = np.linspace(0.01, 2.0, 100)
    S.add_tracer('NZ', 'src0', z, np.exp(-0.5 * ((z - 1.0) / 0.2) ** 2), quantity='galaxy_shear')
    S.add_tracer('NZ', 'lens0', z, np.exp(-0.5 * ((z - 0.5) / 0.1) ** 2),
                 quantity='galaxy_density')
    ells = np.geomspace(20, 400, NBAND)
    for dtype, t1, t2 in [('galaxy_shear_cl_ee', 'src0', 'src0'),
                          ('galaxy_shear_cl_bb', 'src0', 'src0'),
                          ('galaxy_shearDensity_cl_e', 'src0', 'lens0'),
                          ('galaxy_density_cl', 'lens0', 'lens0')]:
        S.add_ell_cl(dtype, t1, t2, ells, np.zeros(NBAND))
    return S


def _tjpcov_config(S, **extra):
    cosmo = ccl.Cosmology(Omega_c=0.25, Omega_b=0.05, h=0.7, n_s=0.96, sigma8=0.81,
                          transfer_function='eisenstein_hu', matter_power_spectrum='halofit')
    tj = {'sacc_file': S, 'cosmo': cosmo, 'IA': None, 'bias_lens0': 1.5}
    tj.update(extra)
    return {'tjpcov': tj}


def _pairs(S):
    combs = S.get_tracer_combinations()
    return [(combs[i], combs[j]) for i in range(len(combs)) for j in range(i, len(combs))]


@pytest.fixture
def namaster(tmp_path):
    path = tmp_path / 'wide.fits'
    hp.write_map(str(path), _cap(100), dtype=np.float64)
    return nm.load_namaster({'surveys': {
        'footprint': {'masks': {'wide': {'file': str(path)}}, 'namaster': {}},
        'sources': {'mask': 'wide'}, 'lenses': {'mask': 'wide'}}})


def test_masks_match_upstream_tjpcov(tmp_path, namaster):
    S = _sacc()
    ref = FourierSSCHaloModel(_tjpcov_config(
        S, mask_names={'src0': 'wide', 'lens0': 'wide'}, outdir=str(tmp_path / 'ref'),
        mask_file={'src0': _cap(100), 'lens0': _cap(100)}))
    calc = TJPCovSSC(_tjpcov_config(S, outdir=str(tmp_path / 'mine')), namaster)
    calc.precompute(_pairs(S))
    assert len(calc._mask_wl) == 1  # one mask: one power spectrum for every block
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for comb1, comb2 in _pairs(S):
            mine = calc.get_covariance_block_for_sacc(comb1, comb2)
            theirs = ref.get_covariance_block_for_sacc(comb1, comb2)
            assert mine.shape == theirs.shape
            assert np.allclose(mine, theirs, rtol=1e-12, atol=0), (comb1, comb2)
        shear = calc.get_covariance_block_for_sacc(('src0', 'src0'), ('src0', 'src0'))
    # EE and BB of src0 x src0 are both stored; only EE-EE has super-sample covariance.
    assert shear.shape == (2 * NBAND, 2 * NBAND)
    assert np.all(shear[:NBAND, :NBAND] > 0)
    assert not np.any(shear[NBAND:]) and not np.any(shear[:, NBAND:])
    assert not os.listdir(tmp_path / 'mine')  # no block files


def test_fsky_matches_upstream_tjpcov(tmp_path):
    S = _sacc()
    ref = FourierSSCHaloModelFsky(_tjpcov_config(S, fsky=0.3, outdir=str(tmp_path / 'ref')))
    calc = TJPCovSSC(_tjpcov_config(S, fsky=0.3))
    for comb1, comb2 in _pairs(S)[:2]:
        np.testing.assert_allclose(
            calc.get_covariance_block(comb1, comb2, include_b_modes=False),
            ref.get_covariance_block(comb1, comb2, include_b_modes=False), rtol=1e-12)
    with pytest.raises(ValueError, match='fsky'):
        TJPCovSSC(_tjpcov_config(S))


def _galaxy_config(tmp_path):
    config = _config(tmp_path)
    for key in ('cmb_lensing',):
        config.pop(key)
        config['surveys'].pop(key)
    config['Firecrown_Factory']['TwoPointFactory']['cmb_factories'] = []
    return config


def test_generate_adds_ssc(tmp_path):
    covs, S, base = {}, None, _galaxy_config(tmp_path)
    for ssc in (False, True):
        config = copy.deepcopy(base)  # generate edits its config
        config['cov_options']['ssc'] = ssc
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _, S, _, _ = generate(config, return_all_outputs=True)
        covs[ssc] = S.covariance.covmat
    ssc = covs[True] - covs[False]
    np.testing.assert_allclose(ssc, ssc.T, rtol=0, atol=1e-12 * np.abs(ssc).max())
    # A super-sample mode shifts every band coherently: a positive, nearly rank-one term.
    eig = np.linalg.eigvalsh(ssc)
    assert eig[-1] > 0 and np.all(eig > -1e-8 * eig[-1])

    # The added block is TJPCov's, on the same masks.
    tj = {'sacc_file': S, 'cosmo': ccl.Cosmology(**base['cosmo']), 'IA': None, 'bias_lens0': 1.5}
    calc = TJPCovSSC({'tjpcov': tj}, nm.load_namaster(base))
    ii = S.indices(tracers=('src0', 'src0'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        block = calc.get_covariance_block_for_sacc(('src0', 'src0'), ('src0', 'src0'))
    np.testing.assert_allclose(ssc[np.ix_(ii, ii)], block, rtol=1e-6)


@pytest.mark.parametrize('edit, error, match', [
    (lambda c: c['cov_options'].update(cov_type='gaus_internal', gaussian='fsky', fsky=0.3),
     ValueError, 'cov_type: tjpcov'),
    (lambda c: None, NotImplementedError, 'CMB lensing'),
])
def test_ssc_config_errors(tmp_path, edit, error, match):
    config = copy.deepcopy(_config(tmp_path))
    config['cov_options']['ssc'] = True
    edit(config)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(error, match=match):
            generate(config)
