"""Shared scale-cut steps in augur.generate_utils.scale_cuts."""
import numpy as np
import pyccl as ccl
import pytest
import sacc

from augur.generate import _build_tp_filters_from_sacc
from augur.generate_utils.scale_cuts import (check_cut_keys, config_pairs, cut_pair, cut_policy,
                                             ell_cut)

COSMO = ccl.CosmologyVanillaLCDM()


def _chi(z):
    return ccl.comoving_radial_distance(COSMO, 1.0 / (1.0 + z))


def test_cut_policy():
    assert cut_policy({'general': {}}) == (True, True)
    assert cut_policy({'general': {'ignore_scale_cuts': True}}) == (False, True)
    assert cut_policy({'general': {'ignore_scale_cuts': True,
                                   'ignore_scale_cuts_likelihood': True}}) == (False, False)
    with pytest.raises(ValueError, match='Cannot ignore scale cuts in likelihood'):
        cut_policy({'general': {'ignore_scale_cuts_likelihood': True}})


def test_check_cut_keys():
    check_cut_keys({'tracer_combs': [], 'ell_edges': [], 'lmax': None, 'kmax': 0.1},
                   'galaxy_density_cl')
    check_cut_keys({'tracer_combs': [], 'theta_edges': [], 'theta_min': 1., 'ell_for_xi': {}},
                   'galaxy_shear_xi_plus')
    check_cut_keys({'anything': 1}, 'cluster_counts')  # not a two-point block
    for block, data_type in (({'lmin': 20}, 'galaxy_density_cl'),
                             ({'kmax': 0.1}, 'galaxy_shear_xi_plus'),
                             ({'theta_min': 2.}, 'cmb_convergence_cl')):
        with pytest.raises(ValueError, match='Unknown key'):
            check_cut_keys(block, data_type)


def test_config_pairs_covers_every_section():
    config = {
        'statistics': {'galaxy_shearDensity_cl_e': {'tracer_combs': [[0, 2]]}},
        'statistics_real_space': {'galaxy_shear_xi_plus': {'tracer_combs': [[0, 1]]}},
        'cmb_lensing': {'statistics': {
            'cmb_convergence_cl': {'tracer_combs': [[]]},
            'cmbGalaxy_convergenceDensity_cl': {'tracer_combs': [[1]]}}},
    }
    assert set(config_pairs(config)) == {
        ('galaxy_shearDensity_cl_e', 'src2', 'lens0'),
        ('galaxy_shear_xi_plus', 'src0', 'src1'),
        ('cmb_convergence_cl', 'cmb_convergence', 'cmb_convergence'),
        ('cmbGalaxy_convergenceDensity_cl', 'cmb_convergence', 'lens1'),
    }


def test_ell_cut():
    zmean = {'lens0': 1.0, 'lens1': 0.5, 'src0': 0.4, 'src1': 0.8, 'src2': 0.3}.get
    kmax = {'kmax': 0.1}
    # Galaxy-galaxy lensing uses the lens only, even with the source in front of it.
    assert ell_cut(kmax, 'galaxy_shearDensity_cl_e', [0, 2], ('src2', 'lens0'), zmean,
                   COSMO) == pytest.approx(0.1 * _chi(1.0))
    # CMB x galaxy uses the galaxy sample; other pairs use the nearer tracer.
    assert ell_cut(kmax, 'cmbGalaxy_convergenceDensity_cl', [1], ('cmb_convergence', 'lens1'),
                   zmean, COSMO) == pytest.approx(0.1 * _chi(0.5))
    assert ell_cut(kmax, 'galaxy_shear_cl_ee', [0, 1], ('src0', 'src1'), zmean,
                   COSMO) == pytest.approx(0.1 * _chi(0.4))
    with pytest.raises(ValueError, match='no meaning'):
        ell_cut(kmax, 'cmb_convergence_cl', [], ('cmb_convergence', 'cmb_convergence'),
                zmean, COSMO)
    # A None beside a real cut is fine; two real cuts are not.
    assert ell_cut({'lmax': 300, 'kmax': None}, 'galaxy_density_cl', [0, 0],
                   ('lens0', 'lens0'), zmean, COSMO) == 300
    with pytest.raises(ValueError, match='both lmax and kmax'):
        ell_cut({'lmax': 300, 'kmax': 0.1}, 'galaxy_density_cl', [0, 0], ('lens0', 'lens0'),
                zmean, COSMO)


def test_cut_pair():
    x = np.array([10., 100., 1000.])
    pair = ('galaxy_density_cl', ('lens0', 'lens0'))
    keep, tp_filter = cut_pair(*pair, x, None, 500., (True, True))
    assert list(keep) == [True, True, False] and tp_filter.interval == (0.0, 500.0)
    # One surviving bin (CMB and real space used to crash), and a lower cut.
    assert cut_pair(*pair, x, None, 50., (True, True))[0].sum() == 1
    keep, tp_filter = cut_pair(*pair, x, 50., None, (True, True))
    assert list(keep) == [False, True, True] and tp_filter.interval == (50.0, 1000.0)
    # Cuts ignored everywhere.
    keep, tp_filter = cut_pair(*pair, x, None, 50., (False, False))
    assert keep.all() and tp_filter is None
    # No bin left: dropped from the data vector, or filtered out of the likelihood only.
    with pytest.warns(UserWarning, match='dropping the pair'):
        assert cut_pair(*pair, x, None, 5., (True, True)) == (None, None)
    with pytest.warns(UserWarning, match='dropping the pair'):
        keep, tp_filter = cut_pair(*pair, x, None, 5., (False, True))
    assert keep.all() and tp_filter.interval == (1001.0, 1002.0)


def test_use_sacc_keeps_and_cuts_cmb_pairs():
    """Regression: use_sacc read only `statistics`, so it excluded every CMB pair of a
    pre-made SACC, and it never applied the CMB cuts."""
    z = np.linspace(0.1, 2.0, 200)
    S = sacc.Sacc()
    S.add_tracer('NZ', 'lens0', z, np.exp(-0.5 * ((z - 0.5) / 0.1) ** 2),
                 quantity='galaxy_density')
    S.add_tracer('Map', 'cmb_convergence', 0, np.array([0., 3000.]), np.ones(2),
                 quantity='cmb_convergence')
    ells = np.array([10., 50., 100., 200., 500., 1000.])
    for data_type, pair in (('galaxy_density_cl', ('lens0', 'lens0')),
                            ('cmb_convergence_cl', ('cmb_convergence', 'cmb_convergence')),
                            ('cmbGalaxy_convergenceDensity_cl', ('cmb_convergence', 'lens0'))):
        S.add_ell_cl(data_type, *pair, ells, np.zeros(len(ells)))
    config = {'statistics': {'galaxy_density_cl': {'tracer_combs': [[0, 0]]}},
              'cmb_lensing': {'statistics': {
                  'cmb_convergence_cl': {'tracer_combs': [[]], 'lmax': 300},
                  'cmbGalaxy_convergenceDensity_cl': {'tracer_combs': [[0]], 'kmax': 0.1}}}}
    intervals = sorted(f.interval for f in _build_tp_filters_from_sacc(config, S, COSMO, False))
    zmean = np.average(z, weights=np.exp(-0.5 * ((z - 0.5) / 0.1) ** 2))
    # One filter per listed pair and no exclusion filter.
    assert np.allclose(intervals, [(0.0, 0.1 * _chi(zmean)), (0.0, 300.0), (0.0, 1000.0)])
