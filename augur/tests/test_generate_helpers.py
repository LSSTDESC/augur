import logging
import pytest
import numpy as np
import pyccl as ccl
import sacc

from augur.generate import _get_tracers, _get_scale_cuts, _build_tp_filters_from_sacc
from augur.generate_utils.scale_cuts import theta_cut


def test_get_tracers_galaxy_density():
    assert _get_tracers('galaxy_density_cl', (0, 1)) == ('lens0', 'lens1')


def test_get_tracers_shear_ee():
    assert _get_tracers('galaxy_shear_cl_ee', (2, 3)) == ('src2', 'src3')


def test_get_tracers_shear_density():
    assert _get_tracers('galaxy_shearDensity_cl_e', (1, 4)) == ('src4', 'lens1')


def test_get_tracers_shear_density_real_space():
    assert _get_tracers('galaxy_shearDensity_xi_t', (1, 4)) == ('src4', 'lens1')


def test_tp_filter_registry_shear_density_order():
    # SACC convention: tracer order matches the data-type string (shear first)
    from firecrown.metadata_types import Galaxies
    from augur.utils.firecrown_interface import TP_FILTER_REGISTRY
    assert TP_FILTER_REGISTRY['galaxy_shearDensity_cl_e'] == [[Galaxies.SHEAR_E, Galaxies.COUNTS]]
    assert TP_FILTER_REGISTRY['galaxy_shearDensity_xi_t'] == [[Galaxies.SHEAR_T, Galaxies.COUNTS]]


def test_get_nz_class_known():
    from augur.generate_utils.tracers import get_nz_class
    from augur.tracers.two_point import SourceSRD2018
    assert get_nz_class('SourceSRD2018') is SourceSRD2018


def test_get_nz_class_unknown_raises():
    from augur.generate_utils.tracers import get_nz_class
    with pytest.raises(ValueError):
        get_nz_class('__import__("os")')


@pytest.mark.parametrize('nz_type', ['ZDist', ['ZDist']])
def test_zdist_is_rejected(nz_type):
    from augur.generate_utils.tracers import add_nz
    cfg = {'Nz_type': nz_type, 'Nz_kwargs': {}}
    with pytest.raises(NotImplementedError, match='future development'):
        add_nz(cfg, 1, 'src', None, {})


def test_get_tracers_unrecognized():
    with pytest.raises(NotImplementedError):
        _get_tracers('unknown_stat', (0, 1))


def test_get_tracers_cmb_statistics():
    assert _get_tracers('cmb_convergence_cl', []) == ('cmb_convergence', 'cmb_convergence')
    assert _get_tracers('cmbGalaxy_convergenceDensity_cl', [2]) == ('cmb_convergence', 'lens2')
    assert _get_tracers('cmbGalaxy_convergenceShear_cl_e', [1]) == ('cmb_convergence', 'src1')
    with pytest.raises(ValueError, match='single-bin'):
        _get_tracers('cmbGalaxy_convergenceDensity_cl', [0, 1])
    with pytest.raises(NotImplementedError):
        _get_tracers('cluster_counts', [0, 1])


def test_get_scale_cuts_scalar_lmax():
    stat_cfg = {'lmax': 500, 'tracer_combs': [('lens0', 'src0'), ('lens1', 'src1')]}
    lmax, kmax = _get_scale_cuts(stat_cfg, ('lens0', 'src0'))
    assert lmax == 500
    assert kmax is None


def test_get_scale_cuts_list_lmax():
    stat_cfg = {'lmax': [100, 200], 'tracer_combs': [('lens0', 'src0'), ('lens1', 'src1')]}
    lmax, _ = _get_scale_cuts(stat_cfg, ('lens1', 'src1'))
    assert lmax == 200


def test_get_scale_cuts_list_length_mismatch():
    stat_cfg = {'lmax': [100], 'tracer_combs': [('lens0', 'src0'), ('lens1', 'src1')]}
    with pytest.raises(ValueError):
        _get_scale_cuts(stat_cfg, ('lens1', 'src1'))


def test_get_scale_cuts_both_kmax_lmax():
    stat_cfg = {'lmax': 100, 'kmax': 0.2}
    with pytest.raises(ValueError):
        _get_scale_cuts(stat_cfg, ('lens0', 'src0'))


def test_get_scale_cuts_invalid_kmax_type():
    stat_cfg = {'kmax': 'not_a_number'}
    with pytest.raises(ValueError):
        _get_scale_cuts(stat_cfg, ('lens0', 'src0'))


def test_get_scale_cuts_list_kmax():
    stat_cfg = {'kmax': [0.2, 0.4], 'tracer_combs': [('lens0', 'src0'), ('lens1', 'src1')]}
    _, kmax = _get_scale_cuts(stat_cfg, ('lens1', 'src1'))
    assert kmax == 0.4


def test_get_scale_cuts_real_space_list_theta():
    stat_cfg = {
        'theta_min': [2.0, 5.0],
        'theta_max': [100.0, 200.0],
        'tracer_combs': [('lens0', 'src0'), ('lens1', 'src1')],
    }
    theta_min, theta_max = theta_cut(stat_cfg, None, ('lens1', 'src1'))
    assert theta_min == 5.0
    assert theta_max == 200.0


def test_get_scale_cuts_real_space_list_r():
    class FakeDndz:
        def __init__(self, z):
            self.zav = z

    stat_cfg = {
        'r_min': [6.0, 12.0],
        'r_max': [120.0, 240.0],
        'tracer_combs': [('lens0', 'src0'), ('lens1', 'src1')],
    }
    cosmo = ccl.CosmologyVanillaLCDM()
    dndz = {'lens1': FakeDndz(0.5), 'src1': FakeDndz(1.0)}
    theta_min, theta_max = theta_cut(stat_cfg, None, ('lens1', 'src1'), ('lens1', 'src1'),
                                     lambda t: dndz[t].zav, cosmo)
    # The conservative angles: theta_min from the nearer tracer, theta_max from the farther.
    to_arcmin = 180.0 * 60.0 / np.pi / cosmo['h']
    chi = {z: ccl.comoving_radial_distance(cosmo, 1 / (1 + z)) for z in (0.5, 1.0)}
    assert theta_min == pytest.approx(12.0 / chi[0.5] * to_arcmin)
    assert theta_max == pytest.approx(240.0 / chi[1.0] * to_arcmin)


def test_extract_x_and_windows_keeps_real_space_windows():
    """Regression: refilling the SACC dropped the real-space windows (the theta bin edges)."""
    from sacc.windows import TopHatWindow
    from augur.generate_utils.sacc_interface import extract_x_and_windows
    S = sacc.Sacc()
    S.add_tracer('NZ', 'src0', np.array([0.5, 1.0]), np.array([1.0, 1.0]))
    theta = np.array([2., 4.])
    S.add_theta_xi('galaxy_shear_xi_plus', 'src0', 'src0', theta, np.zeros(2),
                   window=[TopHatWindow(1., 3.), TopHatWindow(3., 5.)])
    S.add_theta_xi('galaxy_shear_xi_minus', 'src0', 'src0', theta, np.zeros(2))
    x, windows = extract_x_and_windows(S, 'galaxy_shear_xi_plus', 'src0', 'src0')
    assert np.array_equal(x, theta) and [(w.min, w.max) for w in windows] == [(1., 3.), (3., 5.)]
    # Looked up by data type: xi_minus shares the pair but has no windows.
    assert extract_x_and_windows(S, 'galaxy_shear_xi_minus', 'src0', 'src0')[1] is None


def test_get_scale_cuts_per_bin_lmax_conservative_min():
    # Symmetric rectangular grid: 3 lens bins + 3 src bins = 6 values (not 9 pairs)
    # Per-bin list: [lens0, lens1, lens2, src0, src1, src2]
    # For (lens0, src1): lens bin=0→offset 0+0=0→800, src bin=1→offset 3+1=4→600
    # min(800, 600) = 600
    stat_cfg = {
        'lmax': [800, 600, 300, 700, 600, 550],
        'tracer_combs': [
            ('lens0', 'src0'), ('lens0', 'src1'), ('lens0', 'src2'),
            ('lens1', 'src0'), ('lens1', 'src1'), ('lens1', 'src2'),
            ('lens2', 'src0'), ('lens2', 'src1'), ('lens2', 'src2'),
        ]
    }
    lmax, _ = _get_scale_cuts(stat_cfg, ('lens0', 'src1'))
    assert lmax == 600


def test_get_scale_cuts_per_bin_kmax_conservative_min():
    # Symmetric rectangular grid: 3 lens bins + 3 src bins = 6 values
    # Per-bin list: [lens0, lens1, lens2, src0, src1, src2]
    # For (lens0, src1): lens bin=0→offset 0+0=0→0.4, src bin=1→offset 3+1=4→0.3
    # min(0.4, 0.3) = 0.3
    stat_cfg = {
        'kmax': [0.4, 0.2, 0.5, 0.35, 0.3, 0.25],
        'tracer_combs': [
            ('lens0', 'src0'), ('lens0', 'src1'), ('lens0', 'src2'),
            ('lens1', 'src0'), ('lens1', 'src1'), ('lens1', 'src2'),
            ('lens2', 'src0'), ('lens2', 'src1'), ('lens2', 'src2'),
        ]
    }
    _, kmax = _get_scale_cuts(stat_cfg, ('lens0', 'src1'))
    assert kmax == 0.3


def test_get_scale_cuts_per_bin_asymmetric_lmax():
    # Asymmetric rectangular grid: 3 lens bins + 2 src bins = 5 values
    # Per-bin list: [3000, 2500, 2000, 4000, 3500]
    # For (lens1, src1): lens bin=1→offset 0+1=1→2500, src bin=1→offset 3+1=4→3500
    # min(2500, 3500) = 2500
    stat_cfg = {
        'lmax': [3000, 2500, 2000, 4000, 3500],
        'tracer_combs': [
            ('lens0', 'src0'), ('lens0', 'src1'),
            ('lens1', 'src0'), ('lens1', 'src1'),
            ('lens2', 'src0'), ('lens2', 'src1'),
        ]
    }
    lmax, _ = _get_scale_cuts(stat_cfg, ('lens1', 'src1'))
    assert lmax == 2500


def test_get_scale_cuts_real_space_per_bin_theta_min_conservative_max():
    # Symmetric rectangular grid: 3 lens bins + 3 src bins = 6 values
    # Per-bin list: [lens0, lens1, lens2, src0, src1, src2]
    # For (lens0, src1): lens bin=0→offset 0+0=0→2.0, src bin=1→offset 3+1=4→8.0
    # max(2.0, 8.0) = 8.0
    stat_cfg = {
        'theta_min': [2.0, 5.0, 8.0, 3.0, 8.0, 9.0],
        'tracer_combs': [
            ('lens0', 'src0'), ('lens0', 'src1'), ('lens0', 'src2'),
            ('lens1', 'src0'), ('lens1', 'src1'), ('lens1', 'src2'),
            ('lens2', 'src0'), ('lens2', 'src1'), ('lens2', 'src2'),
        ],
    }
    theta_min, theta_max = theta_cut(stat_cfg, None, ('lens0', 'src1'))
    assert theta_min == 8.0
    assert theta_max is None


def test_get_scale_cuts_per_bin_with_config_bin_pairs():
    # Regression: configs give tracer_combs as bin-index pairs, which the per-bin
    # parser could not read (TypeError) unless the statistic maps them to names.
    # galaxy_shearDensity: config pairs are (lens, src); list is [lens0, lens1, src0, src1, src2].
    stat_cfg = {'lmax': [3000, 2500, 4000, 3500, 2000],
                'tracer_combs': [[0, 0], [0, 1], [0, 2], [1, 2]]}
    lmax, _ = _get_scale_cuts(stat_cfg, [1, 2], 'galaxy_shearDensity_cl_e')
    assert lmax == 2000  # min(lens1 = 2500, src2 = 2000)
    lmax, _ = _get_scale_cuts(stat_cfg, [0, 1], 'galaxy_shearDensity_cl_e')
    assert lmax == 3000  # min(lens0 = 3000, src1 = 3500)

    # Auto statistic: one entry per bin.
    stat_cfg = {'kmax': [0.1, 0.2, 0.3], 'tracer_combs': [[0, 0], [0, 1], [1, 1], [1, 2]]}
    _, kmax = _get_scale_cuts(stat_cfg, [1, 2], 'galaxy_density_cl')
    assert kmax == 0.2

    # Per-combination lists keep working with bin-index pairs.
    stat_cfg = {'lmax': [100, 200], 'tracer_combs': [[0, 0], [1, 1]]}
    assert _get_scale_cuts(stat_cfg, [1, 1], 'galaxy_shear_cl_ee')[0] == 200

    stat_cfg = {'theta_min': [2.0, 5.0, 8.0], 'tracer_combs': [[0, 0], [0, 1], [1, 2]]}
    theta_min, _ = theta_cut(stat_cfg, 'galaxy_shear_xi_plus', [1, 2])
    assert theta_min == 8.0


def test_refill_keeps_data_types_sharing_a_tracer_pair_apart():
    # Regression: xi_plus and xi_minus of one pair overwrote each other's theta grid.
    import types
    from augur.generate import _refill_sacc_with_theory
    S = sacc.Sacc()
    for t in ('src0', 'src1'):
        S.add_tracer('NZ', t, np.linspace(0, 2, 5), np.ones(5))
    S.add_theta_xi('galaxy_shear_xi_plus', 'src0', 'src1', [1., 2., 3.], np.zeros(3))
    S.add_theta_xi('galaxy_shear_xi_minus', 'src0', 'src1', [2., 3.], np.zeros(2))

    def stat(data_type, n):
        st = types.SimpleNamespace(source0=types.SimpleNamespace(sacc_tracer='src0'),
                                   source1=types.SimpleNamespace(sacc_tracer='src1'),
                                   sacc_data_type=data_type, ready=True,
                                   get_theory_vector=lambda: np.arange(1., n + 1))
        return types.SimpleNamespace(statistic=st)

    lk = types.SimpleNamespace(statistics=[stat('galaxy_shear_xi_plus', 3),
                                           stat('galaxy_shear_xi_minus', 2)])
    _refill_sacc_with_theory(S, lk)
    theta, xi = S.get_theta_xi('galaxy_shear_xi_plus', 'src0', 'src1')
    assert np.allclose(theta, [1., 2., 3.]) and np.allclose(xi, [1., 2., 3.])
    theta, xi = S.get_theta_xi('galaxy_shear_xi_minus', 'src0', 'src1')
    assert np.allclose(theta, [2., 3.]) and np.allclose(xi, [1., 2.])


def test_get_scale_cuts_real_space_per_bin_theta_max_conservative_min():
    # Symmetric rectangular grid: 3 lens bins + 3 src bins = 6 values
    # Per-bin list: [lens0, lens1, lens2, src0, src1, src2]
    # For (lens0, src1): lens bin=0→offset 0+0=0→120.0, src bin=1→offset 3+1=4→80.0
    # min(120.0, 80.0) = 80.0
    stat_cfg = {
        'theta_max': [120.0, 80.0, 150.0, 110.0, 80.0, 140.0],
        'tracer_combs': [
            ('lens0', 'src0'), ('lens0', 'src1'), ('lens0', 'src2'),
            ('lens1', 'src0'), ('lens1', 'src1'), ('lens1', 'src2'),
            ('lens2', 'src0'), ('lens2', 'src1'), ('lens2', 'src2'),
        ],
    }
    theta_min, theta_max = theta_cut(stat_cfg, None, ('lens0', 'src1'))
    assert theta_min is None
    assert theta_max == 80.0


# ---------------------------------------------------------------------------
# Helpers shared by _build_tp_filters_from_sacc tests
# ---------------------------------------------------------------------------

def _make_sacc_shear():
    """Minimal sacc with two shear tracers and two EE combinations."""
    S = sacc.Sacc()
    z = np.linspace(0.1, 2.0, 20)
    nz0 = np.exp(-0.5 * ((z - 0.5) / 0.2) ** 2)
    nz1 = np.exp(-0.5 * ((z - 1.0) / 0.2) ** 2)
    S.add_tracer('NZ', 'src0', z, nz0)
    S.add_tracer('NZ', 'src1', z, nz1)
    ells = np.array([10., 50., 100., 200., 500., 1000.])
    cls = np.zeros(len(ells))
    S.add_ell_cl('galaxy_shear_cl_ee', 'src0', 'src1', ells, cls)
    S.add_ell_cl('galaxy_shear_cl_ee', 'src0', 'src0', ells, cls)
    return S


def _make_cosmo():
    return ccl.Cosmology(Omega_c=0.27, Omega_b=0.045, h=0.67, sigma8=0.8, n_s=0.96)


# _make_sacc_shear() contains two combinations: (src0, src1) and (src0, src0).
# _build_tp_filters_from_sacc returns two kinds of filters:
#   * "real" filters (interval floored at 0.0) for configured combos present in
#     the sacc; and
#   * "exclusion" filters (interval placed just above the last ell, so no data
#     survives) for sacc combos that are NOT listed in the config, which drops
#     them from the likelihood.
# The last ell in the test sacc is 1000, so exclusion intervals are (1001, 1002).

def _real_filters(filters):
    """Filters that actually keep data: lower bound floored at 0.0."""
    return [f for f in filters if f.interval[0] == 0.0]


def _exclusion_filters(filters):
    """Drop filters for unlisted sacc combos: lower bound above the data range."""
    return [f for f in filters if f.interval[0] > 0.0]


class TestBuildTpFiltersFromSacc:

    def test_no_scale_cuts_returns_one_filter_per_comb(self):
        S = _make_sacc_shear()
        cosmo = _make_cosmo()
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1]]}}
        filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        assert len(_real_filters(filters)) == 1

    def test_no_scale_cuts_cut_high_is_last_ell(self):
        S = _make_sacc_shear()
        cosmo = _make_cosmo()
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1]]}}
        filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        # cut_low is floored at 0.0 so the lowest bin's window is fully retained.
        assert _real_filters(filters)[0].interval == (0.0, 1000.0)

    def test_lmax_sets_cut_high(self):
        S = _make_sacc_shear()
        cosmo = _make_cosmo()
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1]], 'lmax': 300.0}}
        filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        real = _real_filters(filters)
        assert len(real) == 1
        assert real[0].interval[1] == pytest.approx(300.0)

    def test_ignore_sc_likelihood_overrides_lmax(self):
        S = _make_sacc_shear()
        cosmo = _make_cosmo()
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1]], 'lmax': 300.0}}
        filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, True)
        real = _real_filters(filters)
        assert len(real) == 1
        # lmax is ignored; cut_high should be last ell in sacc
        assert real[0].interval[1] == pytest.approx(1000.0)

    def test_kmax_produces_finite_cut_high(self):
        S = _make_sacc_shear()
        cosmo = _make_cosmo()
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1]], 'kmax': 0.2}}
        filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        real = _real_filters(filters)
        assert len(real) == 1
        cut_high = real[0].interval[1]
        assert np.isfinite(cut_high)
        assert cut_high > 0.0

    def test_ignore_sc_likelihood_overrides_kmax(self):
        S = _make_sacc_shear()
        cosmo = _make_cosmo()
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1]], 'kmax': 0.2}}
        filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, True)
        real = _real_filters(filters)
        assert len(real) == 1
        assert real[0].interval[1] == pytest.approx(1000.0)

    def test_multiple_combs_returns_multiple_filters(self):
        S = _make_sacc_shear()
        cosmo = _make_cosmo()
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1], [0, 0]]}}
        filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        # Both sacc combos are configured -> two real filters, no exclusions.
        assert len(_real_filters(filters)) == 2
        assert _exclusion_filters(filters) == []

    def test_unlisted_sacc_combo_gets_exclusion_filter(self):
        S = _make_sacc_shear()
        cosmo = _make_cosmo()
        # Only (src0, src1) configured; (src0, src0) present in sacc must be dropped.
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1]]}}
        filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        excl = _exclusion_filters(filters)
        assert len(excl) == 1
        # Exclusion interval sits above the last ell so no data survives it.
        assert excl[0].interval[0] > 1000.0

    def test_missing_combo_skipped_with_warning(self, caplog):
        S = _make_sacc_shear()
        cosmo = _make_cosmo()
        # src5, src6 not in sacc
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[5, 6]]}}
        with caplog.at_level(logging.WARNING, logger='augur.generate'):
            filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        # No configured combo is present -> no real filters (only exclusions).
        assert _real_filters(filters) == []
        assert 'not found in sacc' in caplog.text.lower()

    def test_present_and_missing_combo_mixed(self, caplog):
        S = _make_sacc_shear()
        cosmo = _make_cosmo()
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1], [5, 6]]}}
        with caplog.at_level(logging.WARNING, logger='augur.generate'):
            filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        # Only the present combination produces a real filter
        assert len(_real_filters(filters)) == 1
        assert 'not found in sacc' in caplog.text.lower()

    def test_cut_low_is_zero(self):
        S = _make_sacc_shear()
        cosmo = _make_cosmo()
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1]]}}
        filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        # cut_low is floored at 0.0 (not the first ell) so the lowest bin's full
        # bandpower window is retained under the SUPPORT filter method.
        assert _real_filters(filters)[0].interval[0] == 0.0

    def test_returns_empty_list_when_no_valid_combs(self, caplog):
        S = _make_sacc_shear()
        cosmo = _make_cosmo()
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[9, 9]]}}
        with caplog.at_level(logging.WARNING, logger='augur.generate'):
            filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        # No configured combo is present -> no real filters.
        assert _real_filters(filters) == []


# ---------------------------------------------------------------------------
# Multi-data-type saccs
#
# Tests with a sacc holding several data types (shear, density and their cross),
# checking that each tracer pair is matched only against the configuration of
# its own data type.
# ---------------------------------------------------------------------------

def _make_sacc_3x2pt():
    """Sacc with shear, density and their cross -- three data types."""
    S = sacc.Sacc()
    z = np.linspace(0.1, 2.0, 20)
    S.add_tracer('NZ', 'src0', z, np.exp(-0.5 * ((z - 0.5) / 0.2) ** 2))
    S.add_tracer('NZ', 'src1', z, np.exp(-0.5 * ((z - 1.0) / 0.2) ** 2))
    S.add_tracer('NZ', 'lens0', z, np.exp(-0.5 * ((z - 0.4) / 0.1) ** 2))
    S.add_tracer('NZ', 'lens1', z, np.exp(-0.5 * ((z - 0.8) / 0.1) ** 2))
    ells = np.array([10., 50., 100., 200., 500., 1000.])
    cls = np.zeros(len(ells))
    S.add_ell_cl('galaxy_shear_cl_ee', 'src0', 'src1', ells, cls)
    S.add_ell_cl('galaxy_shear_cl_ee', 'src0', 'src0', ells, cls)
    S.add_ell_cl('galaxy_density_cl', 'lens0', 'lens0', ells, cls)
    S.add_ell_cl('galaxy_density_cl', 'lens1', 'lens1', ells, cls)
    S.add_ell_cl('galaxy_shearDensity_cl_e', 'src1', 'lens0', ells, cls)
    return S


class TestMultipleDataTypes:

    def test_fully_configured_sacc_produces_no_exclusion_filters(self):
        """Every pair is listed under its own data type, so nothing is dropped."""
        S = _make_sacc_3x2pt()
        cosmo = _make_cosmo()
        stat_cfg = {
            'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1], [0, 0]]},
            'galaxy_density_cl': {'tracer_combs': [[0, 0], [1, 1]]},
            'galaxy_shearDensity_cl_e': {'tracer_combs': [[0, 1]]},
        }
        filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        assert len(_real_filters(filters)) == 5
        assert _exclusion_filters(filters) == []

    def test_pair_of_another_data_type_is_not_treated_as_unconfigured(self):
        """A shear pair is judged only against the shear configuration.

        With the density statistic listed first, every pair must still be found
        under its own data type, so no exclusion filter is produced.
        """
        S = _make_sacc_3x2pt()
        cosmo = _make_cosmo()
        stat_cfg = {
            'galaxy_density_cl': {'tracer_combs': [[0, 0], [1, 1]]},
            'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1], [0, 0]]},
            'galaxy_shearDensity_cl_e': {'tracer_combs': [[0, 1]]},
        }
        filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        assert _exclusion_filters(filters) == []

    def test_unconfigured_pair_still_gets_an_exclusion_filter(self, caplog):
        """A sacc pair missing from its data type's config is excluded."""
        S = _make_sacc_3x2pt()
        cosmo = _make_cosmo()
        stat_cfg = {
            # src0-src0 is in the sacc but deliberately left out here.
            'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1]]},
            'galaxy_density_cl': {'tracer_combs': [[0, 0], [1, 1]]},
            'galaxy_shearDensity_cl_e': {'tracer_combs': [[0, 1]]},
        }
        with caplog.at_level(logging.WARNING, logger='augur.generate'):
            filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, cosmo, False)
        excluded = _exclusion_filters(filters)
        assert len(excluded) == 1
        # Placed just above the last ell so no data survives.
        assert excluded[0].interval == (1001.0, 1002.0)
        # The summary warning names the excluded pair and its data type.
        assert 'were excluded from the likelihood' in caplog.text
        assert "('src0', 'src0')" in caplog.text

    def test_data_type_missing_from_config_is_excluded(self):
        """Regression: firecrown reads every data type in the sacc, so a shear-only
        config must exclude the density, GGL and real-space data too."""
        S = _make_sacc_3x2pt()
        S.add_theta_xi('galaxy_shear_xi_plus', 'src0', 'src0', np.array([2., 20., 200.]),
                       np.zeros(3))
        stat_cfg = {'galaxy_shear_cl_ee': {'tracer_combs': [[0, 1], [0, 0]]}}
        filters = _build_tp_filters_from_sacc({'statistics': stat_cfg}, S, _make_cosmo(), False)
        assert len(_real_filters(filters)) == 2
        excluded = _exclusion_filters(filters)
        # 2 density + 1 GGL pairs above ell 1000, 1 xi+ pair above theta 200.
        assert sorted(f.interval for f in excluded) == [(201.0, 202.0)] + [(1001.0, 1002.0)] * 3
