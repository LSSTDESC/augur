"""NaMaster bandpower windows in the generated data vector."""
import copy
import warnings

import healpy as hp
import numpy as np
import pytest
import sacc

pytest.importorskip('pymaster')

from firecrown.data_functions import TwoPointBinFilterCollection, extract_all_harmonic_data  # noqa
from firecrown.metadata_types import TwoPointFilterMethod  # noqa: E402

from augur.generate import generate  # noqa: E402
from augur.generate_utils import namaster as nm  # noqa: E402
from augur.generate_utils.sacc_interface import extract_x_and_windows  # noqa: E402
from augur.utils.config_io import bandpower_windows  # noqa: E402
from augur.utils.firecrown_interface import create_twopoint_filter  # noqa: E402

NSIDE = 32  # Firecrown's interpolation grid needs a window reaching ell > 50
EDGES = [10, 20, 35, 50, 70, 96]


def _cap(theta_max_deg):
    theta, _ = hp.pix2ang(NSIDE, np.arange(hp.nside2npix(NSIDE)))
    return (np.degrees(theta) < theta_max_deg).astype(float)


def _surveys(tmp_path):
    masks = {}
    for name, radius in (('wide', 100), ('small', 60)):
        masks[name] = {'file': str(tmp_path / f'{name}.fits')}
        hp.write_map(masks[name]['file'], _cap(radius), dtype=np.float64)
    return {'footprint': {'masks': masks, 'namaster': {}},
            'sources': {'mask': 'wide'}, 'lenses': {'mask': 'wide'},
            'cmb_lensing': {'mask': 'small'}}


@pytest.fixture
def namaster(tmp_path):
    return nm.load_namaster({'surveys': _surveys(tmp_path)})


@pytest.mark.parametrize('value, mode', [(None, 'none'), ('None', 'none'), ('TopHat', 'tophat'),
                                         ('NaMaster', 'namaster')])
def test_bandpower_windows_setting(value, mode):
    assert bandpower_windows({'general': {'bandpower_windows': value}}) == mode
    assert bandpower_windows({}) == 'none'


def test_bandpower_windows_setting_typo():
    with pytest.raises(ValueError, match='bandpower_windows must be one of'):
        bandpower_windows({'general': {'bandpower_windows': 'top-hat'}})


def test_require_namaster():
    with pytest.raises(ValueError, match='needs a surveys.footprint.namaster'):
        nm.require_namaster({}, needed_by='this')


def test_window_object_shared(namaster):
    """Pairs with the same masks, spins and component share one window object."""
    _, gg = namaster.bandpower_window('lens0', 'lens0', EDGES, 'galaxy_density_cl')
    assert namaster.bandpower_window('lens1', 'lens2', EDGES, 'galaxy_density_cl')[1] is gg
    _, kg = namaster.bandpower_window('cmb_convergence', 'lens0', EDGES,
                                      'cmbGalaxy_convergenceDensity_cl')
    assert kg is not gg
    ee = namaster.bandpower_window('src0', 'src0', EDGES, 'galaxy_shear_cl_ee')[1]
    bb = namaster.bandpower_window('src0', 'src0', EDGES, 'galaxy_shear_cl_bb')[1]
    assert ee is not bb  # cached per component (EE->EE and BB->BB happen to be equal)


def test_extract_windows_per_data_type_and_shared(namaster):
    S = sacc.Sacc()
    z = np.linspace(0.01, 2.0, 50)
    for name in ('src0', 'src1'):
        S.add_tracer('NZ', name, z, np.exp(-0.5 * ((z - 1.0) / 0.2) ** 2))
    windows = {}
    for dtype in ('galaxy_shear_cl_ee', 'galaxy_shear_cl_bb'):
        ell, windows[dtype] = namaster.bandpower_window('src0', 'src0', EDGES, dtype)
        for t1, t2 in (('src0', 'src0'), ('src0', 'src1')):
            S.add_ell_cl(dtype, t1, t2, ell, np.zeros(ell.size), window=windows[dtype])
    S.add_ell_cl('galaxy_shear_cl_ee', 'src1', 'src1', ell[:3], np.zeros(3),
                 window=windows['galaxy_shear_cl_ee'].get_section(np.arange(3)))

    for dtype, win in windows.items():
        _, got = extract_x_and_windows(S, dtype, 'src0', 'src1')
        assert got is win  # the stored object, not a copy
    x, got = extract_x_and_windows(S, 'galaxy_shear_cl_ee', 'src1', 'src1')
    assert x.size == 3 and got.weight.shape[1] == 3


def test_label_filter_keeps_namaster_bands(namaster):
    """NaMaster windows leak past their band, so SUPPORT drops the edge bands; LABEL keeps them."""
    ell, win = namaster.bandpower_window('lens0', 'lens0', EDGES, 'galaxy_density_cl')
    S = sacc.Sacc()
    z = np.linspace(0.01, 2.0, 50)
    S.add_tracer('NZ', 'lens0', z, np.exp(-0.5 * ((z - 0.5) / 0.1) ** 2))
    S.add_ell_cl('galaxy_density_cl', 'lens0', 'lens0', ell, np.zeros(ell.size), window=win)
    S.add_covariance(np.eye(ell.size))

    def kept(**kwargs):
        filt = create_twopoint_filter('galaxy_density_cl', 'lens0', 'lens0', 0.0, ell[-1],
                                      **kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tpms = TwoPointBinFilterCollection(filters=[filt], require_filter_for_all=False,
                                               allow_empty=True)(
                extract_all_harmonic_data(S, normalize=False))
        return sum(len(t.data) for t in tpms)

    assert kept() == ell.size
    assert kept(method=TwoPointFilterMethod.SUPPORT) < ell.size


def _config(tmp_path):
    stat = {'tracer_combs': [[0, 0]], 'ell_edges': EDGES, 'kmax': None}
    cmb = {'ell_edges': EDGES}
    return {
        'general': {'ignore_scale_cuts': True, 'ignore_scale_cuts_likelihood': False,
                    'bandpower_windows': 'NaMaster'},
        'cosmo': {'Omega_c': 0.2664, 'Omega_b': 0.0492, 'h': 0.6727, 'n_s': 0.9645,
                  'sigma8': 0.831, 'w0': -1.0, 'wa': 0.0, 'Omega_k': 0.0,
                  'transfer_function': 'eisenstein_hu', 'matter_power_spectrum': 'halofit'},
        'systematics': {'src0_mult_bias': 0.0, 'src0_delta_z': 0.0, 'ia_bias': 0.0,
                        'alphaz': 0.0, 'z_piv': 0.62, 'lens0_bias': 1.5, 'lens0_alphaz': 0.0,
                        'lens0_z_piv': 0.0, 'lens0_alphag': 0.0, 'lens0_delta_z': 0.0,
                        'lens0_sigma_z': 1.0},
        'Firecrown_Factory': {'TwoPointFactory': {
            'correlation_space': 'harmonic',
            'number_counts_factories': [{
                'type_source': 'default', 'global_systematics': [], 'include_rsd': False,
                'per_bin_systematics': [{'type': 'PhotoZShiftandStretchFactory'},
                                        {'type': 'LinearBiasSystematicFactory'}]}],
            'weak_lensing_factories': [{
                'type_source': 'default',
                'global_systematics': [{'type': 'LinearAlignmentSystematicFactory',
                                        'alphag': 1}],
                'per_bin_systematics': [{'type': 'MultiplicativeShearBiasFactory'},
                                        {'type': 'PhotoZShiftFactory'}]}],
            'cmb_factories': [{'type_source': 'default', 'z_source': 1100.0, 'scale': 1.0}],
            'int_options': None}},
        'sources': {'nbins': 1, 'ndens': 10, 'ellipticity_error': 0.26,
                    'Nz_type': 'SourceSRD2018',
                    'Nz_kwargs': {'Nz_alpha': 0.78, 'Nz_z0': 0.13, 'Nz_sigmaz': 0.05}},
        'lenses': {'nbins': 1, 'ndens': 18, 'Nz_type': 'LensSRD2018', 'delta_z': 0,
                   'Nz_kwargs': {'Nz_width': 0.2, 'Nz_center': [0.5], 'Nz_sigmaz': 0.03,
                                 'Nz_alpha': 0.94, 'Nz_z0': 0.26}},
        'statistics': {k: dict(stat) for k in ('galaxy_density_cl', 'galaxy_shear_cl_ee',
                                               'galaxy_shearDensity_cl_e')},
        'cmb_lensing': {'z_source': 1100.0, 'noise_cl': 1e-7, 'statistics': {
            'cmb_convergence_cl': dict(cmb, tracer_combs=[[]]),
            'cmbGalaxy_convergenceDensity_cl': dict(cmb, tracer_combs=[[0]]),
            'cmbGalaxy_convergenceShear_cl_e': dict(cmb, tracer_combs=[[0]])}},
        'surveys': _surveys(tmp_path),
        'cov_options': {'cov_type': 'tjpcov', 'gaussian': 'namaster',
                        'binning_info': {'ell_edges': EDGES}},
        'fiducial_sacc_path': str(tmp_path / 'dv.sacc'),
    }


def test_generate_with_namaster_windows(tmp_path, monkeypatch):
    built = []
    init = nm.NaMasterWorkspaces.__init__

    def counting_init(self, *args, **kwargs):
        built.append(self)
        init(self, *args, **kwargs)

    monkeypatch.setattr(nm.NaMasterWorkspaces, '__init__', counting_init)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lk, S, _, _ = generate(_config(tmp_path), return_all_outputs=True)
    assert len(built) == 1  # windows and covariance share one set of coupling matrices
    namaster = built[0]

    nband = len(EDGES) - 1
    ell_eff = nm.make_nmt_bin(EDGES, namaster.lmax).get_effective_ells()
    for dtype, (t1, t2) in ((d, c) for d in S.get_data_types()
                            for c in S.get_tracer_combinations(d)):
        ell, _ = S.get_ell_cl(dtype, t1, t2)
        np.testing.assert_allclose(ell, ell_eff)
        _, win = extract_x_and_windows(S, dtype, t1, t2)
        assert win is namaster.bandpower_window(t1, t2, EDGES, dtype)[1]
    # Six spectra on six distinct (mask, spin) pairs: sacc writes six windows.
    assert len({id(d.tags['window']) for d in S.data}) == 6

    # The likelihood keeps every band and applies the windows without normalizing them.
    assert len(lk.get_data_vector()) == len(S.mean) == 6 * nband
    for st in lk.statistics:
        st = st.statistic
        t1, t2 = st.source0.sacc_tracer, st.source1.sacc_tracer
        stored = S.get_bandpower_windows(S.indices(data_type=st.sacc_data_type,
                                                   tracers=(t1, t2)))
        assert not np.allclose(stored.weight.sum(0), 1.0)  # so normalizing would show
        np.testing.assert_allclose(st.theory.window, stored.weight)

    assert S.covariance.covmat.shape == (6 * nband, 6 * nband)
    assert np.all(np.linalg.eigvalsh(S.covariance.covmat) > 0)

    # The file keeps the windows and the data vector.
    S2 = sacc.Sacc.load_fits(str(tmp_path / 'dv.sacc'))
    np.testing.assert_allclose(S2.mean, S.mean)
    for i in range(len(S.mean)):
        np.testing.assert_allclose(S2.get_bandpower_windows([i]).weight,
                                   S.get_bandpower_windows([i]).weight)


def test_parallel_namaster_covariance_matches_serial(tmp_path):
    covs, base = {}, _config(tmp_path)
    for nproc in (1, 3):
        config = copy.deepcopy(base)  # generate edits its config
        config['cov_options']['nproc'] = nproc
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            _, S, _, _ = generate(config, return_all_outputs=True)
        covs[nproc] = S.covariance.covmat
    # Blocks run out of order (costliest first) but land in the same place.
    np.testing.assert_array_equal(covs[3], covs[1])
