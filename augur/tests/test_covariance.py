"""Covariance rows are placed by ell bin, so cut data vectors pick the right rows."""
from pathlib import Path

import numpy as np
import pytest
import sacc

from augur.generate import generate, generate_sacc_and_stats
from augur.generate_utils import harmonic
from augur.utils.config_io import parse_config
from augur.utils.cov_utils import bin_positions, get_SRD_cov

TEST_YAML = f'{Path(__file__).parent}/test.yaml'


def _no_cuts(**general):
    config = parse_config(TEST_YAML)
    config['general'].update(ignore_scale_cuts=True, ignore_scale_cuts_likelihood=True, **general)
    return config


def test_bin_positions():
    edges = np.array([10., 20., 40., 80.])
    assert list(bin_positions(np.sqrt(edges[:-1] * edges[1:])[1:], edges)) == [1, 2]
    with pytest.raises(ValueError, match='outside the covariance ell binning'):
        bin_positions(np.array([90.]), edges)


def test_srd_cov_lower_cut_takes_the_kept_bins():
    """Regression: SRD rows were the first n of each pair, so a lower cut got low-ell rows."""
    S = generate_sacc_and_stats(_no_cuts())[0]
    cov_options = parse_config(TEST_YAML)['cov_options']
    full = get_SRD_cov(cov_options, S)
    ells = np.array(S.get_tag('ell'))
    S_cut = S.copy()
    S_cut.remove_selection(ell__lt=100.)
    kept = np.where(ells >= 100.)[0]
    assert np.array_equal(get_SRD_cov(cov_options, S_cut), full[np.ix_(kept, kept)])


def test_gaus_internal_places_rows_by_bin(tmp_path, monkeypatch):
    """Regression: a lower cut gave a non-positive-definite matrix, and top-hat windows a
    shape error (statistic.ells is the window's ell grid). Both now equal the no-cut
    covariance restricted to the kept bins."""
    add = harmonic.add_data_points

    def run(bandpower='None', drop=0):
        config = _no_cuts(bandpower_windows=bandpower)
        config['cov_options'] = {'cov_type': 'gaus_internal', 'fsky': 0.3}
        config['fiducial_sacc_path'] = str(tmp_path / f'{bandpower}_{drop}.sacc')
        monkeypatch.setattr(harmonic, 'add_data_points',
                            lambda S, key, t1, t2, x, y, window=None:
                            add(S, key, t1, t2, x[drop:], y[drop:], window=window))
        generate(config)
        S = sacc.Sacc.load_fits(config['fiducial_sacc_path'])
        return [(d.data_type, d.tracers, d.get_tag('ell')) for d in S.data], S.covariance.covmat

    keys, full = run()
    keys_tophat, cov_tophat = run('tophat')
    assert keys_tophat == keys and np.array_equal(cov_tophat, full)
    keys_cut, cov_cut = run(drop=3)
    kept = [keys.index(k) for k in keys_cut]
    assert np.array_equal(cov_cut, full[np.ix_(kept, kept)])
