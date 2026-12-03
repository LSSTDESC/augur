from pathlib import Path

import sacc

from augur.generate import generate
from augur.utils.config_io import parse_config


def test_generate():
    base_path = Path(__file__).parent
    generate(f'{base_path}/test.yaml')


def test_generate_use_sacc_round_trip(tmp_path):
    """Feed a generated sacc back into `generate` through `use_sacc`.

    Generates a sacc from `test.yaml`, reloads it, and builds the likelihood from
    it, checking that the resulting likelihood covers every data type stored in
    the file.
    """
    base_path = Path(__file__).parent
    config = parse_config(f'{base_path}/test.yaml')
    sacc_path = tmp_path / 'round_trip.sacc'
    config['fiducial_sacc_path'] = str(sacc_path)

    generate(config)
    S = sacc.Sacc.load_fits(str(sacc_path))

    lk, _, _, _ = generate(parse_config(f'{base_path}/test.yaml'), return_all_outputs=True,
                           write_sacc=False, use_sacc=S, sacc_path=str(sacc_path))

    # The likelihood must cover every data type present in the file.
    types = {st.statistic.sacc_data_type for st in lk.statistics}
    assert types == set(S.get_data_types())


def test_gaus_internal_is_deprecated():
    import pytest
    base_path = Path(__file__).parent
    config = parse_config(f'{base_path}/test.yaml')
    config['cov_options'] = {'cov_type': 'gaus_internal', 'fsky': 0.3}
    with pytest.warns(FutureWarning, match='deprecated'):
        generate(config, write_sacc=False)


def test_generate_supplied_tools_keep_config_fiducial(tmp_path):
    """Regression: with use_sacc, fresh supplied tools crashed (CCLFactory has no
    build()), and tools left at a derivative step made that step the fiducial."""
    import pytest
    from augur.utils.firecrown_interface import create_modeling_tools
    from augur.utils.theory_utils import compute_new_theory_vector
    yaml_path = f'{Path(__file__).parent}/test.yaml'
    config = parse_config(yaml_path)
    sacc_path = str(tmp_path / 'fid.sacc')
    config['fiducial_sacc_path'] = sacc_path
    lk, S, tools, sys_params = generate(config, return_all_outputs=True)
    fid = tools.get_ccl_cosmology().to_dict()
    compute_new_theory_vector(lk, tools, sys_params, dict(fid, Omega_c=1.1 * fid['Omega_c']))
    for supplied in (create_modeling_tools(parse_config(yaml_path))[0], tools):
        _, _, out, _ = generate(parse_config(yaml_path), return_all_outputs=True,
                                use_sacc=S, sacc_path=sacc_path, tools=supplied)
        assert out.get_ccl_cosmology()['Omega_c'] == pytest.approx(fid['Omega_c'])


def test_tophat_use_sacc_keeps_the_bands_generation_keeps(tmp_path):
    """Regression: firecrown's default SUPPORT filter dropped a top-hat band whenever the cut
    fell inside its window, so use_sacc kept fewer bands than generation (403 vs 410)."""
    yaml_path = f'{Path(__file__).parent}/test.yaml'

    def config(**general):
        c = parse_config(yaml_path)
        c['general'].update(bandpower_windows='tophat', **general)
        return c

    full = config(ignore_scale_cuts=True, ignore_scale_cuts_likelihood=True)
    sacc_path = str(tmp_path / 'full.sacc')
    full['fiducial_sacc_path'] = sacc_path
    generate(full)
    n_generated = len(generate(config(), write_sacc=False).get_data_vector())
    lk = generate(config(), use_sacc=sacc.Sacc.load_fits(sacc_path), sacc_path=sacc_path)
    assert len(lk.get_data_vector()) == n_generated


def _no_factory(yaml_path, **general):
    config = parse_config(yaml_path)
    del config['Firecrown_Factory']
    config['general'].update(general)
    return config


def test_generate_without_factory_cuts_through_the_data_vector():
    """Regression: without Firecrown_Factory, generation crashed whenever cuts were on (the
    final likelihood was rebuilt with filters, which need the factory)."""
    import pytest
    yaml_path = f'{Path(__file__).parent}/test.yaml'
    lk = generate(_no_factory(yaml_path), write_sacc=False)
    assert len(lk.get_data_vector()) == len(
        generate(parse_config(yaml_path), write_sacc=False).get_data_vector())
    # Cuts only in the likelihood need the factory's filters.
    with pytest.raises(ValueError, match='Without Firecrown_Factory'):
        generate(_no_factory(yaml_path, ignore_scale_cuts=True), write_sacc=False)


def test_use_sacc_without_factory_refuses_cuts_it_cannot_apply(tmp_path):
    """Regression: use_sacc without Firecrown_Factory silently ignored every scale cut."""
    import pytest
    yaml_path = f'{Path(__file__).parent}/test.yaml'
    paths = {}
    for name, general in (('full', dict(ignore_scale_cuts=True, ignore_scale_cuts_likelihood=True)),
                          ('cut', {})):
        config = parse_config(yaml_path)
        config['general'].update(general)
        paths[name] = config['fiducial_sacc_path'] = str(tmp_path / f'{name}.sacc')
        generate(config)
    with pytest.raises(ValueError, match='cannot apply scale cuts'):
        generate(_no_factory(yaml_path), use_sacc=sacc.Sacc.load_fits(paths['full']),
                 sacc_path=paths['full'])
    # A SACC already cut to the config is fine.
    S_cut = sacc.Sacc.load_fits(paths['cut'])
    lk = generate(_no_factory(yaml_path), use_sacc=S_cut, sacc_path=paths['cut'])
    assert len(lk.get_data_vector()) == len(S_cut.mean)
