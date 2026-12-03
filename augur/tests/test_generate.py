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
