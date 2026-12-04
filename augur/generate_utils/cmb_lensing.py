"""CMB lensing statistics for SACC generation.

This module adds harmonic-space CMB lensing auto- and cross-spectra to the
SACC data vector and builds matching firecrown ``TwoPoint`` statistics.
"""

import numpy as np
import warnings

from firecrown.likelihood import CMBConvergence, TwoPoint

from augur.generate_utils.sacc_interface import add_data_points
from augur.generate_utils.scale_cuts import check_cut_keys, cut_pair, cut_policy, ell_cut
from augur.generate_utils.tracers import get_tracers
from augur.utils.config_io import parse_array


def _beam_ell_max(cmb_cfg, default=10000.0):
    """Largest ell edge across the CMB statistics, used to span the unit beam."""
    ell_max = 0.0
    for stat_cfg in cmb_cfg.get('statistics', {}).values():
        if 'ell_edges' in stat_cfg:
            ell_max = max(ell_max, float(np.max(parse_array(stat_cfg['ell_edges']))))
    return ell_max if ell_max > 0 else default


def add_cmb_lensing(config, S, sources, dndz, cosmo):
    """
    Populate a SACC object with harmonic CMB-lensing data points.

    Parameters
    ----------
    config : dict
        Full Augur config dict (should contain ``cmb_lensing``).
    S : sacc.Sacc
        SACC object to populate.
    sources : dict
        Tracer-name → firecrown source mapping (updated in-place if a
        CMB-lensing tracer is added).
    dndz : dict
        Tracer-name → N(z) object mapping, used for ``kmax`` cuts on CMB x galaxy pairs.
    cosmo : pyccl.Cosmology
        Fiducial cosmology.

    Returns
    -------
    stats : list
        Firecrown TwoPoint statistics for CMB auto/cross terms.
    tp_filters : list
        TwoPoint filters encoding ell scale cuts.
    """
    cmb_cfg = config.get('cmb_lensing', None)
    if cmb_cfg is None:
        return [], []

    policy = cut_policy(config)

    # Firecrown (>=1.16) builds a CMBLensing field only from a SACC MapTracer
    # (spin-0, unit beam) and reads the source redshift from metadata['z_lss'];
    # an NZ tracer would be treated as a galaxy tomographic bin.
    z_source = cmb_cfg.get('z_source', 1100.0)
    if 'cmb_convergence' not in S.tracers:
        beam_ells = np.array([0.0, _beam_ell_max(cmb_cfg)])
        S.add_tracer(
            'Map', 'cmb_convergence', 0, beam_ells, np.ones_like(beam_ells),
            quantity='cmb_convergence', metadata={'z_lss': z_source},
        )
    if 'cmb_convergence' not in sources:
        sources['cmb_convergence'] = CMBConvergence(
            sacc_tracer='cmb_convergence', z_source=z_source,
        )

    stats = []
    tp_filters = []

    supported = {
        'cmb_convergence_cl',
        'cmbGalaxy_convergenceDensity_cl',
        'cmbGalaxy_convergenceShear_cl_e',
    }

    stat_keys = cmb_cfg.get('statistics', {})
    for key in stat_keys:
        if key not in supported:
            raise NotImplementedError(
                f"CMB lensing statistic '{key}' is not supported in Augur yet. "
                f"Supported keys are: {sorted(supported)}"
            )

        check_cut_keys(stat_keys[key], key)
        tracer_combs = stat_keys[key].get('tracer_combs', [])
        ell_edges = parse_array(stat_keys[key]['ell_edges'])
        ells = np.sqrt(ell_edges[:-1] * ell_edges[1:])

        for comb in tracer_combs:
            tr1, tr2 = get_tracers(key, comb)
            if tr2 not in sources:
                raise ValueError(
                    f"Tracer '{tr2}' needed for '{key}' is missing. "
                    "Ensure the matching sources/lenses section is defined."
                )

            lmax = ell_cut(stat_keys[key], key, comb, (tr1, tr2), lambda t: dndz[t].zav, cosmo)
            keep, tp_filter = cut_pair(key, (tr1, tr2), ells, None, lmax, policy)
            if keep is None:
                continue
            if tp_filter is not None:
                tp_filters.append(tp_filter)

            add_data_points(S, key, tr1, tr2, ells[keep], np.zeros(keep.sum()))
            stats.append(
                TwoPoint(
                    source0=sources[tr1],
                    source1=sources[tr2],
                    sacc_data_type=key,
                )
            )

    if len(stats) == 0:
        warnings.warn(
            "cmb_lensing section is present but produced no statistics. "
            "Check cmb_lensing.statistics and tracer_combs entries."
        )

    return stats, tp_filters
