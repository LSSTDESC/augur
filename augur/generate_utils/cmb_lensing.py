"""CMB lensing statistics for SACC generation.

This module adds harmonic-space CMB lensing auto- and cross-spectra to the
SACC data vector and builds matching firecrown ``TwoPoint`` statistics.
"""

import numpy as np
import warnings

# firecrown 1.16 re-exports CMBConvergence from firecrown.likelihood, 1.15 keeps
# it in the private _cmb submodule, and earlier versions expose it as
# firecrown.likelihood.cmb.
try:
    from firecrown.likelihood import CMBConvergence
except ImportError:
    try:
        from firecrown.likelihood._cmb import CMBConvergence
    except ImportError:
        from firecrown.likelihood.cmb import CMBConvergence
from firecrown.likelihood.two_point import TwoPoint

from augur.utils.firecrown_interface import create_twopoint_filter
from augur.utils.config_io import parse_array, bandpower_windows
from augur.generate_utils.harmonic import add_namaster_cl, band_ells
from augur.generate_utils.namaster import require_namaster


def _beam_ell_max(cmb_cfg, default=10000.0):
    """Largest ell edge across the CMB statistics, used to span the unit beam."""
    ell_max = 0.0
    for stat_cfg in cmb_cfg.get('statistics', {}).values():
        if 'ell_edges' in stat_cfg:
            ell_max = max(ell_max, float(np.max(parse_array(stat_cfg['ell_edges']))))
    return ell_max if ell_max > 0 else default


def add_cmb_lensing(config, S, sources, dndz, cosmo, namaster=None):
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
        Tracer-name → N(z) object mapping (unused for CMB lensing, but
        kept for API consistency).
    cosmo : pyccl.Cosmology
        Fiducial cosmology.
    namaster : NaMasterWorkspaces, optional
        NaMaster products for ``general.bandpower_windows: namaster``; built from
        ``config['surveys']`` if not given. Other window settings are not applied
        to CMB lensing yet.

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

    ignore_sc = config['general'].get('ignore_scale_cuts', False)
    ignore_sc_likelihood = config['general'].get('ignore_scale_cuts_likelihood', False)
    if not ignore_sc and ignore_sc_likelihood:
        raise ValueError(
            "Cannot ignore scale cuts in likelihood while "
            "applying them to the data vector."
        )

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

    namaster = (require_namaster(config, namaster, 'general.bandpower_windows: namaster')
                if bandpower_windows(config) == 'namaster' else None)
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

        tracer_combs = stat_keys[key].get('tracer_combs', [])
        ell_edges = parse_array(stat_keys[key]['ell_edges'])
        ells = band_ells(ell_edges, namaster)
        lmax_cfg = stat_keys[key].get('lmax', None)

        for comb in tracer_combs:
            if key == 'cmb_convergence_cl':
                if len(comb) != 0:
                    raise ValueError(
                        "For cmb_convergence_cl use empty tracer combinations: "
                        "tracer_combs: [[]]"
                    )
                tr1, tr2 = 'cmb_convergence', 'cmb_convergence'
            elif key == 'cmbGalaxy_convergenceDensity_cl':
                if len(comb) != 1:
                    raise ValueError(
                        "For cmbGalaxy_convergenceDensity_cl use single-bin combos, "
                        "e.g. [[0], [1], ...]"
                    )
                tr1, tr2 = 'cmb_convergence', f'lens{comb[0]}'
            elif key == 'cmbGalaxy_convergenceShear_cl_e':
                if len(comb) != 1:
                    raise ValueError(
                        "For cmbGalaxy_convergenceShear_cl_e use single-bin combos, "
                        "e.g. [[0], [1], ...]"
                    )
                tr1, tr2 = 'cmb_convergence', f'src{comb[0]}'
            else:
                raise RuntimeError("Unreachable CMB statistic branch")

            if tr2 not in sources:
                raise ValueError(
                    f"Tracer '{tr2}' needed for '{key}' is missing. "
                    "Ensure the matching sources/lenses section is defined."
                )

            ells_here = ells
            if lmax_cfg is not None and lmax_cfg != 'None':
                lmax = float(lmax_cfg)
                ells_here = ells[ells <= lmax]
                if len(ells_here) == 0:
                    raise ValueError(
                        f"lmax={lmax} removes all ell bins for {key} ({tr1}, {tr2})."
                    )

            if not ignore_sc_likelihood:
                tp_filters.append(
                    create_twopoint_filter(
                        key, tr1, tr2,
                        cut_low=float(ells_here[0]),
                        cut_high=float(ells_here[-1]),
                    )
                )

            if ignore_sc:
                ells_here = ells

            if namaster is not None:
                add_namaster_cl(S, namaster, key, tr1, tr2, ell_edges, len(ells_here))
            else:
                S.add_ell_cl(key, tr1, tr2, ells_here, np.zeros(len(ells_here)))
            stats.append(
                TwoPoint(
                    source0=sources[tr1],
                    source1=sources[tr2],
                    sacc_data_type=key,
                    normalize_window=namaster is None,
                )
            )

    if len(stats) == 0:
        warnings.warn(
            "cmb_lensing section is present but produced no statistics. "
            "Check cmb_lensing.statistics and tracer_combs entries."
        )

    return stats, tp_filters
