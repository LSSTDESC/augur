"""Real-space (xi) two-point correlation functions for SACC generation.

This module provides infrastructure for adding real-space two-point
statistics (e.g. xi_+, xi_-, gamma_t, w(theta)) to a SACC data vector.

Scale cuts can be specified in terms of **theta** (arcmin) or **r** (comoving Mpc/h,
converted with the fiducial cosmology); see :func:`augur.generate_utils.scale_cuts.theta_cut`.
"""

import numpy as np
import sacc
import sacc.windows
import warnings

from firecrown.generators import LogLinearElls
from firecrown.likelihood import TwoPoint
from augur.generate_utils.scale_cuts import check_cut_keys, cut_pair, cut_policy, theta_cut
from augur.generate_utils.sacc_interface import add_data_points
from augur.generate_utils.tracers import get_tracers
from augur.utils.config_io import parse_array

# Plausible single-survey theta range (arcmin); values outside trigger a warning
_THETA_MIN_WARN = 0.1
_THETA_MAX_WARN = 1000.0

# --------------------------------------------------------------------------- #
#  Main entry point
# --------------------------------------------------------------------------- #


def add_real_space_two_point(config, S, sources, dndz, cosmo):
    """Populate a SACC object with real-space (xi) two-point data points.

    Reads the ``statistics_real_space`` block of the config, sets up angular
    bins (in arcmin), applies scale cuts, and writes placeholder zero-valued
    data together with ``TopHatWindow`` bin-edge metadata to the SACC.

    The ``TopHatWindow`` objects store the lower and upper edges (in arcmin)
    of each theta bin so that TJPCov can read exact bin edges from the SACC
    without needing to reconstruct them from centres.

    Optional per-statistic ``ell_for_xi`` config key
    (``minimum``, ``midpoint``, ``maximum``, ``n_log``) is forwarded to the
    Firecrown ``TwoPoint`` constructor as the ``interp_ells_gen`` parameter,
    controlling the intermediate Cl grid used for the Hankel transform.

    Parameters
    ----------
    config : dict
        Full Augur config dict (should contain ``statistics_real_space``).
    S : sacc.Sacc
        SACC object to populate.
    sources : dict
        Tracer-name → firecrown source mapping.
    dndz : dict
        Tracer-name → N(z) object mapping.
    cosmo : pyccl.Cosmology
        Fiducial cosmology.

    Returns
    -------
    stats : list
        Firecrown TwoPoint (real-space) statistics.
    tp_filters : list
        TwoPoint filters encoding angular scale cuts.
    """
    stat_cfg = config.get('statistics_real_space', None)
    if stat_cfg is None:
        return [], []

    warnings.warn(
        "Real-space two-point generation is experimental. "
        "Firecrown real-space TwoPoint factories may not yet be available "
        "for all data types."
    )
    policy = cut_policy(config)

    stats = []
    tp_filters = []

    for key in stat_cfg:
        check_cut_keys(stat_cfg[key], key)
        tracer_combs = stat_cfg[key]['tracer_combs']

        # Angular bins in arcmin
        theta_edges = parse_array(stat_cfg[key]['theta_edges'])  # arcmin
        theta_centers = np.sqrt(theta_edges[:-1] * theta_edges[1:])

        # Sanity-check theta range
        if np.any(theta_edges < _THETA_MIN_WARN) or np.any(theta_edges > _THETA_MAX_WARN):
            warnings.warn(
                f"Theta edges for '{key}' contain values outside the plausible "
                f"arcmin range [{_THETA_MIN_WARN}, {_THETA_MAX_WARN}]. "
                "Ensure theta_edges are specified in arcmin."
            )

        # ell grid for Cl→xi Hankel transform (configurable per statistic)
        ell_for_xi_cfg = stat_cfg[key].get('ell_for_xi', {})
        interp_ells_gen = (LogLinearElls(**ell_for_xi_cfg)
                           if ell_for_xi_cfg else LogLinearElls())

        for comb in tracer_combs:
            tr1, tr2 = get_tracers(key, comb)

            theta_min_cut, theta_max_cut = theta_cut(
                stat_cfg[key], key, comb, (tr1, tr2), lambda t: dndz[t].zav, cosmo)

            keep, tp_filter = cut_pair(key, (tr1, tr2), theta_centers,
                                       theta_min_cut, theta_max_cut, policy)
            if keep is None:
                continue
            if tp_filter is not None:
                tp_filters.append(tp_filter)
            theta_here = theta_centers[keep]
            lo_here = theta_edges[:-1][keep]
            hi_here = theta_edges[1:][keep]

            # Store per-bin TopHatWindow objects so TJPCov can read exact
            # bin edges from the SACC without reconstructing them from centres.
            windows = [sacc.windows.TopHatWindow(float(lo), float(hi))
                       for lo, hi in zip(lo_here, hi_here)]

            add_data_points(S, key, tr1, tr2, theta_here, np.zeros(len(theta_here)),
                            window=windows)

            stats.append(
                TwoPoint(source0=sources[tr1], source1=sources[tr2],
                         sacc_data_type=key,
                         interp_ells_gen=interp_ells_gen)
            )

    return stats, tp_filters
