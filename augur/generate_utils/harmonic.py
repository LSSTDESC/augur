"""Harmonic-space (C_ell) two-point statistics for SACC generation."""

import numpy as np
import sacc

from firecrown.likelihood import TwoPoint
from augur.generate_utils.sacc_interface import add_data_points
from augur.generate_utils.tracers import get_tracers
from augur.generate_utils.scale_cuts import check_cut_keys, cut_pair, cut_policy, ell_cut
from augur.utils.config_io import parse_array


def add_harmonic_two_point(config, S, sources, dndz, cosmo):
    """
    Populate a SACC object with harmonic-space (C_ell) two-point data points
    and build the corresponding firecrown ``TwoPoint`` statistics.

    Parameters
    ----------
    config : dict
        Full Augur config dict.
    S : sacc.Sacc
        SACC object to populate.
    sources : dict
        Tracer-name → firecrown source mapping.
    dndz : dict
        Tracer-name → N(z) object mapping.
    cosmo : pyccl.Cosmology
        Fiducial cosmology (needed for kmax → lmax conversion).

    Returns
    -------
    stats : list[TwoPoint]
        Firecrown TwoPoint statistics.
    tp_filters : list
        TwoPoint filters encoding scale cuts for the likelihood.
    """
    stat_cfg = config['statistics']
    stats = []
    tp_filters = []

    policy = cut_policy(config)
    bandpower = config['general'].get('bandpower_windows', 'None').lower()

    for key in stat_cfg:
        check_cut_keys(stat_cfg[key], key)
        tracer_combs = stat_cfg[key]['tracer_combs']
        ell_edges = parse_array(stat_cfg[key]['ell_edges'])
        ells = np.sqrt(ell_edges[:-1] * ell_edges[1:])  # geometric mean

        for comb in tracer_combs:
            tr1, tr2 = get_tracers(key, comb)
            lmax = ell_cut(stat_cfg[key], key, comb, (tr1, tr2), lambda t: dndz[t].zav, cosmo)
            keep, tp_filter = cut_pair(key, (tr1, tr2), ells, None, lmax, policy)
            if keep is None:
                continue
            if tp_filter is not None:
                tp_filters.append(tp_filter)
            ells_here = ells[keep]

            # Bandpower windows
            # TODO: one shared window builder for every probe: whole integer bands [lo, hi)
            #  (these exclude both edge ells and truncate the last band at its centre), windows
            #  for the kept bins rather than the first n (needed for lower cuts), and the
            #  NaMaster windows of the namaster branch.
            win = None
            if bandpower == 'tophat':
                ells_aux = np.arange(0, np.max(ells_here) + 1)
                wgt = np.zeros((len(ells_aux), len(ells_here)))
                for i in range(len(ells_here)):
                    in_win = (ells_aux > ell_edges[i]) & (ells_aux < ell_edges[i + 1])
                    wgt[in_win, i] = 1.0
                win = sacc.BandpowerWindow(ells_aux, wgt)
            elif bandpower == 'namaster':
                raise NotImplementedError(
                    "NaMaster bandpower windows not yet implemented in Augur generation."
                )
            add_data_points(S, key, tr1, tr2, ells_here, np.zeros(len(ells_here)), window=win)

            stats.append(
                TwoPoint(source0=sources[tr1], source1=sources[tr2],
                         sacc_data_type=key)
            )

    return stats, tp_filters
