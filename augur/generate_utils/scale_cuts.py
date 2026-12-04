"""Shared scale-cut steps used by every two-point probe and by ``use_sacc``.

For each tracer pair a probe calls, in order:

1. :func:`cut_policy` -- whether cuts apply to the data vector and to the likelihood;
2. :func:`check_cut_keys` -- the statistic block holds only keys augur reads;
3. :func:`ell_cut` or :func:`theta_cut` -- the pair's cut values;
4. :func:`cut_pair` -- the bins the data vector stores and the likelihood filter.

:func:`config_pairs` lists every pair the config names, across all statistics sections.
"""

from numbers import Real
import warnings

import numpy as np
import pyccl as ccl

from augur.generate_utils.sacc_interface import classify_data_type
from augur.generate_utils.tracers import get_tracers
from augur.utils.firecrown_interface import create_twopoint_filter

# Config sections that list two-point statistics, as key paths into the config.
TWO_POINT_SECTIONS = (('statistics',), ('statistics_real_space',), ('cmb_lensing', 'statistics'))

# Keys a statistic block may hold, by the space of its data type.
STAT_KEYS = {
    'harmonic': {'tracer_combs', 'ell_edges', 'lmax', 'kmax'},
    'real_space': {'tracer_combs', 'theta_edges', 'theta_min', 'theta_max', 'r_min', 'r_max',
                   'ell_for_xi'},
}

_RAD_TO_ARCMIN = 180.0 * 60.0 / np.pi


def cut_policy(config):
    """Return ``(cut_data_vector, cut_likelihood)`` from the ``general`` ignore flags."""
    general = config.get('general') or {}
    cut_dv = not general.get('ignore_scale_cuts', False)
    cut_lk = not general.get('ignore_scale_cuts_likelihood', False)
    if cut_dv and not cut_lk:
        raise ValueError("Cannot ignore scale cuts in likelihood while "
                         "applying them to the data vector.")
    return cut_dv, cut_lk


def check_cut_keys(stat_cfg, data_type):
    """Raise for keys augur does not read in a statistic block, e.g. a misspelled cut."""
    allowed = STAT_KEYS.get(classify_data_type(data_type))
    unknown = set(stat_cfg) - allowed if allowed is not None else set()
    if unknown:
        raise ValueError(f"Unknown key(s) {sorted(unknown)} for {data_type}; "
                         f"a {data_type} block takes {sorted(allowed)}.")


def config_pairs(config):
    """Every two-point pair the config lists, from all :data:`TWO_POINT_SECTIONS`.

    Returns ``{(data_type, tracer1, tracer2): (stat_cfg, comb)}`` with tracer names in SACC
    order. The flat ``statistics`` format (a bare ``tracer_combs``) is skipped.
    """
    pairs = {}
    for path in TWO_POINT_SECTIONS:
        section = config
        for key in path:
            section = (section or {}).get(key)
        if not section or 'tracer_combs' in section:
            continue
        for data_type, stat_cfg in section.items():
            check_cut_keys(stat_cfg, data_type)
            for comb in stat_cfg.get('tracer_combs', []):
                pairs[(data_type, *get_tracers(data_type, comb))] = (stat_cfg, comb)
    return pairs


def parse_ell_cuts(stat_cfg, comb, statistic=None):
    """``(lmax, kmax)`` for one pair; at most one of them may be set."""
    lmax = parse_combination_scale_cut(stat_cfg, 'lmax', comb, statistic=statistic)
    kmax = parse_combination_scale_cut(stat_cfg, 'kmax', comb, statistic=statistic)
    if lmax is not None and kmax is not None:
        raise ValueError('Cannot specify both lmax and kmax for scale cuts.')
    return lmax, kmax


def ell_cut(stat_cfg, data_type, comb, tracers, zmean, cosmo):
    """Upper ell cut of one pair from ``lmax`` or ``kmax``; None if neither is set.

    ``kmax`` [1/Mpc] becomes ``kmax * chi(z_mean)``. Galaxy-galaxy lensing and CMB x galaxy
    pairs use only their second tracer (the lens or galaxy sample); other pairs use the
    nearer tracer. ``zmean`` maps a tracer name to its mean redshift.
    """
    # TODO: lower cuts (lmin, perhaps kmin) from the config. cut_pair and the covariances
    #  handle them already; the top-hat and NaMaster windows still cover the first n bands.
    lmax, kmax = parse_ell_cuts(stat_cfg, comb, data_type)
    if kmax is None:
        return lmax
    lowered = data_type.lower()
    if lowered.startswith('cmb_convergence'):
        raise ValueError(f'kmax has no meaning for {data_type}; use lmax.')
    second_only = 'sheardensity' in lowered or lowered.startswith('cmbgalaxy')
    near = tracers[1:] if second_only else tracers
    a = 1.0 / (1.0 + np.array([zmean(t) for t in near]))
    return float(kmax * np.min(ccl.comoving_radial_distance(cosmo, a)))


def theta_cut(stat_cfg, data_type, comb, tracers=None, zmean=None, cosmo=None):
    """``(theta_min, theta_max)`` of one pair in arcmin; None where unset.

    Cuts come either as ``theta_min``/``theta_max`` [arcmin] or as ``r_min``/``r_max``
    [Mpc/h], converted with ``theta = (r / h) / chi(z_mean)`` at each tracer's mean redshift,
    keeping the more conservative angle: the largest ``theta_min`` and the smallest
    ``theta_max``. ``tracers``, ``zmean`` (tracer name -> mean redshift) and ``cosmo`` are
    needed only for ``r`` cuts.
    """
    has_theta = 'theta_min' in stat_cfg or 'theta_max' in stat_cfg
    has_r = 'r_min' in stat_cfg or 'r_max' in stat_cfg
    if has_theta and has_r:
        raise ValueError('Cannot specify both angular (theta) and comoving (r) scale cuts.')
    if not has_r:
        return tuple(parse_combination_scale_cut(stat_cfg, key, comb, statistic=data_type)
                     for key in ('theta_min', 'theta_max'))
    if cosmo is None or zmean is None or tracers is None:
        raise ValueError('A fiducial cosmology and tracer mean redshifts are required to '
                         'convert r (Mpc/h) scale cuts to angular scale cuts.')
    warnings.warn('Real-space r-based scale cuts are experimental and assume '
                  'the mean redshift of each tracer for the r→theta conversion.')
    h = float(cosmo['h'])
    chi = ccl.comoving_radial_distance(cosmo, 1.0 / (1.0 + np.array([zmean(t) for t in tracers])))
    cuts = []
    # The nearer tracer gives the larger angle: max for the lower cut, min for the upper.
    for key, conservative in (('r_min', np.max), ('r_max', np.min)):
        r = parse_combination_scale_cut(stat_cfg, key, comb, statistic=data_type)
        cuts.append(None if r is None else float(conservative((r / h) / chi)) * _RAD_TO_ARCMIN)
    return tuple(cuts)


def cut_pair(data_type, tracers, x, lower, upper, policy):
    """Apply one pair's cuts ``[lower, upper]`` (None: open) to its bin labels ``x``.

    Returns ``(keep, tp_filter)``: the mask of bins the data vector stores (all of them when
    its cuts are ignored; None when the pair is dropped from it) and the likelihood's
    firecrown filter (None when its cuts are ignored). A pair left with no bins is dropped
    with a warning; if the data vector still holds it, the filter sits above its last bin.
    """
    cut_dv, cut_lk = policy
    x = np.asarray(x, dtype=float)
    keep_all = np.ones(len(x), dtype=bool)
    if not cut_lk:
        return keep_all, None
    lo = 0.0 if lower is None else float(lower)
    hi = x[-1] if upper is None else float(upper)
    inside = (x >= lo) & (x <= hi)
    if not inside.any():
        warnings.warn(f'No bins of {data_type} {tuple(tracers)} survive the scale cuts; '
                      'dropping the pair.')
        if cut_dv:
            return None, None
        lo, hi = x[-1] + 1, x[-1] + 2
    tp_filter = create_twopoint_filter(data_type, *tracers, cut_low=lo, cut_high=hi)
    return (inside if cut_dv else keep_all), tp_filter


# Conservative pair-combination rule by cut type.
# For lower limits, conservative means larger threshold; for upper limits,
# conservative means smaller threshold.
_PAIR_CONSERVATIVE_REDUCER = {
    'lmax': min,
    'kmax': min,
    'theta_max': min,
    'r_max': min,
    'theta_min': max,
    'r_min': max,
}


def _normalize_combination(comb):
    """Normalize a tracer-combination object to a tuple."""
    try:
        return tuple(comb)
    except TypeError as exc:
        raise ValueError(f"Invalid tracer combination {comb!r}.") from exc


def _coerce_cut_value(value, key_name):
    """Convert a raw scale-cut value into ``float`` or ``None``."""
    if value is None:
        return None
    if isinstance(value, str):
        if value.strip().lower() == 'none':
            return None
        raise ValueError(
            f"{key_name} must be numeric, None, 'None', or a list of those values."
        )
    if not isinstance(value, Real):
        raise ValueError(
            f"{key_name} must be numeric, None, 'None', or a list of those values."
        )
    return float(value)


def _extract_bin_index(tracer_name):
    """Extract the numeric bin index from a tracer name.

    E.g., 'lens0' → 0, 'src1' → 1, 'lens_ia5' → 5.
    Returns None if the tracer name does not end with a digit.

    Parameters
    ----------
    tracer_name : str
        Tracer name like 'lens0', 'src1', etc.

    Returns
    -------
    int or None
        The trailing bin index, or None if not found.
    """
    # Extract trailing digits from the tracer name
    i = len(tracer_name) - 1
    while i >= 0 and tracer_name[i].isdigit():
        i -= 1
    if i == len(tracer_name) - 1:
        # No trailing digits
        return None
    return int(tracer_name[i + 1:])


def _config_tracer_names(statistic, comb):
    """Tracer names of a config bin pair, in config order (``lens`` before ``src``)."""
    tr1, tr2 = get_tracers(statistic, comb)
    # get_tracers returns galaxy_shearDensity pairs as (src, lens); the config lists (lens, src).
    return (tr2, tr1) if 'sheardensity' in statistic.lower() else (tr1, tr2)


# TODO: per-bin lists are ambiguous when their length equals len(tracer_combs), and index raw bin
#  numbers; replace them with a per-family dict, e.g. kmax: {lens: [...], src: [...]}.
def parse_combination_scale_cut(stat_cfg, key_name, comb, tracer_combs_key='tracer_combs',
                                statistic=None):
    """Resolve a scale-cut value for one tracer combination.

        The config value may be:
            - scalar (applies to all combinations),
            - ``None`` / ``'None'`` (no cut),
            - list with one entry per ``tracer_combs`` element (per-combination mode), or
            - list with one entry per tomographic bin (per-bin mode).

        In per-bin mode, the value for a pair ``(i, j)`` is computed from bin
        entries ``i`` and ``j`` using a conservative reducer:
            - ``max`` for lower limits (``theta_min``, ``r_min``),
            - ``min`` for upper limits (``lmax``, ``kmax``, ``theta_max``, ``r_max``).

        Per-bin mode supports both symmetric square grids and rectangular asymmetric
        grids where lens bins ≠ source bins. Tracer names are parsed to extract
        bin indices (e.g., ``lens0`` → index 0, ``src1`` → index 1).

    Parameters
    ----------
    stat_cfg : dict
        Per-statistic configuration block.
    key_name : str
        Name of the scale-cut key to parse.
    comb : sequence
        Current tracer combination (tuple of tracer names like ('lens0', 'src1')).
    tracer_combs_key : str
        Key holding tracer-combination definitions in ``stat_cfg``.
    statistic : str, optional
        SACC data type. If given, ``comb`` and the ``tracer_combs`` entries are bin-index
        pairs, as in the config, and are mapped to tracer names first.

    Returns
    -------
    float or None
        Parsed scale-cut value for this combination.
    """
    raw_value = stat_cfg.get(key_name, None)

    if isinstance(raw_value, list):
        tracer_combs = stat_cfg.get(tracer_combs_key, [])
        if statistic is not None:
            comb = _config_tracer_names(statistic, comb)
            tracer_combs = [_config_tracer_names(statistic, c) for c in tracer_combs]
        comb_norm = _normalize_combination(comb)

        # Mode 1: explicit per-combination list (legacy behaviour).
        if len(raw_value) == len(tracer_combs):
            tracer_combs_norm = [_normalize_combination(c) for c in tracer_combs]
            if comb_norm not in tracer_combs_norm:
                raise ValueError(
                    f"Tracer combination {comb!r} not found in {tracer_combs_key}."
                )
            raw_value = raw_value[tracer_combs_norm.index(comb_norm)]
        # Mode 2: per-bin list. Combine both bins conservatively.
        # Handle both symmetric (square grid) and asymmetric (rectangular grid) cases.
        elif len(comb_norm) == 2:
            # Try to extract bin indices from tracer names.
            tracer1_name, tracer2_name = comb_norm
            bin_idx1 = _extract_bin_index(tracer1_name)
            bin_idx2 = _extract_bin_index(tracer2_name)

            if bin_idx1 is None or bin_idx2 is None:
                raise ValueError(
                    f"Per-bin list mode for {key_name} could not extract bin indices "
                    f"from tracer names {comb!r}. Names must end with numeric indices."
                )

            # Determine grid structure from all tracer combinations.
            # Extract (tracer_name, bin_idx, family) tuples for all combinations.
            all_tracer_info = []
            for pair in tracer_combs:
                pair_norm = _normalize_combination(pair)
                if len(pair_norm) != 2:
                    continue
                for tracer_name in pair_norm:
                    bin_idx = _extract_bin_index(tracer_name)
                    if bin_idx is not None:
                        all_tracer_info.append((tracer_name,
                                                bin_idx,
                                                tracer_name[:-len(str(bin_idx))]))

            # Group by tracer family and extract unique bins per family.
            family_bins = {}
            family_order = []  # Track order of first appearance
            for tracer_name, bin_idx, family in all_tracer_info:
                if family not in family_bins:
                    family_bins[family] = set()
                    family_order.append(family)
                family_bins[family].add(bin_idx)

            # Compute expected per-bin list length for rectangular grid.
            expected_length = sum(len(family_bins[fam]) for fam in family_order)

            if len(raw_value) == expected_length:
                # Rectangular grid mode: values are organized by family.
                # Build offset mapping: family → starting index in per-bin list.
                family_offset = {}
                offset = 0
                for family in family_order:
                    family_offset[family] = offset
                    offset += len(family_bins[family])

                # Determine which family each tracer belongs to.
                tracer1_family = tracer1_name[:-len(str(bin_idx1))]
                tracer2_family = tracer2_name[:-len(str(bin_idx2))]

                # Look up values in per-bin list.
                if (tracer1_family not in family_offset or tracer2_family not in family_offset):
                    raise ValueError(
                        f"Tracer families {tracer1_family!r}, {tracer2_family!r} from {comb!r} "
                        f"not found in expected families {list(family_offset.keys())!r}."
                    )

                idx1 = family_offset[tracer1_family] + bin_idx1
                idx2 = family_offset[tracer2_family] + bin_idx2

                if idx1 >= len(raw_value) or idx2 >= len(raw_value):
                    raise ValueError(
                        f"Per-bin list for {key_name} has length {len(raw_value)}, "
                        f"but {comb!r} requires indices {idx1} and {idx2}."
                    )

                reducer = _PAIR_CONSERVATIVE_REDUCER.get(key_name, min)
                val_i = _coerce_cut_value(raw_value[idx1], key_name)
                val_j = _coerce_cut_value(raw_value[idx2], key_name)
                if val_i is None and val_j is None:
                    return None
                if val_i is None:
                    return val_j
                if val_j is None:
                    return val_i
                return reducer(val_i, val_j)
            elif len(raw_value) <= 2:
                # Small square grid: might be simple [binA, binB] indexing.
                if bin_idx1 >= len(raw_value) or bin_idx2 >= len(raw_value):
                    raise ValueError(
                        f"Per-bin list for {key_name} has length {len(raw_value)}, "
                        f"but {comb!r} requires indices {bin_idx1} and {bin_idx2}."
                    )
                reducer = _PAIR_CONSERVATIVE_REDUCER.get(key_name, min)
                val_i = _coerce_cut_value(raw_value[bin_idx1], key_name)
                val_j = _coerce_cut_value(raw_value[bin_idx2], key_name)
                if val_i is None and val_j is None:
                    return None
                if val_i is None:
                    return val_j
                if val_j is None:
                    return val_i
                return reducer(val_i, val_j)
            else:
                raise ValueError(
                    f"If {key_name} is a list, it must either have the same length as "
                    f"{tracer_combs_key} (per-combination mode, length {len(tracer_combs)}), "
                    f"or length matching the sum of unique bins per tracer family "
                    f"(per-bin rectangular mode, length {expected_length}). "
                    f"Got length {len(raw_value)}."
                )
        else:
            raise ValueError(
                f"If {key_name} is a list, it must either have the same length as "
                f"{tracer_combs_key} (per-combination mode) or represent per-bin cuts "
                "for 2-bin combinations."
            )

    return _coerce_cut_value(raw_value, key_name)
