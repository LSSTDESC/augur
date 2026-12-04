import itertools
import logging
import os
import shutil
import tempfile
import warnings

import healpy as hp
import numpy as np
import pyccl as ccl
from astropy.io import fits
from tjpcov.covariance_gaussian_fsky import FourierGaussianFsky
from tjpcov.covariance_fourier_gaussian_nmt import FourierGaussianNmt
from tjpcov.covariance_fourier_ssc import FourierSSCHaloModel
from tjpcov.covariance_cluster_counts_gaussian import ClusterCountsGaussian as BaseClusterGaussian
from tjpcov.covariance_cluster_counts_ssc import ClusterCountsSSC as BaseClusterSSC
from augur.utils.config_io import parse_array
from augur.generate_utils.namaster import make_nmt_bin, tracer_probe, _cw_key

logger = logging.getLogger(__name__)


def get_noise_power(config, S, tracer_name, return_ndens=False):
    """ Returns noise power for tracer

    Parameters:
    ----------
    config : dict
        The dictinary containt the relevant two_point section of the config

    S : Sacc
        Sacc file containing all tracers

    tracer_name : str
        Tracer ID

    return_ndens : bool
        If `True` return the number density (in arcmin^-2)

    Returns:
    -------
    noise : float
       Noise power for Cls for that particular tracer. That is 1/nbar for
       number counts and e**2/nbar for weak lensing tracer.

    Note:
    -----
    The input number_densities are #/arcmin^2.
    """
    if 'src' not in tracer_name and 'lens' not in tracer_name:
        # Not a galaxy source/lens tracer; may be cluster or other (skip gracefully).
        if return_ndens:
            return 0.0, 0.0
        return 0.0

    nz_all = dict()
    nz_all['src'] = []
    nz_all['lens'] = []
    for tr in S.tracers:
        trobj = S.get_tracer(tr)
        # obtain some arbitrary number of bins
        prefix = tr.rstrip('0123456789')
        if prefix in nz_all:
            nz_all[prefix].append(trobj.nz)
    tracer_prefix = tracer_name.rstrip('0123456789')
    tracer_bin_str = tracer_name[len(tracer_prefix):]
    if tracer_bin_str == '':
        raise ValueError(
            f"Tracer name '{tracer_name}' must end with a bin index."
        )
    tracer_bin = int(tracer_bin_str)

    norm = dict()
    keyw, section = ('src', 'sources') if 'src' in tracer_name else ('lens', 'lenses')
    ndens = parse_array(config[section]['ndens'])
    nbins = len(nz_all[keyw])
    if ndens.ndim == 0:
        # Split between the tomographic bins
        if ndens <= 0:
            raise ValueError(f"ndens for {keyw} must be positive.")
        nz = np.array(nz_all[keyw])
        norm = np.sum(nz, axis=1)/np.sum(nz)
        ndens = float(ndens * norm[tracer_bin])
    elif ndens.ndim == (nbins,):
        # Individually-defined number densities for each tomographic bin
        if not np.all(ndens > 0):
            raise ValueError(f"ndens for {keyw} must be positive.")
        ndens = float(ndens[tracer_bin])
    else:
        raise ValueError(
            f"ndens for {section} must be a scalar or 1D array of length {nbins}."
        )

    nbar = ndens * (180 * 60 / np.pi) ** 2  # per steradian

    if 'src' in tracer_name:
        noise_power = config['sources']['ellipticity_error'] ** 2 / nbar
    elif 'lens' in tracer_name:
        noise_power = 1 / nbar
    else:
        logger.error("Cannot do error for source of kind %s.", tracer_prefix)
        raise NotImplementedError
    if return_ndens:
        return noise_power, ndens
    else:
        return noise_power


def get_cluster_noise_power(config, S, cluster_tracer_name, return_cluster_density=False):
    """
    Compute cluster shot noise (Poisson fluctuation noise) for TJPCov.

    Cluster counts have Poisson shot noise proportional to 1/N_cluster.
    TJPCov's ClusterCountsGaussian computes this automatically from redshift
    and richness bin definitions in the SACC tracer metadata.

    This function provides a placeholder interface for Augur to extract or
    configure cluster-specific noise parameters. Currently, TJPCov handles
    the full computation internally via the Halo Mass Function and Mass-Richness
    relation, so this mainly returns a flag indicating that cluster noise is
    handled separately.

    Parameters:
    -----------
    config : dict
        Augur configuration dictionary.
    S : sacc.Sacc
        SACC object containing cluster tracers.
    cluster_tracer_name : str
        Name of the cluster tracer (e.g., 'cluster_0').
    return_cluster_density : bool
        If True, also return an effective cluster density estimate.

    Returns:
    --------
    noise : float
        Placeholder noise value (TJPCov computes actual shot noise).
        Returns 0.0 as a signal that cluster noise is handled by TJPCov.
    cluster_density : float, optional
        Estimated cluster number density if return_cluster_density=True.
    """
    # Cluster noise is handled internally by TJPCov via ClusterCountsGaussian.
    # This function exists as an interface for future cluster-specific
    # configuration (e.g., if Augur needs to override TJPCov defaults).

    # tracer_obj = S.get_tracer(cluster_tracer_name)

    # Estimate cluster density if available from config
    cluster_density = config.get('cluster_counts', {}).get('ndens', 0.0)

    if return_cluster_density:
        return 0.0, cluster_density
    return 0.0


def get_cluster_properties(config, S):
    """
    Extract cluster tracer metadata and properties from SACC for TJPCov.

    TJPCov's ClusterCountsGaussian and ClusterCountsSSC extract
    cluster properties automatically via load_from_sacc(). This function
    provides a reference point for Augur to cross-check or override
    cluster-specific settings (e.g., min_halo_mass, has_mproxy).

    Parameters:
    -----------
    config : dict
        Augur configuration dictionary with optional cluster_counts section.
    S : sacc.Sacc
        SACC object with cluster tracers and data points.

    Returns:
    --------
    cluster_info : dict
        Dictionary with cluster metadata:
        - 'tracer_names': list of cluster tracer names in SACC
        - 'z_bins': list of (z_min, z_max) tuples
        - 'richness_bins': list of (log10_lambda_min, log10_lambda_max) tuples
        - 'survey_area': survey area in steradians
        - 'min_halo_mass': minimum mass for integration (from config or default 1e13)
    """
    cluster_info = {}

    # Find all cluster tracers and bin definitions
    # cluster_tracers = []
    z_bins = []
    richness_bins = []

    for tracer in S.tracers:
        tracer_obj = S.get_tracer(tracer)

        # Identify bin_z tracers
        if hasattr(tracer_obj, 'quantity') and tracer_obj.quantity == 'redshift':
            # Assuming tracer has (z_min, z_max) or similar metadata
            z_bins.append(tracer)

        # Identify richness/lambda bin tracers
        if hasattr(tracer_obj, 'quantity') and 'richness' in str(tracer_obj.quantity).lower():
            richness_bins.append(tracer)

        # Identify cluster data tracers (those in cluster_counts data points)
        # This is detected via SACC data type, done at covariance.py level

    cluster_info['z_bins'] = z_bins
    cluster_info['richness_bins'] = richness_bins
    cluster_info['min_halo_mass'] = config.get('cluster_counts', {}).get('min_halo_mass', 1e13)
    cluster_info['has_mproxy'] = config.get('cluster_counts', {}).get('has_mproxy', True)

    # Extract survey area from survey tracer or assume full sky
    survey_area = 4 * np.pi  # Full sky in steradians
    for tracer in S.tracers:
        tracer_obj = S.get_tracer(tracer)
        if hasattr(tracer_obj, 'quantity') and tracer_obj.quantity == 'survey_area':
            survey_area = tracer_obj.scale  # If SACC stores it as a scale factor
            break

    cluster_info['survey_area'] = survey_area

    return cluster_info


def get_gaus_cov(S, lk, cosmo, fsky, config):
    """
    Basic implementation of Gaussian covariance using the mode-counting formula
    and fsky approximation. Assumes that all ell-edges are the same for (3x)2pt
    statistics and uniform bin-widths in ell.

    Parameters:
    -----------
    S : Sacc
        Sacc object containing the data-vector for which we want the covariance
    lk : firecrown.likelihood
        Likelihood object containing the statistics for which we want to compute
        the covariance matrix.
    cosmo : ccl.Cosmology object
        Fiducial cosmology in which to evaluate the covariance matrix.
    fsky : float
        Fraction of the sky observed.
    config : dict
        Configuration dictionary

    Returns:
    --------
    cov_all : np.ndarray
        Numpy array containing the covariance matrix.
    """
    # Initialize big matrix
    cov_all = np.zeros((len(S.data), len(S.data)))

    # Merge ell_edges from all harmonic-space config sections:
    # standard galaxy statistics and CMB lensing statistics.
    ell_edges_by_stat = {}
    for stat_name, stat_cfg in config.get('statistics', {}).items():
        ell_edges_by_stat[stat_name] = parse_array(stat_cfg['ell_edges'])
    cmb_stats = config.get('cmb_lensing', {}).get('statistics', {})
    for stat_name, stat_cfg in cmb_stats.items():
        ell_edges_by_stat[stat_name] = parse_array(stat_cfg['ell_edges'])

    # CMB convergence noise (reconstruction noise floor)
    cmb_noise_cl = load_noise_cl(config.get('cmb_lensing', {}).get('noise_cl', 0.0),
                                 'cmb_lensing.noise_cl')

    def _noise_between(tr_a_name, tr_b_name, ells):
        """Uncorrelated noise term N_ab (non-zero only for auto-tracer pairs)."""
        if tr_a_name != tr_b_name:
            return 0.0
        # CMB convergence reconstruction noise
        if tr_a_name == 'cmb_convergence':
            return cmb_noise_cl(ells)
        return get_noise_power(config, S, tr_a_name)

    # Loop over statistic in the likelihood (assuming 3x2pt so far)
    for i, myst1 in enumerate(lk.statistics):
        myst1 = myst1.statistic
        tr1_name = myst1.source0.sacc_tracer
        tr2_name = myst1.source1.sacc_tracer
        tr1 = myst1.source0.tracers[0].ccl_tracer  # Pulling out the tracers
        tr2 = myst1.source1.tracers[0].ccl_tracer
        ell12 = myst1.ells
        # Loop over upper-triangle and fill lower-triangle by symmetry
        for j in range(i, len(lk.statistics)):
            myst2 = lk.statistics[j]
            myst2 = myst2.statistic
            tr3_name = myst2.source0.sacc_tracer
            tr4_name = myst2.source1.sacc_tracer
            tr3 = myst2.source0.tracers[0].ccl_tracer
            tr4 = myst2.source1.tracers[0].ccl_tracer
            ell34 = myst2.ells
            # Assuming that everything has the same ell-edges and we are just changing the length
            # TODO update this for a more general case
            if len(ell34) < len(ell12):
                ells_here = ell34
                stat_here = myst2.sacc_data_type
            else:
                ells_here = ell12
                stat_here = myst1.sacc_data_type
            # Get the necessary Cls
            cls13 = ccl.angular_cl(cosmo, tr1, tr3, ells_here)
            cls24 = ccl.angular_cl(cosmo, tr2, tr4, ells_here)
            cls14 = ccl.angular_cl(cosmo, tr1, tr4, ells_here)
            cls23 = ccl.angular_cl(cosmo, tr2, tr3, ells_here)

            # Add uncorrelated noise (shot/shape) terms for auto-tracer pairs:
            # C_ab -> C_ab + N_ab, where N_ab != 0 only if a == b.
            cls13 += _noise_between(tr1_name, tr3_name, ells_here)
            cls24 += _noise_between(tr2_name, tr4_name, ells_here)
            cls14 += _noise_between(tr1_name, tr4_name, ells_here)
            cls23 += _noise_between(tr2_name, tr3_name, ells_here)

            # Normalization factor
            dell = np.diff(ell_edges_by_stat[stat_here])[:len(ells_here)]
            norm = dell*(2*ells_here+1)*fsky
            cov_here = cls13*cls24 + cls14*cls23
            cov_here /= norm
            # The following lines only work if the ell-edges are constant across the probes
            # and we just vary the length
            n_ells = min(len(ell12), len(ell34))
            # Use the sacc indices to write the matrix in the correct order
            cov_all[myst1.sacc_indices[:n_ells], myst2.sacc_indices[:n_ells]] = cov_here[:n_ells]
            cov_all[myst2.sacc_indices[:n_ells], myst1.sacc_indices[:n_ells]] = cov_here[:n_ells]
    return cov_all


def get_SRD_cov(config, S):
    """
    Read covariance file from SRD v1:
    https://github.com/LSSTDESC/Requirements/tree/master/forecasting/WL-LSS-CL/cov

    Parameters:
    -----------
    config : dict
        Dictionary containing the relevant two_point section of the config.
    S : sacc.Sacc
        Sacc object containing the data vector for which to compute the covariance.

    Returns:
    --------
    cov_all : np.ndarray
        Numpy array containing the SRD covariance matrix with the relevant shape as established
        by the input sacc file S.
    """
    if 'SRD_cov_path' not in config.keys():
        raise ValueError('SRD_cov_path is needed to use SRD covariance.')
    cov_in = np.load(config['SRD_cov_path'])
    ncls = 20
    # Data combinations for Y1 as per SRD v1
    data_combs_y1 = [('src0', 'src0'), ('src0', 'src1'), ('src0', 'src2'), ('src0', 'src3'),
                     ('src0', 'src4'), ('src1', 'src1'), ('src1', 'src2'), ('src1', 'src3'),
                     ('src1', 'src4'), ('src2', 'src2'), ('src2', 'src3'), ('src2', 'src4'),
                     ('src3', 'src3'), ('src3', 'src4'), ('src4', 'src4'),
                     ('src2', 'lens0'), ('src3', 'lens0'), ('src4', 'lens0'),
                     ('src3', 'lens1'), ('src4', 'lens1'), ('src4', 'lens2'),
                     ('src4', 'lens3'), ('lens0', 'lens0'), ('lens1', 'lens1'),
                     ('lens2', 'lens2'), ('lens3', 'lens3'), ('lens4', 'lens4')]
    # Data combinations for Y10 as per SRD v1
    data_combs_y10 = [('src0', 'src0'), ('src0', 'src1'), ('src0', 'src2'), ('src0', 'src3'),
                      ('src0', 'src4'), ('src1', 'src1'), ('src1', 'src2'), ('src1', 'src3'),
                      ('src1', 'src4'), ('src2', 'src2'), ('src2', 'src3'), ('src2', 'src4'),
                      ('src3', 'src3'), ('src3', 'src4'), ('src4', 'src4'),
                      ('src1', 'lens0'), ('src2', 'lens0'), ('src3', 'lens0'), ('src4', 'lens0'),
                      ('src1', 'lens1'), ('src2', 'lens1'), ('src3', 'lens1'), ('src4', 'lens1'),
                      ('src2', 'lens2'), ('src3', 'lens2'), ('src4', 'lens2'),
                      ('src2', 'lens3'), ('src3', 'lens3'), ('src4', 'lens3'),
                      ('src2', 'lens4'), ('src3', 'lens4'), ('src4', 'lens4'),
                      ('src3', 'lens5'), ('src4', 'lens5'),
                      ('src3', 'lens6'), ('src4', 'lens6'),
                      ('src3', 'lens7'), ('src4', 'lens7'),
                      ('src4', 'lens8'),
                      ('src4', 'lens9'),
                      ('lens0', 'lens0'), ('lens1', 'lens1'), ('lens2', 'lens2'),
                      ('lens3', 'lens3'), ('lens4', 'lens4'), ('lens5', 'lens5'),
                      ('lens6', 'lens6'), ('lens7', 'lens7'), ('lens8', 'lens8'),
                      ('lens9', 'lens9')]

    if 'Y10' in config['SRD_cov_path']:
        data_combs = data_combs_y10
    else:
        data_combs = data_combs_y1

    cov_sacc_all = np.zeros((len(S.mean), len(S.mean)))
    for i, comb1 in enumerate(data_combs):
        dtype_here1 = S.get_data_types(tracers=comb1)[0]
        inds1 = S.indices(data_type=dtype_here1, tracers=comb1)
        for j, comb2 in enumerate(data_combs):
            dtype_here2 = S.get_data_types(tracers=comb2)[0]
            inds2 = S.indices(data_type=dtype_here2, tracers=comb2)
            inds_all = np.meshgrid(inds1, inds2)
            cov_sacc_all[inds_all[0].T, inds_all[1].T] = cov_in[ncls*i:ncls*i+len(inds1),
                                                                ncls*j:ncls*j+len(inds2)]
    return cov_sacc_all


def load_noise_cl(spec, where='noise_cl'):
    """
    Noise power spectrum from a config entry.

    Parameters
    ----------
    spec : float, str or dict
        A number (white noise); a text file whose first two columns are ell and
        N_ell; or ``{file: path, column: 1, ell_column: 0}`` to pick the columns,
        e.g. ``column: 7`` (minimum-variance N_L^kk) for the Simons Observatory
        lensing-noise files. ``.csv`` files are read as comma-separated.
    where : str
        Config location, for error messages.

    Returns
    -------
    callable
        ``noise(ell)``: the number, or the file's column interpolated linearly in
        ell and held at its end values outside the file's range.
    """
    try:
        value = float(spec)
    except (TypeError, ValueError):
        pass
    else:
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{where} must be a non-negative number, got {spec!r}.")
        return lambda ell: value

    if isinstance(spec, (str, os.PathLike)):
        spec = {'file': spec}
    if not isinstance(spec, dict) or 'file' not in spec \
            or set(spec) - {'file', 'column', 'ell_column'}:
        raise ValueError(
            f"{where} must be a number, a file path or {{file, column, ell_column}}; "
            f"got {spec!r}."
        )
    path = os.fspath(spec['file'])
    table = np.loadtxt(path, delimiter=',' if path.endswith('.csv') else None, ndmin=2)
    ell_in = table[:, int(spec.get('ell_column', 0))]
    nl_in = table[:, int(spec.get('column', 1))]
    if np.any(np.diff(ell_in) <= 0) or not np.all(np.isfinite(nl_in)) or np.any(nl_in < 0):
        raise ValueError(f"{where}: {path} needs increasing ell and finite, non-negative noise.")

    def noise(ell):
        if np.max(ell) > ell_in[-1]:
            warnings.warn(f"{where}: {path} stops at ell = {ell_in[-1]:g}; holding its last "
                          f"value up to ell = {np.max(ell):g}.")
        return np.interp(ell, ell_in, nl_in)
    return noise


def _set_cmb_noise(calc, ells):
    """
    Give a TJPCov calculator Augur's CMB-lensing noise, ``tjpcov.cmb_noise``.

    TJPCov has no CMB-lensing noise and caches its tracer info on first use, so the
    cached noise dict is filled in place, on the ells the calculator uses. Returns
    the noise and coupled-noise dicts.
    """
    with warnings.catch_warnings():
        # Augur never stores n_ell_coupled in the SACC; TJPCovNmt sets it instead.
        warnings.filterwarnings('ignore', message='Missing n_ell_coupled')
        _, noise, noise_coupled = calc.get_tracer_info(return_noise_coupled=True)
    cmb_noise = load_noise_cl(calc.config['tjpcov'].get('cmb_noise', 0.0), 'cmb_lensing.noise_cl')
    sacc_file = calc.io.get_sacc_file()
    for tracer in sacc_file.tracers:
        if getattr(sacc_file.get_tracer(tracer), 'quantity', None) == 'cmb_convergence':
            noise[tracer] = cmb_noise(ells)
    return noise, noise_coupled


class TJPCovGaus(FourierGaussianFsky):
    """
    TJPCov's ``FourierGaussianFsky`` with Augur's ell binning and CMB-lensing noise.
    """

    def __init__(self, config):
        super().__init__(config)
        _set_cmb_noise(self, self.get_binning_info()[0])

    def get_binning_info(self):
        ell_eff = self.get_ell_eff()
        if 'ell_edges' not in self.config['tjpcov']['binning_info'].keys():
            raise ValueError(
                "`tjpcov.binning_info.ell_edges` must be defined in the configuration "
                "when using TJPCov with Augur."
            )
        ell_edges = self.config['tjpcov']['binning_info']['ell_edges']
        ell_min = np.min(ell_edges)
        ell_max = np.max(ell_edges)
        nbpw = int(ell_max - ell_min)
        ell = np.linspace(ell_min, ell_max, nbpw+1).astype(np.int32)
        return ell, ell_eff, ell_edges


def _has_field(tracer_name):
    try:
        tracer_probe(tracer_name)
    except ValueError:
        return False
    return True


# NaMaster's coupling-coefficient selection (src/utils.c): index into
# (xi00, xi02, xi22p, xi22m, -xi22m, 0) for one component term of a block.
_XI_NAMES = ('XI00', 'XI02', 'XI22P', 'XI22M')
_COVAR_INDICES = (1, 3, 2, 5, 2, 1, 5, 2, 3, 5, 1, 3, 5, 3, 2, 1)


def _coupling_index(nma, nmb, ia1, ib1, ia2, ib2):
    if nma == 1 and nmb == 1:
        return 0
    if nma == 1:
        return 0 if ib1 == ib2 else 5
    if nmb == 1:
        return 0 if ia1 == ia2 else 5
    return _COVAR_INDICES[ib2 + 2 * ia2 + 4 * (ib1 + 2 * ia1)]


def _pair_index(na, nc, nb, nd, ia1, ia2, ic1, ic2, ib1, ib2, id1, id2):
    i1 = _coupling_index(na, nc, ia1, ic1, ia2, ic2)
    i2 = _coupling_index(nb, nd, ib1, id1, ib2, id2)
    pair = {i1, i2}
    if pair == {0}:
        return 0
    if pair == {0, 1}:
        return 1
    if pair == {1}:
        return 2
    if pair == {2, 3}:
        return 3
    if pair in ({2}, {3}):
        return 4
    return 5


def nmt_gaussian_covariance(xi, spins, cl_ac, cl_ad, cl_bc, cl_bd, bins, inv_a, inv_b):
    """
    ``pymaster.gaussian_covariance`` (decoupled bandpowers) as matrix products.

    NaMaster sums its coupling coefficients over every multipole pair of every band
    pair in a scalar loop; each term here is the bilinear form ``(B u) xi (B v)^T``
    for binning matrix ``B``, which BLAS does an order of magnitude faster.

    Parameters
    ----------
    xi : dict
        ``{'1122': [xi00, xi02, xi22p, xi22m], '1221': [...]}``, each (lmax+1)^2,
        as stored in a covariance workspace file.
    spins : sequence of int
        Spins of fields a, b, c, d (block of C_ab with C_cd).
    cl_ac, cl_ad, cl_bc, cl_bd : array
        Coupled-and-normalised spectra, as for ``pymaster.gaussian_covariance``.
    bins : array
        Binning matrix, (n_bands, lmax+1).
    inv_a, inv_b : array
        Inverse binned mode-coupling matrices of C_ab and C_cd.
    """
    na, nb, nc, nd = (2 if s else 1 for s in spins)
    nband = bins.shape[0]
    cls = {'ac': cl_ac, 'ad': cl_ad, 'bc': cl_bc, 'bd': cl_bd}
    left = {}

    def term(half, k, u, iu, v, iv):
        """sum_{la, lb} B[:, la] B[:, lb] xi_k(la, lb) u(la) v(lb)"""
        if k == 5 or not cls[u][iu].any() or not cls[v][iv].any():
            return 0.
        sign, k = (-1., 3) if k == 4 else (1., k)
        key = (half, k, u, iu)
        if key not in left:
            left[key] = (bins * cls[u][iu]) @ xi[half][k]
        return sign * (left[key] * cls[v][iv]) @ bins.T

    cov = np.zeros((nband, na * nb, nband, nc * nd))
    for ia, ib, ic, id_ in itertools.product(range(na), range(nb), range(nc), range(nd)):
        acc = np.zeros((nband, nband))
        for iap, ibp, icp, idp in itertools.product(range(na), range(nb), range(nc), range(nd)):
            ac, bd = icp + nc * iap, idp + nd * ibp
            k = _pair_index(na, nc, nb, nd, ia, iap, ic, icp, ib, ibp, id_, idp)
            acc += 0.5 * (term('1122', k, 'ac', ac, 'bd', bd) + term('1122', k, 'bd', bd, 'ac', ac))
            ad, bc = idp + nd * iap, icp + nc * ibp
            k = _pair_index(na, nd, nb, nc, ia, iap, id_, idp, ib, ibp, ic, icp)
            acc += 0.5 * (term('1221', k, 'ad', ad, 'bc', bc) + term('1221', k, 'bc', bc, 'ad', ad))
        cov[:, ib + nb * ia, :, id_ + nd * ic] = acc
    cov = cov.reshape(nband * na * nb, nband * nc * nd)
    return inv_a @ cov @ inv_b.T


class TJPCovNmt(FourierGaussianNmt):
    """
    TJPCov's ``FourierGaussianNmt`` using a :class:`NaMasterWorkspaces` object.

    Fields, workspaces and covariance workspaces come from ``namaster``, where they
    are computed once and shared with the bandpower windows, instead of being
    rebuilt or re-read from disk for every block.

    Noise enters as coupled noise (the noise pseudo-C_ell on the tracer's mask):
    ``tjpcov.noise_coupled[tracer]`` (anything :func:`load_noise_cl` reads) where
    given, else the white-noise value ``N * mean(mask**2)``, which gives exactly
    TJPCov's uncoupled-noise covariance.

    Blocks whose covariance workspace has a file (``namaster.cw_files``) are computed
    here, with each fiducial C_ell computed once and :func:`nmt_gaussian_covariance`;
    the rest go to TJPCov.

    TJPCov saves each block to its output directory and reloads it by tracer name
    on later runs, so unless an ``outdir`` is given this class uses a temporary
    directory removed by :meth:`cleanup` (or on leaving a ``with`` block).

    Parameters
    ----------
    config : dict
        TJPCov config ``{'tjpcov': {...}}``, as built for :class:`TJPCovGaus`.
    namaster : NaMasterWorkspaces
        Shared NaMaster products. Every mask used must have a file.
    ell_edges : array_like
        Band edges shared by every harmonic statistic in the SACC.
    """

    def __init__(self, config, namaster, ell_edges):
        tj = dict(config['tjpcov'])
        footprint = namaster.footprint
        names = {t: footprint.tracer_mask_name(t)
                 for t in tj['sacc_file'].tracers if _has_field(t)}
        tj['mask_names'] = names
        tj['mask_file'] = {t: footprint.mask(n) for t, n in names.items()}
        tj['binning_info'] = make_nmt_bin(ell_edges, namaster.lmax)
        given = dict(tj.get('noise_coupled') or {})
        unknown = sorted(set(given) - set(names))
        if unknown:
            raise ValueError(f"cov_options.noise_coupled names {unknown}, which are not "
                             f"NaMaster tracers of the SACC ({sorted(names)}).")
        self._tmpdir = None
        if tj.get('outdir') is None:
            self._tmpdir = tj['outdir'] = tempfile.mkdtemp(prefix='augur_tjpcov_')
        try:
            super().__init__(dict(config, tjpcov=tj))
            self.namaster = namaster
            self.ell_edges = np.asarray(ell_edges, dtype=float)
            self._concise_sacc = None
            self._check_all_bands()
            self._ells = np.arange(namaster.lmax + 1)
            self._cls, self._xis, self._inv_mcm = {}, {}, {}
            bins = self.binning_info
            self._bins = np.zeros((bins.get_n_bands(), self._ells.size))
            for b in range(bins.get_n_bands()):
                self._bins[b, bins.get_ell_list(b)] = bins.get_weight_list(b)

            ells = np.arange(namaster.lmax + 1)
            noise, coupled = _set_cmb_noise(self, ells)
            for tracer, mask_name in names.items():
                if tracer in given:
                    where = f"cov_options.noise_coupled.{tracer}"
                    coupled[tracer] = load_noise_cl(given[tracer], where)(ells)
                else:
                    coupled[tracer] = noise[tracer] * footprint.mean_overlap(mask_name,
                                                                             mask_name)
        except BaseException:
            self.cleanup()
            raise

    def _check_all_bands(self):
        """TJPCov reshapes every block with the band count of the first pair."""
        sacc_file = self.io.get_sacc_file()
        nbands = self.ell_edges.size - 1
        for dtype in sacc_file.get_data_types():
            for comb in sacc_file.get_tracer_combinations(data_type=dtype):
                if not all(t in self.mask_names for t in comb):
                    continue
                n = len(sacc_file.indices(data_type=dtype, tracers=comb))
                if n != nbands:
                    raise ValueError(
                        f"{dtype} {comb} has {n} bandpowers in the SACC but the NaMaster "
                        f"binning has {nbands}. The NaMaster covariance needs every band "
                        "stored for every pair (general.ignore_scale_cuts: True); scale "
                        "cuts are then applied by the likelihood filters."
                    )

    def get_fields_dict(self, tracer_names, cache=None, masks=None, **kwargs):
        names = self.get_mask_names_dict(tracer_names)
        spins = self.get_tracers_spin_dict(tracer_names)
        return {i: self.namaster.field(names[i], spins[i]) for i in range(1, 5)}

    def get_workspaces_dict(self, tracer_names, bins, cache=None, fields=None, masks=None,
                            **kwargs):
        names = self.get_mask_names_dict(tracer_names)
        overlap = self.namaster.footprint.mean_overlap
        workspaces = {}
        for i in (12, 34, 13, 23, 14, 24):
            a, b = divmod(i, 10)
            if i not in (12, 34) and overlap(names[a], names[b]) == 0:
                workspaces[i] = None  # TJPCov's convention for non-overlapping masks
            else:
                workspaces[i] = self.namaster.workspace(tracer_names[a], tracer_names[b],
                                                        self.ell_edges)
        return workspaces

    def get_covariance_workspace(self, f1, f2, f3, f4, m1, m2, m3, m4, **kwargs):
        return self.namaster.covariance_workspace_from_masks(m1, m2, m3, m4)

    def get_sacc_with_concise_dtypes(self):
        # TJPCov copies the whole SACC for every block; one copy is enough.
        if self._concise_sacc is None:
            self._concise_sacc = super().get_sacc_with_concise_dtypes()
        return self._concise_sacc

    def angular_cl(self, tracer1, tracer2):
        """Fiducial C_ell of two tracers on every multipole, computed once."""
        key = tuple(sorted((tracer1, tracer2)))
        if key not in self._cls:
            tracers = self.get_tracer_info()[0]
            self._cls[key] = ccl.angular_cl(self.get_cosmology(), tracers[key[0]],
                                            tracers[key[1]], self._ells)
        return self._cls[key]

    def _xi(self, mask_names):
        """Coupling coefficients of a covariance workspace, from its file (or None)."""
        key = _cw_key(*mask_names)
        if key not in self._xis:
            path, xi = self.namaster.cw_files.get(key), None
            if path is not None:
                with fits.open(path) as hdul:
                    names = {h.name for h in hdul}
                    if all(f'{n}_1221' in names for n in _XI_NAMES):
                        xi = {half: [np.array(hdul[f'{n}_{half}'].data, dtype=np.float64)
                                     for n in _XI_NAMES] for half in ('1122', '1221')}
            self._xis[key] = xi
        return self._xis[key]

    def _inverse_mcm(self, w):
        """Inverse binned mode-coupling matrix of ``w``, from decoupling unit bandpowers."""
        if id(w) not in self._inv_mcm:
            ncls, nband = w.wsp.ncls, self._bins.shape[0]
            inv = np.zeros((ncls * nband, ncls * nband))
            for b, c in itertools.product(range(nband), range(ncls)):
                unit = np.zeros((ncls, self._ells.size))
                unit[c] = self._bins[b] > 0  # bins to 1 in band b (weights sum to 1)
                inv[:, ncls * b + c] = w.decouple_cell(unit).T.ravel()
            self._inv_mcm[id(w)] = (w, inv)  # holding w keeps its id unique
        return self._inv_mcm[id(w)][1]

    def get_covariance_block(self, tracer_comb1, tracer_comb2, use_coupled_noise=True,
                             coupled=False, cache=None, clobber=False):
        tr = dict(zip((1, 2, 3, 4), (*tracer_comb1, *tracer_comb2)))
        mn = self.get_mask_names_dict(tr)
        xi = self._xi([mn[i] for i in range(1, 5)])
        if xi is None or coupled or cache or not use_coupled_noise:
            return super().get_covariance_block(tracer_comb1, tracer_comb2, use_coupled_noise,
                                                coupled, cache, clobber)
        # As FourierGaussianNmt.get_covariance_block, with coupled noise.
        s = self.get_tracers_spin_dict(tr)
        m = self.get_masks_dict(tr, {})
        w = self.get_workspaces_dict(tr, self.binning_info)
        noise = self.get_tracer_info(return_noise_coupled=True)[2]
        cl_cov, signal = {}, False
        for i in (13, 24, 14, 23):
            a, b = divmod(i, 10)
            cl = np.zeros((self.get_tracer_comb_ncell((tr[a], tr[b])), self._ells.size))
            nl = np.zeros_like(cl)
            cl[0] = self.angular_cl(tr[a], tr[b])
            signal |= bool(cl[0].any())
            if tr[a] == tr[b]:
                nl[0] = nl[-1] = noise[tr[a]]
                if s[a] == 2:
                    nl[0, :2] = nl[-1, :2] = 0
            cl_cov[i] = self.get_cl_for_cov(cl, nl, m[a], m[b], w[i], nl_is_cp=True)
        if not signal:
            nbpw = self.get_nbpw()
            return np.zeros((self.get_tracer_comb_ncell(tracer_comb1) * nbpw,
                             self.get_tracer_comb_ncell(tracer_comb2) * nbpw))
        return nmt_gaussian_covariance(xi, [s[i] for i in range(1, 5)], cl_cov[13], cl_cov[14],
                                       cl_cov[23], cl_cov[24], self._bins,
                                       self._inverse_mcm(w[12]), self._inverse_mcm(w[34]))

    def missing_cls(self, pairs):
        """Tracer pairs whose C_ell the blocks of ``pairs`` need and that are not yet computed."""
        need = set()
        for comb1, comb2 in pairs:
            t1, t2, t3, t4 = (*comb1, *comb2)
            need |= {tuple(sorted(p)) for p in ((t1, t3), (t2, t4), (t1, t4), (t2, t3))}
        return sorted(need - set(self._cls))

    def precompute(self, pairs):
        """
        Build every workspace, covariance workspace, coupling coefficient and inverse
        coupling matrix needed by ``pairs``.

        Call this before forking workers, which would otherwise each build (and
        discard) their own copies.
        """
        self.get_sacc_with_concise_dtypes()
        for comb1, comb2 in pairs:
            tracer_names = dict(zip((1, 2, 3, 4), (*comb1, *comb2)))
            if all(t in self.mask_names for t in tracer_names.values()):
                w = self.get_workspaces_dict(tracer_names, self.binning_info)
                names = [self.get_mask_names_dict(tracer_names)[i] for i in range(1, 5)]
                self.namaster.covariance_workspace_from_masks(*names)
                if self._xi(names) is not None:
                    self._inverse_mcm(w[12])
                    self._inverse_mcm(w[34])

    def cleanup(self):
        """Remove the temporary output directory, if this object made one."""
        if self._tmpdir is not None:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.cleanup()


class TJPCovSSC(FourierSSCHaloModel):
    """
    TJPCov's halo-model super-sample covariance of the galaxy C_ell.

    With ``namaster``, sigma2_B comes from the power spectrum of the masks as NaMaster
    uses them (apodized), computed once per pair of mask products. Without it, sigma2_B
    is that of a disc with ``tjpcov.fsky`` (TJPCov's FourierSSCHaloModelFsky).

    Blocks are TJPCov's, but its halo-model trispectrum (CCL's
    ``halomod_Tk3D_SSC_linear_bias``) is rebuilt here from two response terms computed
    once, instead of from new halo-model integrals in every block, and no block files are
    written.
    """

    def __init__(self, config, namaster=None):
        tj = dict(config['tjpcov'])
        if namaster is not None:
            names = {t: namaster.footprint.tracer_mask_name(t)
                     for t in tj['sacc_file'].tracers if _has_field(t)}
            tj['mask_names'] = names
            tj['mask_file'] = {t: namaster.footprint.mask(n) for t, n in names.items()}
        elif tj.get('fsky') is None:
            raise ValueError("The f_sky super-sample covariance needs cov_options.fsky.")
        super().__init__(dict(config, tjpcov=tj))
        self.namaster = namaster
        self._mask_wl, self._responses, self._unit_bias = {}, None, {}

    def mask_wl(self, tr):
        """(2 ell + 1) C_ell of the masks m1 m2 and m3 m4, normalized as in TJPCov."""
        names = [self.get_mask_names_dict(tr)[i] for i in range(1, 5)]
        key = tuple(sorted([tuple(sorted(names[:2])), tuple(sorted(names[2:]))]))
        if key not in self._mask_wl:
            m = self.get_masks_dict(tr, {})
            m12, m34 = m[1] * m[2], m[3] * m[4]
            area = hp.nside2pixarea(hp.npix2nside(m12.size))
            wl = hp.alm2cl(hp.map2alm(m12), hp.map2alm(m34))
            wl *= 2 * np.arange(wl.size) + 1
            self._mask_wl[key] = wl / (np.sum(m12) * np.sum(m34) * area ** 2)
        return self._mask_wl[key]

    def _get_sigma2_B(self, cosmo, a_arr, tr=None):
        if self.namaster is None:
            return ccl.sigma2_B_disc(cosmo, a_arr=a_arr, fsky=self.config['tjpcov']['fsky'])
        return ccl.sigma2_B_from_mask(cosmo, a_arr=a_arr, mask_wl=self.mask_wl(tr))

    def responses(self):
        """
        The two halo-model terms of the response of P(k) to a background mode, on CCL's
        P(k) spline grid: for a pair with biases b1, b2 (b = 1 for shear) it is
        b1 b2 (A - (n1 b1 + n2 b2) B), with n = 1 for number counts (as in CCL).
        """
        if self._responses is None:
            cosmo = self.get_cosmology()
            md = ccl.halos.MassDef200m  # TJPCov's halo model
            hmc = ccl.halos.HMCalculator(mass_function=ccl.halos.MassFuncTinker08(mass_def=md),
                                         halo_bias=ccl.halos.HaloBiasTinker10(mass_def=md),
                                         mass_def=md)
            prof = ccl.halos.HaloProfileNFW(
                mass_def=md, concentration=ccl.halos.ConcentrationDuffy08(mass_def=md),
                fourier_analytic=True)
            prof_2pt = ccl.halos.Profile2pt()
            lk, a_arr = cosmo.get_pk_spline_lk(), cosmo.get_pk_spline_a()
            k, pk2d = np.exp(lk), cosmo.parse_pk(None)
            A, B = np.zeros((a_arr.size, k.size)), np.zeros((a_arr.size, k.size))
            for i, a in enumerate(a_arr):  # as ccl.halos.halomod_Tk3D_SSC_linear_bias
                norm = prof.get_normalization(cosmo, a, hmc=hmc) ** 2
                pk = pk2d(k, a)
                A[i] = ((47 / 21 - pk2d(k, a, derivative=True) / 3) * pk
                        + hmc.I_1_2(cosmo, k, a, prof, prof2=prof, prof_2pt=prof_2pt) / norm)
                B[i] = pk + hmc.I_0_2(cosmo, k, a, prof, prof2=prof, prof_2pt=prof_2pt) / norm
            self._responses = (a_arr, lk, A, B)
        return self._responses

    def _number_counts_tracer(self, name):
        """Unit-bias number-counts tracer (TJPCov's SSC passes the bias separately)."""
        if name not in self._unit_bias:
            t = self.io.get_sacc_file().tracers[name]
            self._unit_bias[name] = ccl.NumberCountsTracer(
                self.get_cosmology(), has_rsd=False, dndz=(t.z, t.nz),
                bias=(t.z, np.ones_like(t.z)))
        return self._unit_bias[name]

    def get_covariance_block(self, tracer_comb1, tracer_comb2, integration_method=None,
                             include_b_modes=True):
        # As FourierSSCHaloModel.get_covariance_block, with the trispectrum from responses().
        if integration_method is None:
            integration_method = self.ssc_conf.get("integration_method", "qag_quad")
        tr = dict(zip((1, 2, 3, 4), (*tracer_comb1, *tracer_comb2)))
        cosmo = self.get_cosmology()
        sacc_file = self.io.get_sacc_file()
        a_survey = self._get_a_arr_survey(cosmo)
        z_max = [sacc_file.tracers[tr[i]].z.max() for i in range(1, 5)
                 if self._has_galaxy_nz(sacc_file.tracers[tr[i]])]
        z_max = np.min(z_max) if z_max else np.max(1 / a_survey - 1)
        sel = 1 / a_survey < z_max + 1
        sel[np.sum(~sel) - 1] = True
        a = a_survey[sel]

        tracers = dict(self.get_tracer_info()[0])
        bias, nc = {}, {}
        for i in range(1, 5):
            bias[i] = self.bias_lens.get(tr[i], 1)
            nc[i] = (sacc_file.tracers[tr[i]].quantity == "galaxy_density") or ("lens" in tr[i])
            if nc[i]:
                tracers[tr[i]] = self._number_counts_tracer(tr[i])
        a_arr, lk, A, B = self.responses()
        resp = [bias[i] * bias[j] * (A - (nc[i] * bias[i] + nc[j] * bias[j]) * B)
                for i, j in ((1, 2), (3, 4))]
        tk3d = ccl.Tk3D(a_arr=a_arr, lk_arr=lk, pk1_arr=resp[0], pk2_arr=resp[1],
                        extrap_order_lok=1, extrap_order_hik=1, is_logt=False)
        ell = self.get_ell_eff()
        cov_ssc = ccl.covariances.angular_cl_cov_SSC(
            cosmo, tracer1=tracers[tr[1]], tracer2=tracers[tr[2]], tracer3=tracers[tr[3]],
            tracer4=tracers[tr[4]], ell=ell, t_of_kk_a=tk3d,
            sigma2_B=(a, self._get_sigma2_B(cosmo, a, tr=tr)),
            integration_method=integration_method).T  # CCL's is Cov(ell2, ell1)
        if not include_b_modes:
            return cov_ssc
        n1, n2 = (self.get_tracer_comb_ncell(c) for c in (tracer_comb1, tracer_comb2))
        cov_full = np.zeros((ell.size, n1, ell.size, n2))
        cov_full[:, 0, :, 0] = cov_ssc
        return cov_full.reshape((ell.size * n1, ell.size * n2))

    def precompute(self, pairs):
        """Responses and mask power spectra of every block in ``pairs``, before forking."""
        self.responses()
        if self.namaster is not None:
            for comb1, comb2 in pairs:
                self.mask_wl(dict(zip((1, 2, 3, 4), (*comb1, *comb2))))


class TJPCovClusterGaus(BaseClusterGaussian):
    """
    Wrapper around TJPCov's ClusterCountsGaussian for Augur integration.

    Provides a minimal pass-through interface for cluster number-count shot noise
    (Poisson + mass-richness relation) covariance computation.

    Configuration keys (in config['tjpcov']):
        - sacc_file: SACC object (required)
        - cosmo: pyccl.Cosmology (required)
        - fsky: float in [0, 1]
        - min_halo_mass: float (default 1e13 M_sun)
        - has_mproxy: bool (default True, include mass-richness scatter)

    Example:
        config = {'tjpcov': {'sacc_file': S, 'cosmo': cosmo, 'fsky': 0.5}}
        cov_gauss = TJPCovClusterGaus(config)
        cov_matrix = cov_gauss.get_covariance()  # Full covariance matrix
    """

    def __init__(self, config):
        """
        Initialize cluster Gaussian covariance wrapper.

        Parameters
        ----------
        config : dict
            Configuration dict with 'tjpcov' key containing TJPCov setup.
            Will be passed directly to parent ClusterCountsGaussian.
        """
        tjpcov_config = config.get('tjpcov', {})
        super().__init__(tjpcov_config)


class TJPCovClusterSSC(BaseClusterSSC):
    """
    Wrapper around TJPCov's ClusterCountsSSC for Augur integration.

    Provides a minimal pass-through interface for cluster number-count super-sample
    covariance (large-scale modes) computation.

    Configuration keys (in config['tjpcov']):
        - sacc_file: SACC object (required)
        - cosmo: pyccl.Cosmology (required)
        - fsky: float in [0, 1]
        - min_halo_mass: float (default 1e13 M_sun)
        - has_mproxy: bool (default True, include mass-richness scatter)

    Example:
        config = {'tjpcov': {'sacc_file': S, 'cosmo': cosmo, 'fsky': 0.5}}
        cov_ssc = TJPCovClusterSSC(config)
        cov_matrix = cov_ssc.get_covariance()  # Full covariance matrix
    """

    def __init__(self, config):
        """
        Initialize cluster SSC covariance wrapper.

        Parameters
        ----------
        config : dict
            Configuration dict with 'tjpcov' key containing TJPCov setup.
            Will be passed directly to parent ClusterCountsSSC.
        """
        tjpcov_config = config.get('tjpcov', {})
        super().__init__(tjpcov_config)
