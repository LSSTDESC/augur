import numpy as np
import pyccl as ccl

from firecrown.modeling_tools import ModelingTools
from firecrown.likelihood.factories import (
    DataSourceSacc,
    TwoPointExperiment,
    TwoPointFactory,
)

from firecrown.ccl_factory import (
    CCLFactory,
    CCLCreationMode,
    CCLPureModeTransferFunction,
    CAMBExtraParams,
    PoweSpecAmplitudeParameter,
)
from firecrown.metadata_types import Galaxies, CMB, TwoPointFilterMethod
from firecrown.data_functions import TwoPointBinFilterCollection, TwoPointBinFilter
from copy import deepcopy
import warnings

from augur.utils.config_io import validate_amplitude_parameter, bandpower_windows

TRANSFER_FUNCTION_REGISTRY = {
    "boltzmann_camb": CCLPureModeTransferFunction.BOLTZMANN_CAMB,
    "boltzmann_class": CCLPureModeTransferFunction.BOLTZMANN_CLASS,
    "eisenstein_hu": CCLPureModeTransferFunction.EISENSTEIN_HU,
    "eh": CCLPureModeTransferFunction.EISENSTEIN_HU,
    "bbks": CCLPureModeTransferFunction.BBKS,
}

PT_CALCULATOR_REGISTRY = {
    "eulerian_pt_calculator": ccl.nl_pt.EulerianPTCalculator,
    "lagrangian_pt_calculator": ccl.nl_pt.LagrangianPTCalculator,
    "bacco_lbias_calculator": ccl.nl_pt.BaccoLbiasCalculator,
}

BARYON_HM_REGISTRY = ['mead2020_feedback', 'mead', 'mead2015', 'mead2016']

TP_FILTER_REGISTRY = {
    'galaxy_shear_cl_ee': [[Galaxies.SHEAR_E, Galaxies.SHEAR_E]],
    'galaxy_density_cl': [[Galaxies.COUNTS, Galaxies.COUNTS]],
    'galaxy_shearDensity_cl_e': [[Galaxies.SHEAR_E, Galaxies.COUNTS]],
    # Real-space aliases used by TwoPointFactory(correlation_space='real')
    'galaxy_shear_xi_plus': [[Galaxies.PART_OF_XI_PLUS, Galaxies.PART_OF_XI_PLUS]],
    'galaxy_shear_xi_minus': [[Galaxies.PART_OF_XI_MINUS, Galaxies.PART_OF_XI_MINUS]],
    'galaxy_density_xi': [[Galaxies.COUNTS, Galaxies.COUNTS]],
    'galaxy_shearDensity_xi_t': [[Galaxies.SHEAR_T, Galaxies.COUNTS]],
    # CMB lensing harmonic correlations
    'cmb_convergence_cl': [[CMB.CONVERGENCE, CMB.CONVERGENCE]],
    'cmbGalaxy_convergenceDensity_cl': [[CMB.CONVERGENCE, Galaxies.COUNTS]],
    'cmbGalaxy_convergenceShear_cl_e': [[CMB.CONVERGENCE, Galaxies.SHEAR_E]],
    # CMB lensing real-space cross correlations (experimental path)
    'cmbGalaxy_convergenceDensity_xi': [[CMB.CONVERGENCE, Galaxies.COUNTS]],
    'cmbGalaxy_convergenceShear_xi_t': [[CMB.CONVERGENCE, Galaxies.SHEAR_T]],
}


# Neutrino mass splits augur accepts: the CCL ones that work with a firecrown CCLFactory.
# 'sum' is excluded on purpose, see _create_ccl_factory.
NEUTRINO_MASS_SPLITS = ('equal', 'normal', 'inverted', 'single', 'list')

HMCODE_PARAMS = ('HMCode_logT_AGN', 'HMCode_eta_baryon', 'HMCode_A_baryon')


def _check_hmcode_sources(camb_cfg, sys_cfg):
    """
    HMCode values belong under `systematics:`; a copy in the CAMB block may only repeat them.
    """
    for name in HMCODE_PARAMS:
        if name in camb_cfg and name in sys_cfg and not np.isclose(camb_cfg[name], sys_cfg[name]):
            raise ValueError(f"{name} is {sys_cfg[name]} under systematics but {camb_cfg[name]} "
                             "under cosmo: extra_parameters: camb. Set it under systematics only.")


def _create_ccl_factory(config):
    """
    Build and return (ccl_factory, ccl_cosmo) using entries in the
    'cosmo' and optional 'ccl_accuracy' sections of the config.

    Assumptions:
      - Pure CCL mode (optional CAMB nonlinear sampling extras).
      - Transfer function chosen via config['cosmo']['transfer_function'].
      - Optional accuracy tweaks in config['ccl_accuracy'], applied directly to ccl.
    """
    # Copy to avoid mutating original
    cosmo_cfg = dict(config['cosmo'])
    camb_extra = None
    # get vs. pop is to allow passing the rest of the cosmo_cfg to ccl.Cosmology
    # Transfer function selection
    tf_name = cosmo_cfg.pop("transfer_function", "boltzmann_camb").lower()
    tf_enum = TRANSFER_FUNCTION_REGISTRY.get(tf_name, CCLPureModeTransferFunction.BOLTZMANN_CAMB)

    # Optional flag to require nonlinear P(k).
    # If not explicitly provided, infer from matter_power_spectrum so we stay
    # consistent with the cosmology used during generate_sacc_and_stats().
    mps_name = cosmo_cfg.pop("matter_power_spectrum", None)
    require_nl = bool(
        cosmo_cfg.pop(
            "require_nonlinear_pk",
            (mps_name is None) or (str(mps_name).lower() != "linear"),
        )
    )

    # Handle extra parameters for CAMB matter power spectrum
    camb_baryon = False
    if tf_name == 'boltzmann_camb':
        extra_params = cosmo_cfg.get("extra_parameters", None)
        if extra_params is not None:
            extra_params_camb = extra_params.get("camb", None)
            if extra_params_camb is not None:
                _check_hmcode_sources(extra_params_camb, config.get('systematics') or {})
                camb_extra = CAMBExtraParams(**extra_params_camb)
                if 'halofit_version' in extra_params_camb.keys() and require_nl:
                    halofit_version = extra_params_camb['halofit_version']
                    if halofit_version in BARYON_HM_REGISTRY:
                        camb_baryon = True
                else:
                    raise ValueError('When using CAMB transfer function, \
                                     halofit_version must be specified \
                                     in extra_parameters.camb.')

    validate_amplitude_parameter(cosmo_cfg)
    amplitude = None
    if cosmo_cfg.get("A_s", None) is not None:
        amplitude = PoweSpecAmplitudeParameter.AS
    elif cosmo_cfg.get("sigma8", None) is not None:
        amplitude = PoweSpecAmplitudeParameter.SIGMA8
    else:
        raise ValueError("Either A_s or sigma8 must be specified in cosmology config")

    # Apply accuracy overrides (global pyccl settings) before building cosmology
    acc_cfg = config.pop("ccl_accuracy", {})
    for k, v in acc_cfg.get("spline_params", {}).items():
        if hasattr(ccl.spline_params, k):
            ccl.spline_params[k] = type(getattr(ccl.spline_params, k))(v)
    for k, v in acc_cfg.get("gsl_params", {}).items():
        if hasattr(ccl.gsl_params, k):
            ccl.gsl_params[k] = type(getattr(ccl.gsl_params, k))(v)

    # The neutrino split has to reach the factory: CCLFactory rebuilds its cosmology from
    # its own fields on every prepare(), and mass_split is a frozen field there, not a
    # sampler parameter. Left out, the factory silently defaults to 'normal' whatever the
    # config says, and the theory vector no longer matches the cosmology built below.
    # get, not pop: cosmo_cfg still feeds ccl.Cosmology.
    mass_split = cosmo_cfg.get('mass_split', 'normal')
    if mass_split == 'sum':
        # CCL reads a scalar sum; firecrown registers one sampler parameter per species.
        raise ValueError("mass_split='sum' is ambiguous between CCL and firecrown; use "
                         "'equal', 'normal', 'inverted' or 'single' with a scalar m_nu, "
                         "or 'list' with one mass per species.")
    if mass_split not in NEUTRINO_MASS_SPLITS:
        # Checked here, before the factory is built, so a typo (or an explicit
        # `mass_split: null`, which .get() does not default) fails with the valid
        # choices rather than deep inside firecrown or CCL.
        raise ValueError(f"Unknown mass_split {mass_split!r}; use one of "
                         f"{', '.join(repr(m) for m in NEUTRINO_MASS_SPLITS)}.")
    nu_kwargs = {'mass_split': mass_split}
    if mass_split == 'list':
        nu_kwargs['num_neutrino_masses'] = len(np.atleast_1d(cosmo_cfg.get('m_nu', [])))

    mg_cfg = cosmo_cfg.pop('mg_parametrization', None)
    if mg_cfg is not None:
        # mg_cfg may already be a MuSigmaMG object (if generate_sacc_and_stats
        # already converted it in-place on the shared config dict) or still a
        # raw YAML dict.
        from pyccl.modified_gravity import MuSigmaMG
        if isinstance(mg_cfg, MuSigmaMG):
            mg_obj = mg_cfg
        elif isinstance(mg_cfg, dict):
            mu_sig = mg_cfg.get('mu_Sigma', None)
            if mu_sig is not None:
                mg_obj = MuSigmaMG(**mu_sig)
            else:
                raise ValueError("Modified gravity parametrization specified \
                           but not recognized. Currently only 'mu_Sigma' is implemented.")
        else:
            raise ValueError(f"Unexpected type for mg_parametrization: {type(mg_cfg)}")

        cosmo_cfg['mg_parametrization'] = mg_obj

        # return early for Mu Sigma for firecrown consistency
        cosmo = ccl.Cosmology(**cosmo_cfg)

        factory = CCLFactory(
            creation_mode=CCLCreationMode.MU_SIGMA_ISITGR,
            require_nonlinear_pk=require_nl,
            amplitude_parameter=amplitude,
            **nu_kwargs,
        )
        return factory, cosmo

    # Build cosmology. Re-inject transfer_function / matter_power_spectrum which
    # were popped above to configure the CCLFactory; otherwise this standalone
    # cosmo silently defaults to CCL's boltzmann_camb + camb, which (a) ignores
    # the requested model and (b) fails for w crossing -1 unless ppf is set.
    cosmo = ccl.Cosmology(
        **cosmo_cfg,
        transfer_function=tf_name,
        **({"matter_power_spectrum": mps_name} if mps_name is not None else {}),
    )

    factory = CCLFactory(
        creation_mode=CCLCreationMode.PURE_CCL_MODE,
        pure_ccl_transfer_function=tf_enum,
        require_nonlinear_pk=require_nl,
        camb_extra_params=camb_extra,
        use_camb_hm_sampling=camb_baryon,
        amplitude_parameter=amplitude,
        **nu_kwargs,
    )
    return factory, cosmo


def _create_pt_calculator(config, cosmo):
    """
    Build and return a pyccl PTCalculator using entries in the
    'pt_calculator' section of the config.

    Assumptions:
      - no nested parameter settings in config.
    """
    # I think we should generally pop these to avoid passing them again
    pt_cfg = config.pop("pt_calculator", None)
    if pt_cfg is None or pt_cfg == {}:
        return None

    cfg = dict(deepcopy(pt_cfg))
    calc_type = cfg.pop("type", "eulerian_pt_calculator").lower()
    cls = PT_CALCULATOR_REGISTRY.get(calc_type)
    if cls is None:
        raise ValueError(f"Unknown PT calculator type '{calc_type}'")
    try:
        return cls(cosmo=cosmo, **cfg)
    except TypeError as e:
        raise ValueError(f"Invalid PT calculator parameters for '{calc_type}': {e}")


def _create_hm_calculator(config, cosmo):
    """
    Build and return a pyccl HaloModelCalculator using entries in the
    'hm_calculator' section of the config.

    Assumptions:
      - no nested parameter settings in config.
    """
    # I think we should generally pop these to avoid passing them again
    hm_cfg = config.pop("hm_calculator", None)
    if hm_cfg is None or hm_cfg == {}:
        return None

    cfg = dict(deepcopy(hm_cfg))
    try:
        hm_calculator = ccl.hm.HaloModelCalculator(cosmo=cosmo, **cfg)
        return hm_calculator
    except TypeError as e:
        raise ValueError(f"Invalid Halo Model calculator parameters: {e}")


def _create_cM_relation(config):
    """
    Add 'cM_relation' section of the config to be parsed by firecrown.

    Assumptions:
      - type of cM relation set via config['cM_relation']['type'].
    """

    # I think we should generally pop these to avoid passing them again
    cm_cfg = config.pop("cM_relation", None)
    if cm_cfg is None or cm_cfg == {}:
        return None
    if type(cm_cfg) is not str:
        raise ValueError("cM_relation config must be a string specifying the type")
    return cm_cfg


# NOT IMPLEMENTED YET, probably should not?
def _create_pk_modifiers(config):
    """
    Build and return a list of pyccl PowerSpectrumModifier using entries in the
    'pk_modifiers' section of the config.
    """
    pkm_cfg = config.pop("pk_modifiers", None)
    if pkm_cfg is not None:
        warnings.warn("PowerSpectrumModifier is not yet implemented in Augur")

    return None


# NOT IMPLEMENTED YET, probably should not?
def _create_powerspectra(config):
    """
    Build and return a list of pyccl PowerSpectrumCalculator using entries in the
    'powerspectra' section of the config.
    """
    ps_cfg = config.pop("powerspectra", None)
    if ps_cfg is not None:
        warnings.warn("PowerSpectrumCalculator is not yet implemented in Augur")

    return None


# NOT IMPLEMENTED YET
def _create_cluster_abundance(config, cosmo):
    """
    Build and return a firecrown ClusterAbundance using entries in the
    'cluster_abundance' section of the config.

    Assumptions:
      - mass definition and halo mass function set via
        config['cluster_abundance'].
    """
    cab_cfg = config.pop("cluster_abundance", None)
    if cab_cfg is not None:
        warnings.warn("ClusterAbundance is not yet implemented in Augur")

    return None


# NOT IMPLEMENTED YET
def _create_clusterdeltasigma(config, cosmo):
    """
    Build and return a firecrown ClusterDeltaSigma using entries in the
    'cluster_deltasigma' section of the config.

    Assumptions:
      - mass definition and halo mass function set via
        config['cluster_deltasigma'].
    """
    cds_cfg = config.pop("cluster_deltasigma", None)
    if cds_cfg is not None:
        warnings.warn("ClusterDeltaSigma is not yet implemented in Augur")

    return None


def create_modeling_tools(config):
    # Deepcopy to avoid mutating the caller's config dict.
    # The _create_* helpers use config.pop() internally to prevent
    # passing consumed keys to downstream constructors.
    config = deepcopy(config)

    factory, cosmo = _create_ccl_factory(config)
    pt_calculator = _create_pt_calculator(config, cosmo)
    hm_calculator = _create_hm_calculator(config, cosmo)
    cluster_abundance = _create_cluster_abundance(config, cosmo)
    cluster_deltasigma = _create_clusterdeltasigma(config, cosmo)
    tools = ModelingTools(ccl_factory=factory,
                          pt_calculator=pt_calculator,
                          hm_calculator=hm_calculator,
                          cluster_abundance=cluster_abundance,
                          cluster_deltasigma=cluster_deltasigma,
                          )
    return tools, cosmo


# Leave possibility open for multi-probe
FC_FACTORY_REGISTRY = {'TwoPointFactory': TwoPointFactory}


def load_likelihood_from_yaml(config, ccl_factory, S, filters=[]):
    lk_config = config.get("Firecrown_Factory", None)
    if (lk_config is None) or (lk_config == {}):
        raise ValueError("Firecrown_Factory must have contents to produce a Firecrown Likelihood")
    keys = lk_config.keys()

    if len(keys) != 1:
        raise ValueError("Augur can only support one Factory definition.")
    keys = list(keys)
    like_dict = lk_config[keys[0]]
    probes = FC_FACTORY_REGISTRY.get(keys[0])
    if probes is None:
        raise NameError(str(keys[0])+" is not a valid Firecrown Factory")

    tpf = probes.model_validate(like_dict)

    tpbfc = TwoPointBinFilterCollection(
            require_filter_for_all=False,
            allow_empty=True,
            filters=filters,
        )

    two_point_experiment = TwoPointExperiment(
                                two_point_factory=tpf,
                                ccl_factory=ccl_factory,
                                data_source=DataSourceSacc(
                                    sacc_data_file=S,
                                    filters=tpbfc,
                                    # NaMaster windows are not normalized.
                                    normalize_window=bandpower_windows(config) != 'namaster',
                                    ),
                                )
    lk = two_point_experiment.make_likelihood()

    return lk


def create_twopoint_filter(combo_name, tr1, tr2, cut_low, cut_high,
                           method=TwoPointFilterMethod.LABEL):
    """
    Firecrown filter keeping the bins of a pair whose ell (or theta) label is within the cuts.

    ``LABEL`` filters windowed bandpowers by their label, the rule used to choose which
    bands the data vector stores. Firecrown's default, ``SUPPORT``, would instead need
    99.9% of a window's weight inside the cut, which NaMaster windows (and the last
    stored top-hat band) do not have. Unwindowed and real-space data ignore ``method``.
    """
    info = TP_FILTER_REGISTRY.get(combo_name, None)
    if info is None:
        raise ValueError(f"Unknown two point combination '{combo_name}'")
    m1, m2 = info[0]
    filter = TwoPointBinFilter.from_args(
                name1=tr1,
                name2=tr2,
                measurement1=m1,
                measurement2=m2,
                lower=cut_low,
                upper=cut_high,
                method=method,
            )
    return filter
