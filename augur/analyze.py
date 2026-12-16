import inspect
import logging
import numpy as np
import pyccl as ccl
from augur.utils.diff_utils import five_pt_stencil
from augur import generate
from augur.utils.config_io import (_check_path_exists, parse_config, read_fisher_from_file,
                                   write_fisher_to_file)
from augur.utils.theory_utils import compute_new_theory_vector
from astropy.table import Table
import warnings
import astropy.table
import os
from copy import deepcopy

logger = logging.getLogger(__name__)

mnu_norm = 93.14  # eV

# All possible cosmological parameters
COSMO_PARAMS = (frozenset(inspect.signature(ccl.Cosmology).parameters)
                - {'self', 'mass_split', 'transfer_function', 'matter_power_spectrum',
                   'extra_parameters', 'baryonic_effects', 'mg_parametrization'}) | {
    'Omega_m', 'S8', 'mg_musigma_mu', 'mg_musigma_sigma', 'mg_musigma_c1', 'mg_musigma_c2',
    'mg_musigma_lambda0'}


def _sum_mnu(m_nu):
    """
    Total neutrino mass, whatever convention the fiducial cosmology stores it in.

    CCL's five mass splits come in two shapes: `sum`, `normal`, `inverted`, `equal`
    and `single` take a scalar that *is* the total mass, while `list` takes one mass
    per species. Summing covers both, so this never has to read `mass_split` and
    cannot fall out of step with the value passed to `CCLFactory`.

    Parameters:
    -----------
    m_nu : float or array_like
        Neutrino mass entry of the fiducial cosmology, as `ccl.Cosmology.to_dict`
        returns it.

    Returns:
    --------
    sum_mnu : float
        Sum of the neutrino masses in eV.
    """
    return float(np.sum(np.atleast_1d(m_nu)))


# Varied parameters that change the total neutrino mass. A lightest-mass
# parametrization would register its own parameter and add it here.
NEUTRINO_MASS_PARS = frozenset({'m_nu'})


def _dsum_dpar(par):
    """
    Return the derivative of the total neutrino mass with respect to a varied parameter.

    Parameters:
    -----------
    par : str
        Name of the varied parameter, one of `NEUTRINO_MASS_PARS`.

    Returns:
    --------
    dsum_dpar : float
        dSum(m_nu)/dpar.
    """
    if par == 'm_nu':
        # Every scalar split stores the total mass itself, so this is 1 by
        # definition. 'list' never reaches here: its masses cannot be varied.
        return 1.0
    raise ValueError(f'No derivative of the total neutrino mass with respect to {par} '
                     f'is defined. Only {sorted(NEUTRINO_MASS_PARS)} change it.')


def _dOm_dpars_from_neutrinos(var_pars, pars_fid):
    """
    Return dOmega_m/dparameter for every varied parameter the neutrinos couple to.

    Massive neutrinos contribute Omega_nu = Sum(m_nu)/(93.14 h^2), so Omega_m depends
    on the masses and, separately, on h. The h dependence is there whenever the
    neutrinos are massive -- holding the masses fixed does not remove it.

    Parameters:
    -----------
    var_pars : list of str
        Names of the varied parameters, in Fisher-matrix order.
    pars_fid : dict
        Fiducial parameters. `h` is required if the neutrinos are massive; `get_Om`
        raises the informative error for its absence before this is reached.

    Returns:
    --------
    dOm : dict
        Maps each varied parameter that Omega_m depends on through the neutrinos to
        dOmega_m/dparameter. Empty for massless neutrinos.
    """
    sum_mnu = _sum_mnu(pars_fid.get('m_nu', 0.0))
    if sum_mnu <= 0.0:
        return {}
    h = pars_fid['h']
    dOm = {par: _dsum_dpar(par)/(h*h*mnu_norm)
           for par in var_pars if par in NEUTRINO_MASS_PARS}
    if 'h' in var_pars:
        dOm['h'] = -2.0 * sum_mnu / (h*h*h*mnu_norm)
    return dOm


def _neutrino_mass_floor(mass_split):
    """
    Return the smallest total neutrino mass a mass split admits, or None if unknown.

    `normal` and `inverted` are limited by the oscillation splittings (lightest species
    massless); the degenerate splits only by positivity, so their floor is zero. CCL
    enforces neither reliably: its `inverted` guard admits totals ~1.5 meV too low, and
    for the degenerate splits it silently clamps negative totals to zero, so the theory
    is flat below zero (https://github.com/LSSTDESC/CCL/issues/1324). The floor is
    therefore built from CCL's oscillation constants here instead of delegating to it.

    Parameters:
    -----------
    mass_split : str or None
        CCL mass split. None and `list` (no single total to step) give None.

    Returns:
    --------
    floor : float or None
        Smallest physical Sum(m_nu) in eV, or None if it cannot be determined.
    """
    c = ccl.physical_constants
    if mass_split == 'normal':
        return np.sqrt(c.DELTAM12_sq) + np.sqrt(c.DELTAM13_sq_pos)
    if mass_split == 'inverted':
        # Lightest (m3) vanishes: m1^2 = |DELTAM13_sq_neg|, m2^2 = m1^2 + DELTAM12_sq.
        d13 = abs(c.DELTAM13_sq_neg)
        return np.sqrt(d13) + np.sqrt(d13 + c.DELTAM12_sq)
    if mass_split in ('equal', 'single', 'sum'):
        # CCL silently clamps a negative total to zero here, see LSSTDESC/CCL#1324.
        return 0.0
    return None


def _derivative_probe_drop(method, step, derivative_args, x0):
    """
    Return how far below x0 the configured derivative method samples.

    Parameters:
    -----------
    method : str
        Derivative method: `5pt_stencil`, `numdifftools` or `derivkit`.
    step : float or None
        Configured step size, in the units the method uses; None for derivkit without
        per-parameter steps.
    derivative_args : dict
        Extra keyword arguments for the method.
    x0 : float
        Pivot value of the parameter.

    Returns:
    --------
    drop : float
        Distance below x0 of the lowest sample.
    """
    if 'derivkit' in method:
        if step is not None:
            # Per-parameter steps (see `_derivkit_step_key`): the adaptive grid spans
            # x0 +- step, the finite stencil x0 +- (num_points - 1) / 2 * step.
            if derivative_args.get('method', 'adaptive') == 'finite':
                return step * (int(derivative_args.get('num_points', 5)) - 1) / 2
            return step
        # Otherwise derivkit never reads `step`. Its adaptive grid is Chebyshev nodes on
        # [x0 - h, x0 + h] with h from its own spacing rule, so reuse that rule
        # rather than restating it here. augur's defaults are '1%' and 1e-3.
        from derivkit.derivatives.adaptive.spacing import resolve_spacing
        return resolve_spacing(derivative_args.get('spacing', '1%'), x0,
                               float(derivative_args.get('base_abs', 1.e-3)))
    # five_pt_stencil evaluates at x0 - 2h. numdifftools' reach depends on the
    # `method` and `order` in `derivative_args` (a `step` there is a TypeError, since
    # it is already passed): the default central difference only reaches x0 - h,
    # `backward` reaches x0 - 2h, and central `order=6` x0 - 4h. The same 2h margin
    # is therefore conservative for the default and too small for order >= 6.
    return 2.0 * step


def _marginalize(fisher, names, drop):
    """
    Integrate parameters out of a Fisher matrix (Schur complement).

    Parameters:
    -----------
    fisher : np.ndarray
        Fisher matrix, in the order of `names`.
    names : list of str
        Parameter names.
    drop : collection of str
        Names of the parameters to integrate out.

    Returns:
    --------
    fisher_marg : np.ndarray
        Fisher matrix of the remaining parameters, which keep their order.
    names_marg : list of str
        Names of the remaining parameters.
    """
    keep = [i for i, name in enumerate(names) if name not in drop]
    gone = [i for i, name in enumerate(names) if name in drop]
    F_gg, F_kg = fisher[np.ix_(gone, gone)], fisher[np.ix_(keep, gone)]
    # Judge the conditioning on the correlation-like matrix, so units do not matter.
    diag = np.sqrt(np.clip(np.diag(F_gg), 0.0, None))
    if np.any(diag == 0.0) or np.linalg.cond(F_gg / np.outer(diag, diag)) > 1.e10:
        raise ValueError(f'Cannot marginalize over {[names[i] for i in gone]}: the Fisher '
                         'matrix barely constrains them. Add priors on them to it first.')
    marg = fisher[np.ix_(keep, keep)] - F_kg @ np.linalg.solve(F_gg, F_kg.T)
    return 0.5 * (marg + marg.T), [names[i] for i in keep]


def _same_on_common(fisher_a, names_a, fisher_b, names_b, rtol=1.e-6):
    """
    Check whether two Fisher matrices agree on every entry of the parameters they share,
    which means the same analysis would be counted twice.

    Parameters:
    -----------
    fisher_a, fisher_b : np.ndarray
        Fisher matrices, in the order of `names_a` and `names_b`.
    names_a, names_b : list of str
        Parameter names.
    rtol : float
        Relative tolerance of the comparison.

    Returns:
    --------
    same : bool
        True if they share parameters, and agree on all of those entries, which are
        not all zero.
    """
    common = [name for name in names_a if name in names_b]
    if len(common) == 0:
        return False
    ind_a = [names_a.index(name) for name in common]
    ind_b = [names_b.index(name) for name in common]
    sub_a, sub_b = fisher_a[np.ix_(ind_a, ind_a)], fisher_b[np.ix_(ind_b, ind_b)]
    return bool(np.any(sub_a != 0.0) and np.allclose(sub_a, sub_b, rtol=rtol, atol=0.0))


def _derivkit_step_key(derivkit_args):
    """
    Name of derivkit's absolute step argument, which per-parameter steps set.

    Only the 'adaptive' (`spacing`) and 'finite' (`stepsize`) methods take one. A step
    or `base_abs`/`domain` already in `derivkit_args` would conflict with the steps.
    """
    method = derivkit_args.get('method', 'adaptive')
    key = {'adaptive': 'spacing', 'finite': 'stepsize'}.get(method)
    if key is None:
        raise ValueError("Per-parameter steps with derivkit need its method 'adaptive' or "
                         f"'finite'; got '{method}'.")
    clash = sorted({'spacing', 'stepsize', 'base_abs', 'domain'} & set(derivkit_args))
    if clash:
        raise ValueError(f'derivative_args sets {clash}, which per-parameter steps replace; '
                         'remove them or give a single step.')
    return key


class Analyze(object):
    def __init__(self, config, likelihood=None, tools=None, req_params=None,
                 norm_step=None):
        """
        Run numerical derivatives of a likelihood to obtain a Fisher matrix estimate.

        Parameters:
        -----------
        config: str or dict
            Input config file or dictionary
        likelihood: firecrown.likelihood
            Input likelihood object that will be used to compute the derivatives.
            If None, we will call generate.
        tools: firecrown.modeling_tools.ModelingTools
            Modeling tools needed to reevaluate the likelihood. Required if a likelihood
            object is passed.
        req_params: dict
            Dictionary containing the required parameters for the likelihood. Required if a
            likelihood object is passed.
        norm_step : bool or None
            If `True` it internally normalizes the step size using the sampling bounds in order
            to determine the samples. Not applied to derivkit. If None, the config's
            `norm_step` is used (default False).

        Returns:
        --------
        fisher: np.ndarray,
        Output Fisher matrix
        """

        # config needs to specify likelihood yaml.
        # alternatively, can pass likelihood and tools objects at input parameters.
        # choose objects to take precedence.
        # Load the likelihood if no likelihood is passed along

        config = parse_config(config)  # Load full config

        if likelihood is None:
            # Making a copy of the config to avoid modifying the original config dictionary
            likelihood, S, tools, req_params = generate(deepcopy(config), return_all_outputs=True)

        if (tools is None) or (req_params is None):
            raise ValueError('If a likelihood is passed tools and req_params are required! \
                            Please, remove the likelihood or add tools and req_params.')
        else:
            # Load the ccl accuracy parameters if `generate` is not run
            if 'ccl_accuracy' in config.keys():
                self._unpack_ccl_accuracy_parameters(config)

        self.lk, self.tools = likelihood, tools
        self.req_params = req_params
        self.data_fid = self.lk.get_data_vector()
        # Get the fiducial cosmological parameters
        self.pars_fid = tools.get_ccl_cosmology().to_dict()
        self.cf = tools.ccl_factory

        # Load the relevant section of the configuration file
        self.config = config['fisher']
        self.norm_step = bool(self.config.get('norm_step', False) if norm_step is None
                              else norm_step)

        # Initialize pivot point
        self.x, self.par_bounds, self.gpriors = [], [], []
        self.var_pars = self.derivatives = self.gprior_pars = None
        self.Fij = self.Fij_with_gprior = None
        self.external_fishers, self.Fij_combined, self.combined_pars = {}, None, None
        self.biased_cls = self.Bj = self.bi = self.J = None
        self.norm = self.derivative_method = self.step_size = None
        self.transform_Omega_m, self.Om = False, None
        self.transform_S8, self.S8 = False, None
        self.derivative_args = {}

        if 'mg_parametrization' in self.pars_fid.keys():
            self._unpack_mg_parameters()
        if 'baryonic_effects' in self.pars_fid.keys():
            self._unpack_baryonic_parameters()

        self._unpack_transformations()
        self._unpack_parameters_and_var_pars()
        self._unpack_fisher_pars()
        self._unpack_gaussian_priors()
        self._unpack_norm_step()
        self._unpack_derivative_method()
        self._validate_neutrino_fiducial()
        self._validate_neutrino_step()
        self._unpack_external_fishers()

    def _unpack_fisher_pars(self):
        """
        Name the parameters that the Fisher matrix and outputs are reported in:
        `var_pars`, with Omega_m and S8 in place of Omega_c and sigma8 when those
        transformations are on. `var_pars` keeps the varied parameters, which the
        theory evaluations and derivatives use.
        """
        self.replaced_pars = {}
        if self.transform_Omega_m:
            self.replaced_pars['Omega_c'] = 'Omega_m'
        if self.transform_S8:
            self.replaced_pars['sigma8'] = 'S8'
        self.fisher_pars = [self.replaced_pars.get(par, par) for par in (self.var_pars or [])]

    def _unpack_external_fishers(self):
        """
        Add the external Fisher matrices listed under `external_fishers`, each given as
        a dictionary of `add_external_fisher` arguments.
        """
        # TODO: load previous Augur runs from their config and saved likelihood products
        for spec in self.config.get('external_fishers', []):
            self.add_external_fisher(**spec)

    def _unpack_transformations(self):
        """
        Unpack options to transform the Fisher matrix to different parameter bases.
        Currently supported transformations are:
        - Omega_c -> Omega_m
        - sigma8 -> S8
        """
        transform_options = ['transform_S8', 'transform_Omega_m']
        for option in transform_options:
            if option in self.config.keys():
                if type(self.config[option]) is not bool:
                    warnings.warn(f'{option} not a boolean, therefore \
                                    not transforming Fisher to {option.split("_")[1]}')
                else:
                    setattr(self, option, self.config[option])

    def _unpack_gaussian_priors(self):
        """
        Unpack options to add Gaussian priors to the diagonal of the Fisher matrix.
        """
        # reads in associated gaussian prior width of parameters
        if 'gaussian_priors' in self.config.keys():
            self.gprior_pars = list(self.config['gaussian_priors'].keys())
            for var in self.gprior_pars:
                in_var_pars = var in self.var_pars
                is_transform_Omega_m = (var == 'Omega_m' and self.transform_Omega_m)
                is_transform_S8 = (var == 'S8' and self.transform_S8)
                if not (in_var_pars or is_transform_Omega_m or is_transform_S8):
                    raise ValueError(
                        f'Gaussian prior requested for `{var}`, but it is not in '
                        f'var_pars and is not a recognised transform parameter. '
                        f'Remove it from gaussian_priors or add it to var_pars.'
                    )
                _val = self.config['gaussian_priors'][var]
                self.gpriors.append(_val)

    def _unpack_derivative_method(self):
        """
        Unpack options to compute numerical derivatives.
        Currently supported methods are:
        - 5pt_stencil
        - numdifftools
        - derivkit
        """
        # derivative method
        self.derivative_method = self.config.get('derivative_method', 'numdifftools')
        self.derivative_args = self.config.get('derivative_args', {})
        # step size: a number, or a mapping from parameter name to step (see `_steps`)
        step = self.config.get('step', 0.01)
        self.step_size = step if isinstance(step, dict) else float(step)
        self._steps()  # check the step setting now rather than at the first derivative
        if self.norm_step and isinstance(step, dict) and 'derivkit' not in self.derivative_method:
            warnings.warn('With norm_step, each `step` entry is a fraction of its bounds width, '
                          'not an absolute step. Make sure this is your intended behavior.')

    def _steps(self, step=None, method=None):
        """
        Return the derivative step of each varied parameter, in `var_pars` order.

        `step` (the config's if None) is a number for every parameter, or a mapping from
        parameter name to step whose optional `default` (else 0.01) covers the rest. Under
        `norm_step` the steps are fractions of the bounds width. derivkit takes only a
        mapping (see `_derivkit_step_key`); with a single number it returns None, and
        derivkit samples as `derivative_args` says.
        """
        step = self.step_size if step is None else step
        derivkit = 'derivkit' in (method or self.derivative_method)
        if derivkit:
            if not isinstance(step, dict):
                return None
            _derivkit_step_key(self.derivative_args)  # check the config now
        if not isinstance(step, dict):
            step = {'default': step}
        unknown = sorted(set(step) - set(self.var_pars) - {'default'})
        if unknown:
            raise ValueError(f'step names {unknown}, which are not in var_pars {self.var_pars}.')
        default = step.get('default', 0.01)
        steps = [float(step.get(par, default)) for par in self.var_pars]
        if not all(np.isfinite(h) and h > 0 for h in steps):
            raise ValueError(f'step must be positive and finite; got {step}.')
        return steps

    def _unpack_ccl_accuracy_parameters(self, config):
        """
        Unpack options to set the accuracy parameters of ccl
        (called when user passes pre-made likelihood, tools, and req_params).
        """
        # Pass along spline control parameters
        if 'spline_params' in config['ccl_accuracy'].keys():
            for key in config['ccl_accuracy']['spline_params'].keys():
                try:
                    type_here = type(ccl.spline_params[key])
                    value = config['ccl_accuracy']['spline_params'][key]
                    ccl.spline_params[key] = type_here(value)
                except KeyError:
                    logger.warning('The selected spline keyword `%s` is not recognized.',
                                   key)
                except ValueError:
                    logger.warning('The selected value `%s` could not be casted to `%s`.',
                                   value, type_here)
        # Pass along GSL control parameters
        if 'gsl_params' in config['ccl_accuracy'].keys():
            for key in config['ccl_accuracy']['gsl_params'].keys():
                try:
                    type_here = type(ccl.gsl_params[key])
                    value = config['ccl_accuracy']['gsl_params'][key]
                    ccl.gsl_params[key] = type_here(value)
                except KeyError:
                    logger.warning('The selected GSL keyword `%s` is not recognized.', key)
                except ValueError:
                    logger.warning('The selected value `%s` could not be casted to `%s`.',
                                   value, type_here)

    def _unpack_norm_step(self):
        """
        Unpack options to normalize the step size for numerical derivatives.
        """
        if (len(self.par_bounds) < 1) & (self.norm_step):
            self.norm_step = False
            warnings.warn('Parameter bounds not provided -- the step will not be normalized')
        if self.norm_step and len(self.par_bounds) != len(self.var_pars):
            raise ValueError('norm_step needs [min, fiducial, max] for every varied parameter.')
        # Normalize the pivot point given the sampling region
        if self.norm_step:
            self.norm = np.array(self.par_bounds[:, 1]).astype(np.float64) - \
                np.array(self.par_bounds[:, 0]).astype(np.float64)

    def _unpack_parameters_and_var_pars(self):
        """
        Unpack options to load the parameters to vary.
        """
        # We will allow 2 options -- one where we pass something
        # a la cosmosis with parameters and minimum, central, and max
        # we can also allow priors
        if set(['parameters', 'var_pars']).issubset(set(self.config.keys())):
            warnings.warn('Both `parameters` and `var_pars` found in Fisher. \
                        Ignoring `parameters and using fiducial cosmology \
                        as pivot.`')

        if 'parameters' in self.config.keys():
            self.var_pars = list(self.config['parameters'].keys())
            self._validate_amplitude_in_var_pars()
            self._validate_neutrino_var_pars()
            for var in self.var_pars:
                _val = self.config['parameters'][var]
                if isinstance(_val, list):
                    self.x.append(_val[1])
                    self.par_bounds.append([_val[0], _val[-1]])
                else:
                    self.x.append(_val)
                # The data vector was made at the cosmo/systematics value, not this pivot.
                if var in self.pars_fid.keys():
                    fid = self.pars_fid[var]
                elif var in self.req_params.keys():
                    fid = self.req_params[var]
                else:
                    fid = None
                if isinstance(fid, (int, float)) and not np.isclose(fid, self.x[-1]):
                    warnings.warn(f"Fisher pivot {var}={self.x[-1]} differs from the fiducial "
                                  f"{fid} the data vector was generated with.")

        # The other option is to pass just the parameter names and evaluate around
        # the fiducial values
        elif 'var_pars' in self.config.keys():
            self.var_pars = self.config['var_pars']
            self._validate_amplitude_in_var_pars()
            self._validate_neutrino_var_pars()
            for var in self.var_pars:
                if var in self.pars_fid.keys():
                    self.x.append(self.pars_fid[var])
                elif var in self.req_params.keys():
                    self.x.append(self.req_params[var])
                else:
                    raise ValueError(f'The requested parameter {var} is not \
                                    in the list of parameters in the likelihood.')
        # Cast to numpy array (this will be done later anyway)
        self.x = np.array(self.x).astype(np.float64)
        self.par_bounds = np.array(self.par_bounds)

    def _validate_neutrino_fiducial(self):
        """
        Check that the fiducial neutrino masses are not negative.

        CCL accepts negative masses without raising: it clamps a negative total to zero
        (LSSTDESC/CCL#1324) and drops a negative `list` entry, so its cosmology no
        longer matches `Sum(m_nu)` of the fiducial. Raises ValueError on any negative
        mass; warns if a `list` entry is zero, which CCL drops as a massless species.
        """
        masses = np.atleast_1d(self.pars_fid.get('m_nu', 0.0)).astype(float)
        if np.any(masses < 0.0):
            raise ValueError("Fiducial m_nu has negative neutrino masses "
                             f"({self.pars_fid['m_nu']}); masses must be non-negative.")
        if np.ndim(self.pars_fid.get('m_nu', 0.0)) > 0 and np.any(masses == 0.0):
            warnings.warn(f"Fiducial m_nu {self.pars_fid['m_nu']} has a zero mass; CCL treats "
                          "it as a massless species and drops it from the massive ones.")

    def _validate_neutrino_var_pars(self):
        """
        Check that varying the neutrino mass is compatible with the fiducial cosmology.

        Raises ValueError if `m_nu` is varied while the fiducial carries one mass per
        species (`mass_split: 'list'`): the pivot vector holds one scalar per parameter,
        so individual masses cannot be varied, only the total under a scalar split.
        """
        if 'm_nu' not in self.var_pars:
            return
        if np.ndim(self.pars_fid.get('m_nu', 0.0)) > 0:
            raise ValueError(
                "m_nu is listed in var_pars but the fiducial cosmology carries one mass "
                f"per species ({self.pars_fid['m_nu']}), as mass_split='list' does. Vary "
                "the total mass with a scalar split -- equal, normal, inverted or single "
                "-- or drop m_nu from var_pars and keep the masses fixed."
            )

    def _validate_neutrino_step(self):
        """
        Check that the derivative will not step below the smallest physical neutrino mass.

        See `_neutrino_mass_floor`. Without this, `normal` aborts mid-run, `inverted`
        silently uses a negative mass, and the degenerate splits silently halve the
        derivative. Skipped if the fiducial `mass_split` is missing (unknown).
        """
        if 'm_nu' not in self.var_pars:
            return
        floor = _neutrino_mass_floor(self.pars_fid.get('mass_split'))
        if floor is None:
            return
        ind_nu = np.where(np.array(self.var_pars) == 'm_nu')[0][0]
        sum_fid = float(self.x[ind_nu])
        steps = self._steps()
        step = None if steps is None else steps[ind_nu]
        drop = _derivative_probe_drop(self.derivative_method, step,
                                      self.derivative_args, sum_fid)
        if self.norm_step and (self.norm is not None) and 'derivkit' not in \
                self.derivative_method:
            # The step is applied in normalised coordinates, so scale it back.
            drop *= float(self.norm[ind_nu])
        if sum_fid - drop < floor:
            raise ValueError(
                f"mass_split='{self.pars_fid['mass_split']}' admits no total neutrino "
                f"mass below {floor:.5f} eV, but the {self.derivative_method} derivative "
                f"samples down to {sum_fid - drop:.5f} eV from a fiducial of "
                f"{sum_fid:.5f} eV. Raise the fiducial m_nu or shrink the step."
            )

    def _validate_amplitude_in_var_pars(self):
        """
        Check that the varied parameters are consistent with the fiducial
        cosmology's amplitude parameter choice.

        Raises ValueError if:
        - Both sigma8 and A_s are in var_pars (mutually exclusive)
        - sigma8 is in var_pars but A_s was used to build the fiducial cosmology
          (sigma8 is None in pars_fid)
        - A_s is in var_pars but sigma8 was used to build the fiducial cosmology
          (A_s is None in pars_fid)
        """
        if 'sigma8' in self.var_pars and 'A_s' in self.var_pars:
            raise ValueError(
                'Both sigma8 and A_s are listed in var_pars. '
                'These are mutually exclusive amplitude parameters; vary only one.'
            )
        if 'sigma8' in self.var_pars and self.pars_fid.get('sigma8') is None:
            raise ValueError(
                'sigma8 is listed in var_pars but the fiducial cosmology was '
                'constructed with A_s as the amplitude parameter (sigma8 is None '
                'in the fiducial). Remove sigma8 from var_pars or reconstruct '
                'the fiducial cosmology using sigma8.'
            )
        if 'A_s' in self.var_pars and self.pars_fid.get('A_s') is None:
            raise ValueError(
                'A_s is listed in var_pars but the fiducial cosmology was '
                'constructed with sigma8 as the amplitude parameter (A_s is None '
                'in the fiducial). Remove A_s from var_pars or reconstruct '
                'the fiducial cosmology using A_s.'
            )

    def _unpack_mg_parameters(self):
        """
        Unpack options to load modified gravity parameters from the fiducial cosmology
        and add them to the dictionary of fiducial parameters.
        Currently, only the MuSigma parametrization is supported,
        and the expected parameters are:
        - mg_musigma_mu
        - mg_musigma_sigma
        - mg_musigma_c1
        - mg_musigma_c2
        - mg_musigma_lambda0
        """
        if self.pars_fid['mg_parametrization'] is not None:
            warnings.warn("Modified gravity parametrizations are experimental and may not \
                            be fully supported. Use with caution.")
            mg = self.pars_fid.pop('mg_parametrization')
            # mg is a MuSigmaMG object (from cosmo.to_dict()), not a raw dict
            from pyccl.modified_gravity import MuSigmaMG
            if isinstance(mg, MuSigmaMG):
                self.pars_fid['mg_musigma_mu'] = float(mg.mu_0)
                self.pars_fid['mg_musigma_sigma'] = float(mg.sigma_0)
                self.pars_fid['mg_musigma_c1'] = float(mg.c1_mg)
                self.pars_fid['mg_musigma_c2'] = float(mg.c2_mg)
                self.pars_fid['mg_musigma_lambda0'] = float(mg.lambda_mg)
            elif isinstance(mg, dict):
                musigma = mg.get('mu_Sigma', None)
                if musigma is not None:
                    self.pars_fid['mg_musigma_mu'] = float(musigma.get('mu_0', 0.0))
                    self.pars_fid['mg_musigma_sigma'] = float(musigma.get('sigma_0', 0.0))
                    self.pars_fid['mg_musigma_c1'] = float(musigma.get('c1_mg', 1.0))
                    self.pars_fid['mg_musigma_c2'] = float(musigma.get('c2_mg', 1.0))
                    self.pars_fid['mg_musigma_lambda0'] = float(musigma.get('lambda_mg', 0.0))

    def _unpack_baryonic_parameters(self):
        """
        Unpack options to load baryonic parameters from the fiducial cosmology
        and add them to the dictionary of fiducial parameters.
        Currently, baryonic parameters are not implemented.
        """
        if self.pars_fid['baryonic_effects'] is not None:
            warnings.warn("Baryonic effects parameters specified \
                            but not currently implemented. Ignoring these parameters.")
        self.pars_fid.pop('baryonic_effects')

    def get_Om(self):
        """
        Function that calculates the fiducial value of Omega_m from the input fiducial cosmology.

        Returns:
        --------
        Om : float
             Fiducial value of Om evaluated about pars_fid.
        """
        if self.Om is None:
            Om = 0.0
            if 'Omega_c' not in self.var_pars:
                raise ValueError('Require Omega_c to be specified \
                                 when transforming the Fisher matrix to Omega_m')
            if 'Omega_c' in self.pars_fid.keys():
                Om += self.pars_fid['Omega_c']
            if 'Omega_b' in self.pars_fid.keys():
                Om += self.pars_fid['Omega_b']
            if 'm_nu' in self.pars_fid.keys():
                m_nu = _sum_mnu(self.pars_fid['m_nu'])
                if m_nu > 0.0:
                    if 'h' not in self.pars_fid.keys():
                        raise ValueError('Require h to be specified \
                                         when transforming the Fisher matrix to Omega_m with m_nu')
                    h = self.pars_fid['h']
                    Om += m_nu/h/h/mnu_norm
            self.Om = Om
        return self.Om

    def get_S8(self):
        """
        Function that calculates the fiducial value of S8 from the input fiducial cosmology.

        Returns:
        --------
        S8 : float
             Fiducial value of S8 evaluated about pars_fid.
        """
        if self.S8 is None:
            S8 = 0.0
            Om = self.get_Om()
            if 'sigma8' in self.pars_fid.keys():
                sigma_8 = self.pars_fid['sigma8']
                S8 = np.sqrt(Om/0.3) * sigma_8
            else:
                raise ValueError('Require sigma8 to be specified \
                                 when transforming the Fisher matrix to S8')
            self.S8 = S8
        return self.S8

    def _fisher_fid_values(self):
        """
        Fiducial values of `fisher_pars`, as written to `fid_output`.

        Returns:
        --------
        values : np.ndarray
            Fiducial values, in Fisher-matrix order.
        """
        values = np.array(self.x, dtype=np.float64)
        if self.transform_S8 and 'S8' in self.fisher_pars:
            values[self.fisher_pars.index('S8')] = self.get_S8()
        if self.transform_Omega_m and 'Omega_m' in self.fisher_pars:
            values[self.fisher_pars.index('Omega_m')] = self.get_Om()
        return values

    def Jacobian_transform(self):
        """
        Function that returns the Jacobian to transform the basis from:
        - Omega_c -> Omega_m
        - sigma8 -> S8
        and will replace its value in the Fisher matrix.
        If neither transform is specified, this function will return the Identity matrix
        to keep all subsequent operations consistent.

        Returns:
        --------
        J : np.ndarray
            Jacobian transformation matrix evaluated about pars_fid.
        """
        if self.J is None:
            J = np.identity(len(self.x))
            if self.transform_Omega_m:
                Om = self.get_Om()
                ind_c = None
                if 'Omega_c' in self.var_pars:
                    ind_c = np.where(np.array(self.var_pars) == 'Omega_c')[0][0]
                if ind_c is None:
                    raise ValueError('Require Omega_c to be specified \
                                     when transforming the Fisher matrix to Omega_m')
                J[ind_c][ind_c] = 1.0

                if 'Omega_b' in self.var_pars:
                    ind_b = np.where(np.array(self.var_pars) == 'Omega_b')[0][0]
                    J[ind_c][ind_b] = -1.0

                # Omega_c = Omega_m - Omega_b - Omega_nu, so every neutrino-sector
                # entry of this row is -dOmega_m/dpar.
                for par, dOm_dpar in _dOm_dpars_from_neutrinos(self.var_pars,
                                                               self.pars_fid).items():
                    ind_par = np.where(np.array(self.var_pars) == par)[0][0]
                    J[ind_c][ind_par] = -dOm_dpar

                logger.info('Replaced Omega_c with Omega_m in Jacobian')

            if self.transform_S8:
                Om = self.get_Om()
                ind_sigma8 = None
                if 'sigma8' in self.var_pars:
                    ind_sigma8 = np.where(np.array(self.var_pars) == 'sigma8')[0][0]
                if ind_sigma8 is None:
                    raise ValueError('Require sigma8 to be specified \
                                     when transforming the Fisher matrix to S8')
                J[ind_sigma8][ind_sigma8] = 1.0/(np.sqrt(Om/0.3))
                sigma_8 = self.pars_fid['sigma8']

                # have not yet changed to Omega_m basis in dictionaries,
                # consistent in either scenario
                if 'Omega_c' in self.var_pars:
                    ind_c = np.where(np.array(self.var_pars) == 'Omega_c')[0][0]
                    J[ind_sigma8][ind_c] = -0.5 * sigma_8 / Om

                if not self.transform_Omega_m:
                    if 'Omega_b' in self.var_pars:
                        ind_b = np.where(np.array(self.var_pars) == 'Omega_b')[0][0]
                        J[ind_sigma8][ind_b] = -0.5 * sigma_8 / Om
                    # Same derivatives, carried into sigma8 = S8 sqrt(0.3/Omega_m)
                    # by the one chain-rule factor below.
                    for par, dOm_dpar in _dOm_dpars_from_neutrinos(self.var_pars,
                                                                   self.pars_fid).items():
                        ind_par = np.where(np.array(self.var_pars) == par)[0][0]
                        J[ind_sigma8][ind_par] = -0.5 * sigma_8 / Om * dOm_dpar
                logger.info("Replaced sigma8 with S8 in Jacobian")
            self.J = J

        return self.J

    def f(self, x, labels, pars_fid, sys_fid, donorm=False):
        """
        Auxiliary Function that returns a theory vector evaluated at x.
        Labels are the name of the parameters x (with the same length and order).
        Basically it unpacks x, given its labels, into two different dictionaries,
        and then calls compute_new_theory_vector to get the theory vector at x.

        Parameters:
        -----------

        x : float, list or np.ndarray
            Point at which to compute the theory vector.
            If 1D, it should have the same length as `labels`.
            If 2D, it should be square with the same width and length as `labels`.
        labels : list
            Names of parameters to vary.
        pars_fid : dict
            Dictionary containing the fiducial ccl cosmological parameters
        sys_fid: dict
            Dictionary containing the fiducial `systematic` (required) parameters
            for the likelihood.
        norm: bool
            If `True` it normalizes the input parameters vector (useful for derivatives).
        Returns:
        --------
        f_out : np.ndarray
                Theory vector computed at x.
        """
        if len(labels) != len(x):
            raise ValueError('The labels should have the same length as the parameters!')
        else:
            if isinstance(x, list):
                x = np.array(x).astype(np.float64)
            # If we normalize the sampling we need to undo the normalization
            if donorm:
                x = self.norm * x + np.array(self.par_bounds[:, 0]).astype(np.float64)

            def theory_at(xi):
                _pars, _sys_pars = deepcopy(pars_fid), deepcopy(sys_fid)
                camb = (_pars.get('extra_parameters') or {}).get('camb') or {}
                for label, value in zip(labels, xi):
                    if label in pars_fid:
                        _pars[label] = value
                    elif label in sys_fid:
                        _sys_pars[label] = value
                    elif label in camb:
                        # Also in _sys_pars, for consistency
                        camb[label] = _sys_pars[label] = value
                    else:
                        raise ValueError(f'Parameter name {label} not recognized!')
                return self.compute_new_theory_vector(_sys_pars, _pars)

            if x.ndim == 1:
                f_out = theory_at(x)
            elif x.ndim == 2:
                if (x.shape != (len(labels), len(labels))):
                    raise ValueError('The labels should have the same length as the parameters!')
                f_out = [theory_at(xi) for xi in x]
            else:
                raise ValueError('x should be either 1D or 2D array!')
            return np.array(f_out)

    def get_derivatives(self, force=False, method=None, step=None, **kwargs):
        """
        Auxiliary function to compute numerical derivatives of the helper function `f`

        Parameters:
        -----------
        force : bool
            If `True` force recalculation of the derivatives.
        method : str
            Method to compute derivatives, currently only `5pt_stencil`, `numdifftools`
            or `derivkit` are allowed.
        step : float or dict
            Step size for numerical differentiation, overriding the config's (see `_steps`).
        """
        if method is None:
            method = self.derivative_method
        # Compute the derivatives with respect to the parameters in var_pars at x
        if (self.derivatives is None) or (force):
            if self.norm_step and 'derivkit' not in method:
                x_here = (self.x - np.array(self.par_bounds[:, 0]).astype(np.float64)) \
                    * 1/self.norm
            elif self.norm_step and 'derivkit' in method:
                warnings.warn('norm_step is not applied to derivkit. Forcing norm_step to False '
                              'and continuing.')
                self.norm_step = False
                x_here = self.x
            else:
                x_here = self.x
            steps = self._steps(step, method)
            if steps is not None:
                logger.info('Derivative steps (%s): %s', method, dict(zip(self.var_pars, steps)))

            if '5pt_stencil' in method:
                self.derivatives = five_pt_stencil(lambda y: self.f(y, self.var_pars, self.pars_fid,
                                                   self.req_params, donorm=self.norm_step),
                                                   x_here, h=steps)
            elif 'numdifftools' in method:
                import numdifftools as nd
                if kwargs != {}:
                    logger.info('Overwriting config-specified numdifftools kwargs')
                    kwargs = kwargs
                else:
                    kwargs = self.derivative_args

                jacobian_calc = nd.Jacobian(lambda y: self.f(y, self.var_pars, self.pars_fid,
                                                             self.req_params,
                                                             donorm=self.norm_step),
                                            step=np.array(steps),
                                            **kwargs)
                self.derivatives = jacobian_calc(x_here).T
            elif 'derivkit' in method:
                from derivkit.calculus_kit import CalculusKit
                if kwargs != {}:
                    logger.info('Overwriting config-specified derivkit kwargs')
                    kwargs = kwargs
                elif self.derivative_args != {}:
                    # Copy to avoid losing dictionary when popping
                    kwargs = dict(self.derivative_args)
                else:
                    logger.info('Using default Augur derivkit kwargs')
                    kwargs = {'method': 'adaptive', 'n_workers': 1, 'n_points': 27, 'ridge': 1.e-8}
                    if steps is None:  # per-parameter steps replace derivkit's own spacing
                        kwargs.update(spacing='1%', base_abs=1.e-3)

                if steps is None:
                    h, u0, shift = np.ones(len(x_here)), x_here, 0.
                else:
                    h, u0, shift = np.asarray(steps, dtype=np.float64), np.zeros(len(steps)), x_here
                    kwargs[_derivkit_step_key(kwargs)] = 1.
                method_here = kwargs.pop('method', 'adaptive')
                n_workers = kwargs.pop('n_workers', 1)
                # derivkit does not take per-parameter steps, so we rescale and define g(u)
                # to differentiate in rescaled physical units. Avoids needing to change
                # base_abs weirdly for parameter values with different orders of magnitude.
                calc_kit = CalculusKit(function=lambda u: self.f(shift + h * np.asarray(u),
                                                                 self.var_pars, self.pars_fid,
                                                                 self.req_params),
                                       x0=u0)
                # By the chain rule, dg/du_j = h_j * df/dx_j,
                # so we divide each row by h_j to get df/dx_j (scaling back).
                self.derivatives = calc_kit.jacobian(method=method_here, n_workers=n_workers,
                                                     **kwargs).T / h[:, None]
            else:
                raise ValueError(f'Selected method: `{method}` is not available. \
                                 Please select 5pt_stencil, numdifftools, or derivkit.')
            if (self.norm is not None) and (self.norm_step):
                self.derivatives /= self.norm[:, None]
            return self.derivatives
        else:
            return self.derivatives

    def add_gaussian_priors(self, save_txt=True):
        """
        Auxiliary function to add user-specified Gaussian priors to parameters.
        Called immediately after calculating the Fisher matrix if gaussian_priors
        header is specified.

        Parameters:
        -----------
        save_txt : bool
            Save files of the Fisher + Gaussian prior matrix and Gaussian prior-only

        Returns:
        Fij_with_gprior : np.ndarray
            Fisher matrix with Gaussian priors added in.
        """

        # 1) transformed parameters are specified (Omega_m or S8)
        # if they are, we check and make sure Omega_c/sigma8 priors not speficied
        # then we J transform, and apply 1/sigma^2 to the digaonal
        # 2) otherwise, just apply the J to the prior-only matrix and sum to Fij_with_prior
        if self.Fij_with_gprior is None:

            indices = []
            prior_widths = {gvar: self.gpriors[i] for i, gvar in enumerate(self.gprior_pars)}
            direct_prior_widths = []
            ind_sigma8 = None
            ind_c = None
            ind_m = None
            ind_S8 = None
            for gvar in self.gprior_pars:
                if gvar in self.var_pars:
                    indices.append(np.where(np.array(self.var_pars) == gvar)[0][0])
                    direct_prior_widths.append(prior_widths[gvar])
                elif gvar == 'Omega_m' and self.transform_Omega_m:
                    ind_c = np.where(np.array(self.var_pars) == 'Omega_c')[0][0]
                    ind_m = self.gprior_pars.index(gvar)
                    if 'Omega_c' in self.gprior_pars:
                        raise ValueError('Cannot set priors for both Omega_c and Omega_m')
                elif gvar == 'S8' and self.transform_S8:
                    ind_sigma8 = np.where(np.array(self.var_pars) == 'sigma8')[0][0]
                    ind_S8 = self.gprior_pars.index(gvar)
                    if 'sigma8' in self.gprior_pars:
                        raise ValueError('Cannot set priors for both sigma8 and S8')
                else:
                    warnings.warn(f'The requested prior `{gvar}` is not recognized. \
                                       Please make sure that it is part of your model.')

            self.Fij_with_gprior = deepcopy(self.Fij)
            gprior_only = np.zeros((len(self.Fij), len(self.Fij)))
            for i, width in enumerate(direct_prior_widths):
                j = indices[i]
                gprior_only[j][j] += 1.0/width**2

            J = self.Jacobian_transform()
            gprior_only = J.T @ gprior_only @ J
            if ind_sigma8 is not None and ind_S8 is not None:
                gprior_only[ind_sigma8][ind_sigma8] = 1.0/prior_widths['S8']**2
            if ind_c is not None and ind_m is not None:
                gprior_only[ind_c][ind_c] = 1.0/prior_widths['Omega_m']**2

            self.Fij_with_gprior += gprior_only

            if save_txt:
                np.savetxt(_check_path_exists(self.config['output']+".priors_only"), gprior_only)
                np.savetxt(_check_path_exists(self.config['output']+".with_priors"),
                           self.Fij_with_gprior)

        return self.Fij_with_gprior

    def add_external_fisher(self, fisher, fiducials, rename=None, marginalize=(), priors=None,
                            extend=False):
        """
        Add an independent Fisher matrix, saved in Augur's output format, to this run's.
        The sum is `Fij_combined`, which has no Gaussian priors of this run.

        Cosmological parameters (`COSMO_PARAMS`) are matched by name, after renaming, with
        this run's and other externals', and a warning is given if their fiducial values
        differ. Every other external parameter is the external's own: it must be
        marginalized over, kept with `extend`, or, if it has the name of a nuisance
        parameter of this run, it is treated as that parameter (with a warning). A matrix
        that agrees with one already added, or with this run's, on every parameter they
        share is rejected, so that no analysis is counted twice. The data of the analyses
        are assumed to be independent.

        Parameters:
        -----------
        fisher : str
            Path to the external Fisher matrix, as written to `fisher: output`.
        fiducials : str
            Path to its parameter file, as written to `fisher: fid_output`.
        rename : dict, optional
            Maps external parameter names to this run's names.
        marginalize : list of str or 'nuisance', optional
            External parameters, named after renaming, to integrate out before adding.
            'nuisance' integrates out all of the external's own parameters.
        priors : dict, optional
            Gaussian prior widths on the external's own parameters, which that analysis
            assumes; added before marginalizing. Priors on cosmological parameters belong
            under `gaussian_priors`.
        extend : bool, optional
            If `True`, external parameters that are not marginalized and not in this run are
            added to the combined matrix after this run's. Cosmological ones keep their
            names, so externals that share them combine; the external's own are named
            `{name}_{file name}`, e.g. `lens0_bias_desi_fisher`, so they never merge.
        """
        path = os.path.realpath(fisher)
        if 'output' in self.config and path == os.path.realpath(self.config['output']):
            raise ValueError(f'{fisher} is the output of this run.')
        if path.endswith(('.with_priors', '.priors_only', '.combined')):
            raise ValueError(f'{fisher} includes priors or other external Fisher matrices. '
                             'Add the Fisher matrix without them instead.')
        F_ext, ext_names, ext_fid = read_fisher_from_file(fisher, fiducials, rename)
        for other, ext in self.external_fishers.items():
            if _same_on_common(F_ext, ext_names, ext['fisher'], ext['names']):
                raise ValueError(f'{fisher} matches {other}, which was already added, on '
                                 'every parameter they share.')

        names = self.fisher_pars
        own = [name for name in ext_names if name not in COSMO_PARAMS]
        if isinstance(marginalize, str):
            marginalize = own if marginalize == 'nuisance' else [marginalize]
        missing = sorted(set(marginalize) - set(ext_names))
        if missing:
            raise ValueError(f'Cannot marginalize over {missing}: they are not parameters '
                             f'in {fiducials}.')
        priors = priors or {}
        not_own = sorted(set(priors) - set(own))
        if not_own:
            raise ValueError(f'{fisher}: priors are for the external\'s own parameters, not '
                             f'{not_own}. Put priors on cosmological parameters under '
                             '`gaussian_priors`.')
        F_marg, marg_names = F_ext.copy(), ext_names
        for name, width in priors.items():
            if float(width) <= 0:
                raise ValueError(f'{fisher}: the prior width of {name} must be positive.')
            F_marg[ext_names.index(name), ext_names.index(name)] += 1.0 / float(width)**2
        if len(marginalize) > 0:
            F_marg, marg_names = _marginalize(F_marg, ext_names, set(marginalize))

        if extend:
            stem = os.path.splitext(os.path.basename(fisher))[0]
            new = {name: f'{name}_{stem}' for name in marg_names if name in own}
            taken = [x for x in new.values()
                     if x in names or any(x in e['kept'] for e in self.external_fishers.values())]
            if taken:
                raise ValueError(f'{fisher}: {taken} are already parameters of the combined '
                                 'matrix; give the external file a different name.')
            kept = [new.get(name, name) for name in marg_names]
        else:
            kept = marg_names
            # TODO: convert external Fishers in another basis (Omega_m vs Omega_c, S8 vs
            # sigma8) with a Jacobian. Need fiducial values. Currently, users have the option
            # either to extend the Fisher matrix with its parameters or marginalize them out.
            unknown = [name for name in kept if name not in names]
            if unknown:
                moved = {n: self.replaced_pars[n] for n in unknown if n in self.replaced_pars}
                raise ValueError(f'{fisher}: {unknown} are not parameters of this run. Rename '
                                 'them to match, list them under marginalize, or use extend.' +
                                 (f' This run reports {list(moved.values())} in place of '
                                  f'{list(moved)}.' if moved else ''))
            shared = [name for name in kept if name in own]
            if shared:
                warnings.warn(f'{fisher} shares the nuisance parameters {shared} with this run, '
                              'so they are treated as the same parameters. Use extend or '
                              'marginalize if not.')
        fid = dict(zip(names, self._fisher_fid_values()))
        for ext in self.external_fishers.values():
            fid.update({k: v for k, v in ext['fiducials'].items() if k not in fid})
        mismatched = {k: (ext_fid[n], fid[k]) for k, n in zip(kept, marg_names) if k in fid
                      and not np.isclose(ext_fid[n], fid[k], rtol=1.e-4, atol=1.e-8)}
        if mismatched:
            warnings.warn(f'{fisher}: fiducial values differ (this external, combined): '
                          f'{mismatched}. Adding it anyway.')

        self.external_fishers[path] = {'names': ext_names, 'fisher': F_ext, 'kept': kept,
                                       'kept_fisher': F_marg,
                                       'fiducials': {k: ext_fid[n]
                                                     for k, n in zip(kept, marg_names)}}
        self.Fij_combined = None
        logger.info('Added the external Fisher matrix %s', fisher)

    def get_combined_fisher(self, save_txt=True):
        """
        Sum of this run's Fisher matrix and every external one added with
        `add_external_fisher`. Gaussian priors are not included.

        Parameters:
        -----------
        save_txt : bool
            If `True`, saves the combined matrix to `{output}.combined` and its parameters to
            `{fid_output}.combined`.

        Returns:
        --------
        Fij_combined : np.ndarray
            Combined Fisher matrix over `combined_pars`: this run's parameters, then those
            the external matrices add with `extend`.
        """
        if self.Fij is None:
            self.get_fisher_matrix(save_txt=save_txt)
        if self.Fij_combined is None:
            for path, ext in self.external_fishers.items():
                if _same_on_common(ext['fisher'], ext['names'], self.Fij, self.fisher_pars):
                    raise ValueError(f'{path} matches this run on every parameter they share.')
            fid = dict(zip(self.fisher_pars, self._fisher_fid_values()))
            for ext in self.external_fishers.values():
                fid.update({k: v for k, v in ext['fiducials'].items() if k not in fid})
            self.combined_pars = list(fid)
            n = len(self.Fij)
            self.Fij_combined = np.zeros((len(fid), len(fid)))
            self.Fij_combined[:n, :n] = self.Fij
            for ext in self.external_fishers.values():
                ind = [self.combined_pars.index(name) for name in ext['kept']]
                self.Fij_combined[np.ix_(ind, ind)] += ext['kept_fisher']
            if save_txt:
                write_fisher_to_file(self.Fij_combined, self.combined_pars, fid,
                                     _check_path_exists(self.config['output'] + '.combined'),
                                     _check_path_exists(self.config['fid_output'] + '.combined'))
        return self.Fij_combined

    def get_fisher_matrix(self, method=None, save_txt=True, **kwargs):
        """
        Method to compute the Fisher matrix. It will use the cached derivatives
        and Fisher matrix if they are already computed, otherwise it will compute
        them. self.Fij is always the Fisher matrix without priors,
        self.Fij_with_gprior is the Fisher matrix with Gaussian priors added in, if specified.

        Parameters:
        -----------
        method : str
            Method to compute derivatives, `numdifftools` or `derivkit` are allowed.
        save_txt : bool
            If `True`, saves the Fisher matrix and derivatives to text files in the output
            directory specified in the config.
        **kwargs:
            Additional keyword arguments to pass to the derivative method (e.g. numdifftools
            or derivkit kwargs).

        Returns:
        --------
        Fij : np.ndarray
            Fisher matrix evaluated at the fiducial cosmology and transformed to the specified
            parameter basis, without any additional priors.
        """
        if self.derivatives is None:
            self.get_derivatives(method=method, **kwargs)
        if self.Fij is None:
            self.Fij = np.einsum('il, lm, jm', self.derivatives, self.lk.inv_cov, self.derivatives)

            J = self.Jacobian_transform()
            self.Fij = J.T @ self.Fij @ J

            if save_txt:
                fid_values = dict(zip(self.fisher_pars, self._fisher_fid_values()))
                write_fisher_to_file(self.Fij, self.fisher_pars, fid_values,
                                     _check_path_exists(self.config['output']),
                                     _check_path_exists(self.config['fid_output']))
                fid = self.f(self.x, self.var_pars, self.pars_fid, self.req_params)
                np.savetxt(_check_path_exists(self.config['output']+".theory_vector"), fid)
                np.savetxt(_check_path_exists(self.config['output']+".derivatives"),
                           self.derivatives)
        if self.gprior_pars is not None:
            logger.info('adding priors')
            self.add_gaussian_priors(save_txt=save_txt)
        if self.external_fishers:
            self.get_combined_fisher(save_txt=save_txt)

        return self.Fij

    def get_fisher_bias(self, force=False, method=None, save_txt=True, use_fid=False,
                        use_priors=None, use_external=None):
        """
        Compute Fisher bias following the generalized Amara formalism
        More details in Bianca's thesis and the note here:
        https://github.com/LSSTDESC/augur/blob/note_bianca/note/main.tex

        By default the bias uses this run's Fisher matrix alone, self.Fij. `use_priors` adds
        the Gaussian priors and `use_external` the external Fisher matrices, which are
        taken to be unbiased.

        The sign convention follows the note linked above, <theta_{i} - theta_{i}^{ref}> = bi,
        where theta_{i} are the parameters of interest and theta_{i}^{ref} are the reference
        parameters about which the Fisher matrix is evaluated (e.g. the fiducial cosmology).
        The bias is then given by bi = F^-1 @ Bj, where Bj = biased_cls^T @ inv_cov @ derivatives.
        The biased_cls are the differences between the biased theory vector and either the fiducial
        theory vector or the original theory vector evaluated at the pivot point,
        depending on the value of `use_fid`.

        The method allows the usage of externally calculated "systematics"
        They should have the same ells as the original data-vector
        and the same length, and should be provided in the form of a text file with a column named
        `dv_sys` and the same number of rows as the data vector. If no external systematics are
        provided, the code will calculate the biased theory vector internally by evaluating the
        theory at a new point in parameter space defined by `bias_params` in the config, which
        should be a dictionary of parameter names and values to bias.

        Paramters:
        ----------
        force : bool
            If `True` force recalculation of the derivatives and Fisher matrix if they are
            already cached.
        method : str
            Method to compute derivatives, `numdifftools` or `derivkit` are allowed.
        save_txt : bool
            If `True`, saves the biased parameter shifts and biased theory vector to text files.
        use_fid : bool
            If `True`, the bias will be calculated with respect to the fiducial theory vector
            instead of the theory vector evaluated at the pivot point. This can be useful if the
            pivot point is.
        use_priors : bool, optional
            If `True`, adds the Gaussian priors to the Fisher matrix used for the bias. Defaults
            to `fisher_bias: use_priors` in the config, else `False`. The bias is saved to
            `{fid_output}.biased_params.with_priors`.
        use_external : bool, optional
            If `True`, adds the external Fisher matrices to the Fisher matrix used for the bias.
            Defaults to `fisher_bias: use_external` in the config, else `False`. The bias is
            saved to `{fid_output}.biased_params.combined`.
        """
        bias_cfg = self.config.get('fisher_bias', {})
        use_priors = bias_cfg.get('use_priors', False) if use_priors is None else use_priors
        use_external = bias_cfg.get('use_external', False) if use_external is None \
            else use_external
        if use_priors and self.gprior_pars is None:
            raise ValueError('use_priors needs `gaussian_priors` in the config.')
        if use_external and not self.external_fishers:
            raise ValueError('use_external needs external Fisher matrices; add them with '
                             '`external_fishers` or add_external_fisher.')

        if self.derivatives is None:
            self.get_derivatives(force=force, method=method)

        if self.Fij is None:
            self.get_fisher_matrix(method=method, save_txt=save_txt)

        # The data-vector shift is computed once; only the Fisher matrix changes between calls.
        if self.Bj is None:
            _calculate_biased_cls = True

            # Try to read the biased data vector
            if 'biased_dv' in self.config['fisher_bias']:
                _sys_path = self.config['fisher_bias']['biased_dv']
                if (len(_sys_path) < 1) or (os.path.exists(_sys_path) is False):
                    _calculate_biased_cls = True
                else:
                    if ('.dat' in _sys_path) or ('.txt' in _sys_path):
                        _format = 'ascii'
                    elif ('.fits' in _sys_path):
                        _format = 'fits'
                    else:
                        _format = None
                    biased_cls = astropy.table.Table.read(_sys_path, format=_format)
                    if len(biased_cls) != len(self.lk.get_data_vector()):
                        raise ValueError('The length of the provided Cls should be equal \
                                        to the length of the data-vector')
                    _calculate_biased_cls = False
                    if use_fid:
                        self.biased_cls = biased_cls['dv_sys'] - self.data_fid
                    else:
                        self.biased_cls = biased_cls['dv_sys'] - self.f(self.x,
                                                                        self.var_pars,
                                                                        self.pars_fid,
                                                                        self.req_params,
                                                                        donorm=False)
            # If there's no biased data vector, calculate it
            if _calculate_biased_cls:
                _x_here = []
                _labels_here = []
                # We are allowed to bias in the CCL basis, so we can comment this out.
                # Checks to make sure we are in the CCL basis
                # if self.transform_S8 or self.transform_Omega_m:
                #     raise ValueError("Fisher Biasing involving
                #                       derived parameters is ill-defined.")
                if 'bias_params' in self.config['fisher_bias'].keys():
                    _pars_here = deepcopy(self.pars_fid)
                    _sys_here = deepcopy(self.req_params)
                    for key, value in self.config['fisher_bias']['bias_params'].items():
                        if key in _pars_here.keys():
                            _pars_here[key] = value
                            _x_here.append(value)
                            _labels_here.append(key)
                        elif key in _sys_here.keys():
                            _sys_here[key] = value
                            _x_here.append(value)
                            _labels_here.append(key)
                        else:
                            raise ValueError(f'The requested parameter `{key}` is not recognized. \
                                            Please make sure that it is part of your model.')
                else:
                    raise ValueError('bias_params is required if no biased_dv file is passed')
                if use_fid:
                    self.biased_cls = self.f(_x_here, _labels_here, _pars_here, _sys_here,
                                             donorm=False) - self.data_fid
                else:
                    self.biased_cls = self.f(_x_here, _labels_here, _pars_here, _sys_here,
                                             donorm=False) - self.f(self.x, self.var_pars,
                                                                    self.pars_fid,
                                                                    self.req_params,
                                                                    donorm=False)
            J = self.Jacobian_transform()
            # transform to new basis
            self.Bj = J.T @ np.einsum('l, lm, jm', self.biased_cls, self.lk.inv_cov,
                                      self.derivatives)

        # Fisher already in new basis. The external matrices are taken to be unbiased, and any
        # parameters they add are marginalized over.
        n = len(self.Fij)
        fisher, suffix = self.Fij, ''
        if use_external:
            fisher, suffix = self.get_combined_fisher(save_txt=False), '.combined'
        if use_priors:
            fisher = fisher.copy()
            fisher[:n, :n] += self.add_gaussian_priors(save_txt=False) - self.Fij
            suffix += '.with_priors'
        shift = np.zeros(len(fisher))
        shift[:n] = self.Bj
        self.bi = np.einsum('ij, j', np.linalg.inv(fisher), shift)[:n]

        if save_txt:
            tab_out = Table(self.bi, names=self.fisher_pars)
            tab_out.write(_check_path_exists(self.config['fid_output'] + '.biased_params' + suffix),
                          format='ascii', overwrite=True)
            np.savetxt(_check_path_exists(self.config['output']+".theory_vector_biased"),
                       self.biased_cls)
        return self.bi

    def compute_new_theory_vector(self, _sys_pars, _pars):
        """
        Utility function to update the likelihood and modeling tool objects to use a new
        set of parameters and compute a new theory prediction

        Parameters:
        -----------
        _sys_pars : dict,
            Dictionary containing the "systematic" modeling parameters.
        _pars : dict,
            Dictionary containing the cosmological parameters

        Returns:
        --------
        f_out : ndarray,
            Predicted data vector for the given input parameters _sys_pars, _pars.
        """
        f_out = compute_new_theory_vector(self.lk, self.tools, _sys_pars, _pars)

        return f_out
