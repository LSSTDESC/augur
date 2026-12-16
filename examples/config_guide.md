# Augur Configuration Guide

This document describes the structure and options of the Augur YAML configuration
file used to set up Fisher matrix forecasts for LSST DESC two-point analyses.

## Overview

Augur reads a single YAML file that defines everything needed to:

1. **Generate** a fiducial data vector and covariance matrix (stored as a SACC file).
2. **Analyze** the data vector via Fisher matrix forecasting.
3. **Postprocess** results into triangle plots and LaTeX tables.

Augur needs firecrown 1.16.0 or newer, and therefore Python 3.12 or newer. Importing
Augur with an older firecrown raises an `ImportError`.

### Jinja2 Templating

The config file supports **Jinja2 template expressions**. This lets you reference
environment variables anywhere:

```yaml
input_file: "{{ env['AUGUR_DIR'] }}/data/srd_source_bins_y1.txt"
```

Make sure the relevant environment variables (e.g. `AUGUR_DIR`) are set before
running Augur.

### Running Augur

From the command line:

```bash
augur config.yml [-v]
```

Or via Python:

```python
from augur.generate import generate
from augur.analyze import Analyze
from augur.postprocess import postprocess

# Generate fiducial data vector
lk = generate('config.yml', return_all_outputs=False)

# Run Fisher analysis
ao = Analyze('config.yml')
ao.get_fisher_bias(method='numdifftools')

# Postprocess results
postprocess('config.yml')
```

### Reusing an existing SACC (`use_sacc`)

`generate` can build the likelihood from a SACC file you already have, instead of
generating one. Its data vector and covariance are used as stored:

```python
import sacc
from augur.generate import generate

S = sacc.Sacc.load_fits('my_data.sacc')
lk, S, tools, req_params = generate('config.yml', use_sacc=S, sacc_path='my_data.sacc',
                                    return_all_outputs=True)
```

Pass `likelihood=lk, tools=tools, req_params=req_params` to `Analyze` to run a Fisher
forecast on it.

- **With `Firecrown_Factory`**, the config decides what enters the likelihood. Listed
  pairs get the config's scale cuts. Every pair in the SACC that no statistics section
  lists is excluded, including whole data types the config leaves out.
- **Tracer order:** the SACC must store each pair in the order Augur names it, which is
  the SACC convention (source before lens for galaxy-galaxy lensing). A pair stored the
  other way round is kept without its cuts, with a warning.
- **Without `Firecrown_Factory`**, the SACC is read as stored. Augur raises an error if it
  holds bins beyond the config's cuts; pass a SACC already cut to the config instead.
- **Not supported yet:** real-space statistics. The config also needs a `statistics`
  section.

---

## Configuration Sections

### `general`

Top-level flags controlling analysis behavior.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `ignore_scale_cuts` | `bool` | `False` | If `True`, the data vector keeps every bin: no scale cut is applied to it. |
| `ignore_scale_cuts_likelihood` | `bool` | `False` | If `True`, the likelihood keeps every bin too. Cannot be `True` while `ignore_scale_cuts` is `False`. See [Scale cuts](#scale-cuts). |
| `bandpower_windows` | `str` or `None` | `None` | `'tophat'` adds top-hat bandpower windows to the SACC; `None` adds none. `'namaster'` is not implemented on this branch. Top-hat bands currently leave out both edge multipoles, and the last band is cut short at its centre. |

```yaml
general:
    ignore_scale_cuts: False
```

---

### `cosmo`

Defines the fiducial cosmology. All keys are passed directly to `pyccl.Cosmology(...)`.

| Key | Type | Description |
|-----|------|-------------|
| `Omega_c` | `float` | Cold dark matter density parameter. |
| `Omega_b` | `float` | Baryon density parameter. |
| `h` | `float` | Dimensionless Hubble parameter ($H_0 / 100$). |
| `n_s` | `float` | Scalar spectral index. |
| `sigma8` | `float` | RMS matter fluctuation in 8 $h^{-1}$ Mpc spheres. **Mutually exclusive** with `A_s`. |
| `A_s` | `float` | Scalar amplitude of primordial power spectrum. **Mutually exclusive** with `sigma8`. |
| `w0` | `float` | Dark energy equation of state parameter $w_0$. |
| `wa` | `float` | Dark energy equation of state time derivative $w_a$. |
| `Omega_k` | `float` | Curvature density parameter. |
| `m_nu` | `float` | Sum of neutrino masses in eV. |
| `transfer_function` | `str` | Transfer function. Options: `'boltzmann_camb'` (default), `'boltzmann_class'`, `'eisenstein_hu'`, `'bbks'`. |
| `matter_power_spectrum` | `str` | Nonlinear matter power spectrum method (e.g. `'halofit'`). |
| `extra_parameters` | `dict` | Nested dictionary for backend-specific settings. |

#### CAMB-specific extra parameters

```yaml
cosmo:
    extra_parameters:
        camb:
            dark_energy_model: 'ppf'
            halofit_version: 'takahashi'
```

Supported `halofit_version` values that trigger HMCode baryon feedback:
`'mead2020_feedback'`, `'mead'`, `'mead2015'`, `'mead2016'`.

#### Modified gravity

Augur supports the $\mu$–$\Sigma$ parametrization for modified gravity via
`pyccl`. Include the `mg_parametrization` sub-key under `cosmo` and set the
transfer function to `boltzmann_isitgr`:

```yaml
cosmo:
    mg_parametrization:
        mu_Sigma:
            mu_0: 0.0
            sigma_0: 0.0
            c1_mg: 1.0
            c2_mg: 1.0
            lambda_mg: 0.0
    transfer_function: boltzmann_isitgr
    matter_power_spectrum: linear
```

The corresponding Fisher parameters are named `mg_musigma_mu`, `mg_musigma_sigma`,
`mg_musigma_c1`, `mg_musigma_c2`, and `mg_musigma_lambda0`.
See [srd_y1_3x2_mg.yml](srd_y1_3x2_mg.yml) for a complete example.

---

### `systematics`

Defines **fiducial values** of all nuisance/systematic parameters. These are
passed to the Firecrown likelihood as a `ParamsMap` and serve as the pivot point
for Fisher derivatives.

#### Source (weak lensing) systematics

| Key pattern | Description |
|-------------|-------------|
| `src{i}_mult_bias` | Multiplicative shear bias for source bin `i` (typically `0.0`). |
| `src{i}_delta_z` | Photo-z shift for source bin `i` (typically `0.0`). |

#### Intrinsic alignment parameters

| Key | Description |
|-----|-------------|
| `ia_bias` | IA amplitude $A_{\mathrm{IA}}$ (NLA model). |
| `alphaz` | IA redshift power-law slope $\alpha_z$. |
| `z_piv` | IA pivot redshift $z_{\mathrm{piv}}$. |

#### Lens (number counts) systematics

| Key pattern | Description |
|-------------|-------------|
| `lens{i}_bias` | Linear galaxy bias for lens bin `i`. |
| `lens{i}_alphaz` | Lens bias redshift evolution slope. |
| `lens{i}_z_piv` | Lens bias pivot redshift. |
| `lens{i}_alphag` | Lens bias magnitude slope. |
| `lens{i}_delta_z` | Photo-z shift for lens bin `i`. |
| `lens{i}_sigma_z` | Photo-z stretch factor for lens bin `i` (typically `1.0`). |

```yaml
systematics:
    src0_mult_bias: 0.0
    src0_delta_z: 0.0
    ia_bias: 5.717
    alphaz: -0.47
    z_piv: 0.3
    lens0_bias: 1.562362
    lens0_delta_z: 0.0
    lens0_sigma_z: 1.0
```

---

### `Firecrown_Factory`

Configures the Firecrown likelihood using the factory pattern. When present,
Augur builds the likelihood from factory objects instead of manually assembling
two-point statistics. Scale cuts that apply only to the likelihood need the factory;
see [Scale cuts](#scale-cuts).

```yaml
Firecrown_Factory:
    TwoPointFactory:
        correlation_space: harmonic
        number_counts_factories:
            - type_source: default
              global_systematics: []
              include_rsd: false
              per_bin_systematics:
                - {type: PhotoZShiftandStretchFactory}
                - {type: LinearBiasSystematicFactory}
        weak_lensing_factories:
            - type_source: default
              global_systematics:
                - {type: LinearAlignmentSystematicFactory, alphag: 1}
              per_bin_systematics:
                - {type: MultiplicativeShearBiasFactory}
                - {type: PhotoZShiftFactory}
        cmb_factories: []
        int_options: null
```

#### Top-level keys

| Key | Description |
|-----|-------------|
| `correlation_space` | `'harmonic'` ($C_\ell$), or `'real'` for [`statistics_real_space`](#statistics_real_space). |
| `number_counts_factories` | List of factory configs for galaxy number counts probes. |
| `weak_lensing_factories` | List of factory configs for weak lensing probes. |
| `cmb_factories` | List of CMB lensing factories, needed for [`cmb_lensing`](#cmb_lensing); `[]` otherwise. |
| `int_options` | Integration options (`null` for defaults). |

#### Per-factory keys

| Key | Description |
|-----|-------------|
| `type_source` | Source type: `'default'`. |
| `global_systematics` | List of systematic factories shared across all bins. |
| `per_bin_systematics` | List of systematic factories applied per bin. |
| `include_rsd` | (number counts only) Include redshift-space distortions. |

#### Available systematic factory types

| Type | Use for | Notes |
|------|---------|-------|
| `PhotoZShiftFactory` | Source photo-z shifts | |
| `PhotoZShiftandStretchFactory` | Lens photo-z shift + stretch | |
| `MultiplicativeShearBiasFactory` | Source multiplicative shear bias | |
| `LinearBiasSystematicFactory` | Lens linear galaxy bias | |
| `LinearAlignmentSystematicFactory` | NLA intrinsic alignment | Accepts `alphag` parameter |
| `TattAlignmentSystematicFactory` | TATT IA model | Accepts `include_z_dependence` |

---

### `ccl_accuracy`

Fine-tunes numerical accuracy parameters in `pyccl`.

```yaml
ccl_accuracy:
    spline_params:
        K_MAX_SPLINE: 100
    gsl_params:
        INTEGRATION_EPSREL: 1e-6
        INTEGRATION_LIMBER_EPSREL: 1e-2
```

| Sub-section | Description |
|-------------|-------------|
| `spline_params` | Overrides for `pyccl.spline_params` (e.g. `K_MAX_SPLINE`). |
| `gsl_params` | Overrides for `pyccl.gsl_params` (e.g. `INTEGRATION_EPSREL`, `INTEGRATION_LIMBER_EPSREL`). |

---

### `pt_calculator`

Configures a perturbation theory calculator passed to Firecrown's `ModelingTools`.
If omitted, no PT calculator is used.

```yaml
pt_calculator:
    type: eulerian_pt_calculator
    with_NC: False
    with_IA: True
    log10k_min: -4
    log10k_max: 2
    nk_per_decade: 80
    with_matter_1loop: False
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `type` | `str` | `'eulerian_pt_calculator'` | Calculator type. Options: `'eulerian_pt_calculator'`, `'lagrangian_pt_calculator'`, `'bacco_lbias_calculator'`. |

All other keys are passed directly to the corresponding `pyccl.nl_pt` constructor.

---

### `hm_calculator`

Configures a halo model calculator passed to Firecrown's `ModelingTools`.
If omitted, no halo model calculator is used. All keys are passed directly to
`pyccl.hm.HaloModelCalculator(...)`.

```yaml
hm_calculator:
    mass_function: 'tinker10'
    halo_bias: 'tinker10'
```

---

### `sources`

Configures **weak lensing source (shear) tracers**.

| Key | Type | Required | Description |
|-----|------|----------|-------------|
| `nbins` | `int` | Yes | Number of source tomographic bins. Tracers are named `src0` … `src{nbins-1}`. |
| `ndens` | `float` or `list` | Yes | Galaxy number density in arcmin⁻². Scalar = total across bins; list = per-bin. |
| `ellipticity_error` | `float` | Yes | per-component ellipticity error ($\sigma_e$). Enters shape noise: $N_\ell = \sigma_e^2 / \bar{n}$. |
| `Nz_type` | `str` or `list[str]` | Yes | Redshift distribution class. See below. |
| `Nz_kwargs` | `dict` | Yes | Keyword arguments for the `Nz_type` constructor. |

Shear bias, photo-z shifts and intrinsic alignments are set in
[`systematics`](#systematics).

#### Available `Nz_type` options

| Type | Description | Required `Nz_kwargs` |
|------|-------------|---------------------|
| `ZDistFromFile` | Load $n(z)$ from a text or numpy file. | `input_file`, `format` (`'ascii'` or `'npy'`) |
| `SourceSRD2018` | Analytic SRD 2018 source $n(z)$. | `Nz_alpha`, `Nz_z0`, `Nz_sigmaz` |
| `LensSRD2018` | Analytic SRD 2018 lens $n(z)$. | `Nz_width`, `Nz_center`, `Nz_sigmaz`, `Nz_alpha`, `Nz_z0` |

`ZDist` is a base class reserved for user-defined $n(z)$ functions and is rejected.

```yaml
sources:
    nbins: 5
    ndens: 10
    ellipticity_error: 0.26
    Nz_type: 'ZDistFromFile'
    Nz_kwargs:
        input_file: "{{ env['AUGUR_DIR'] }}/data/srd_source_bins_y1.txt"
        format: 'ascii'
```

---

### `lenses`

Configures **galaxy number counts (lens) tracers**. Structure mirrors `sources`.

| Key | Type | Required | Description |
|-----|------|----------|-------------|
| `nbins` | `int` | Yes | Number of lens tomographic bins. Tracers named `lens0` … `lens{nbins-1}`. |
| `ndens` | `float` or `list` | Yes | Number density in arcmin⁻². |
| `Nz_type` | `str` or `list[str]` | Yes | Same options as `sources.Nz_type`. |
| `Nz_kwargs` | `dict` | Yes | Same pattern as `sources.Nz_kwargs`. |

```yaml
lenses:
    nbins: 5
    ndens: 18
    Nz_type: 'ZDistFromFile'
    Nz_kwargs:
        input_file: "{{ env['AUGUR_DIR'] }}/data/srd_lens_bins_y1.txt"
        format: 'ascii'
```

Galaxy bias and lens photo-z parameters are set per bin in
[`systematics`](#systematics) (`lens{i}_bias`, `lens{i}_delta_z`, `lens{i}_sigma_z`).

---

### `statistics`

Defines which harmonic-space two-point statistics to include in the data vector. Each
key is a SACC-style statistic type. Cannot be combined with
[`statistics_real_space`](#statistics_real_space).

| Statistic key | Physical observable | Tracer pair convention |
|---------------|--------------------|-----------------------|
| `galaxy_density_cl` | Galaxy clustering $C_\ell^{gg}$ | `[lens_i, lens_j]` |
| `galaxy_shear_cl_ee` | Cosmic shear $C_\ell^{\epsilon\epsilon}$ | `[src_i, src_j]` |
| `galaxy_shearDensity_cl_e` | Galaxy-galaxy lensing $C_\ell^{g\epsilon}$ | `[lens_i, src_j]` |

#### Per-statistic keys

| Key | Type | Required | Description |
|-----|------|----------|-------------|
| `tracer_combs` | `list[list[int]]` | Yes | List of bin-index pairs for this statistic. |
| `ell_edges` | `str` (evaluable) | Yes | Python expression for $\ell$-bin edges (e.g. `np.geomspace(20, 15000, 21, endpoint=True)`). Band centers are geometric means: $\ell_c = \sqrt{\ell_{\mathrm{low}} \cdot \ell_{\mathrm{high}}}$. |
| `kmax` | `float`, `list`, or `None` | No | Maximum wavenumber in Mpc⁻¹, converted to $\ell_{\max} = k_{\max}\,\chi(\bar{z})$; see [Scale cuts](#scale-cuts). |
| `lmax` | `float`, `list`, or `None` | No | Maximum multipole. |

Set at most one of `kmax` and `lmax` (the other may be absent or `None`). Any other key
raises an error, so a misspelled cut cannot be silently ignored.

```yaml
statistics:
    galaxy_density_cl:
        tracer_combs: [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]]
        ell_edges: np.geomspace(20, 15000, 21, endpoint=True)
        kmax: 0.201
    galaxy_shear_cl_ee:
        tracer_combs: [[0, 0], [0, 1], [1, 1]]  # etc.
        ell_edges: np.geomspace(20, 15000, 21, endpoint=True)
        kmax: null
    galaxy_shearDensity_cl_e:
        tracer_combs: [[0, 2], [0, 3], [1, 3]]  # [lens, source]
        ell_edges: np.geomspace(20, 15000, 21, endpoint=True)
        kmax: 0.201
```

---

### `statistics_real_space`

Real-space correlation functions, used **instead of** `statistics`. This path is
experimental (Augur warns when it is used). Set
`Firecrown_Factory.TwoPointFactory.correlation_space: real`.

| Statistic key | Physical observable | Tracer pair convention |
|---------------|--------------------|-----------------------|
| `galaxy_shear_xi_plus` | Cosmic shear $\xi_+(\theta)$ | `[src_i, src_j]` |
| `galaxy_shear_xi_minus` | Cosmic shear $\xi_-(\theta)$ | `[src_i, src_j]` |
| `galaxy_density_xi` | Galaxy clustering $w(\theta)$ | `[lens_i, lens_j]` |
| `galaxy_shearDensity_xi_t` | Galaxy-galaxy lensing $\gamma_t(\theta)$ | `[lens_i, src_j]` |

| Key | Type | Required | Description |
|-----|------|----------|-------------|
| `tracer_combs` | `list[list[int]]` | Yes | Bin-index pairs. |
| `theta_edges` | `str` (evaluable) | Yes | Angular bin edges in **arcmin**; centres are geometric means. Each bin's edges are stored in the SACC as a top-hat window. |
| `theta_min`, `theta_max` | `float`, `list`, or `None` | No | Angular cuts in arcmin. |
| `r_min`, `r_max` | `float`, `list`, or `None` | No | Comoving cuts in Mpc/h, converted to angles (experimental). Cannot be combined with `theta_min`/`theta_max`. |
| `ell_for_xi` | `dict` | No | $\ell$ grid for the $C_\ell \to \xi$ transform: `minimum`, `midpoint`, `maximum`, `n_log` (firecrown defaults: 2, 50, 60000, 200). |

No covariance option covers real space yet (see [`cov_options`](#cov_options)); the
example uses `cov_type: 'none'`. See [srd_y1_3x2_real.yml](srd_y1_3x2_real.yml).

---

### `cmb_lensing`

CMB lensing convergence auto- and cross-spectra, added to the harmonic `statistics`.
The factory needs a CMB entry:

```yaml
Firecrown_Factory:
    TwoPointFactory:
        cmb_factories:
            - type_source: default
              z_source: 1100.0
              scale: 1.0
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `z_source` | `float` | `1100.0` | Redshift of the CMB source plane. |
| `noise_cl` | `float` | `0.0` | Reconstruction noise $N_\ell$, constant in $\ell$. Used by the `gaus_internal` and `tjpcov` covariances. |
| `statistics` | `dict` | — | The CMB statistics below. |

| Statistic key | Physical observable | `tracer_combs` |
|---------------|--------------------|----------------|
| `cmb_convergence_cl` | $C_\ell^{\kappa\kappa}$ | `[[]]` |
| `cmbGalaxy_convergenceDensity_cl` | $C_\ell^{\kappa g}$ with lens bin `i` | `[[0], [1], ...]` |
| `cmbGalaxy_convergenceShear_cl_e` | $C_\ell^{\kappa \epsilon}$ with source bin `i` | `[[0], [1], ...]` |

Each statistic takes `tracer_combs`, `ell_edges`, `lmax` and `kmax`, as in
[`statistics`](#statistics). `kmax` is not accepted for `cmb_convergence_cl`.

```yaml
cmb_lensing:
    z_source: 1100.0
    noise_cl: 1.0e-8
    statistics:
        cmb_convergence_cl:
            tracer_combs: [[]]
            ell_edges: np.geomspace(20, 15000, 21, endpoint=True)
            lmax: 3000
        cmbGalaxy_convergenceDensity_cl:
            tracer_combs: [[0], [1], [2], [3], [4]]
            ell_edges: np.geomspace(20, 15000, 21, endpoint=True)
            kmax: 0.201
```

---

### Scale cuts

These rules apply to `statistics`, `statistics_real_space` and `cmb_lensing.statistics`.

#### Where cuts apply

The data vector and the likelihood are cut separately, as set by the two
[`general`](#general) flags:

| `ignore_scale_cuts` | `ignore_scale_cuts_likelihood` | Data vector | Likelihood |
|---|---|---|---|
| `False` | `False` | cut | cut |
| `True` | `False` | every bin | cut (needs `Firecrown_Factory`) |
| `True` | `True` | every bin | every bin |
| `False` | `True` | — error — | |

In the likelihood, a cut is a firecrown filter that keeps a bin when its $\ell$ (or
$\theta$) label lies inside the cut, also for bandpowers with windows. Without
`Firecrown_Factory` there are no filters, and the likelihood uses the data vector as
stored.

#### Cut values

- **Harmonic** (`lmax`, `kmax`): bins whose centre is at most $\ell_{\max}$ are kept.
  `kmax` [Mpc⁻¹] becomes $\ell_{\max} = k_{\max}\,\chi(\bar{z})$, with $\bar{z}$ the
  mean redshift of:
  - the lens bin, for galaxy-galaxy lensing;
  - the galaxy bin, for CMB × galaxy;
  - the nearer of the two bins, for other pairs.
- **Real space** (`theta_min`/`theta_max` in arcmin, or `r_min`/`r_max` in Mpc/h): bins
  whose centre lies inside the cuts are kept. An `r` cut becomes
  $\theta = (r/h)/\chi(\bar{z})$ for each bin of the pair, keeping the more conservative
  angle: the larger $\theta_{\min}$ and the smaller $\theta_{\max}$.
- **Lower cuts:** harmonic statistics take upper cuts only for now (`lmin` is not a key);
  real space takes both.

#### Values per pair

A cut is one number for every pair, `None` (no cut), or a list with one value per
`tracer_combs` entry. Per-bin lists (one value per tomographic bin) are under
development and can be misread; avoid them for now.

#### Pairs with no bins left

A pair whose cuts remove every bin is dropped with a warning: from the data vector, or,
when the data vector keeps every bin, from the likelihood.

#### Covariance

Covariance rows are matched to the data vector by $\ell$ bin, so any combination of cuts
gets the right rows.

---

### `fiducial_sacc_path`

Output path for the generated SACC file containing the fiducial data vector and
covariance matrix. Supports Jinja2 env vars.

```yaml
fiducial_sacc_path: test_sacc.sacc
```

---

### `cov_options`

Controls covariance matrix generation. The `cov_type` key selects the method.

| `cov_type` | Harmonic galaxy statistics | CMB lensing | Real space |
|---|---|---|---|
| `tjpcov` | yes | yes | no |
| `SRD` | SRD binning and pairs only | no | no |
| `gaus_internal` (deprecated) | yes | yes | no |
| `none` | identity | identity | identity |

Where the table says no, those blocks are left empty or the run fails; use
`cov_type: 'none'` for real space for now. An unrecognized `cov_type` warns and uses the
identity matrix.

#### Option 1: `gaus_internal` — Analytic Gaussian covariance

**Deprecated:** it emits a `FutureWarning` and will be removed; use `tjpcov`. It
evaluates $C_\ell$ at the band centres.

```yaml
cov_options:
    cov_type: 'gaus_internal'
    fsky: 0.3
```

| Key | Type | Description |
|-----|------|-------------|
| `fsky` | `float` | Fraction of sky observed. |

#### Option 2: `SRD` — Pre-computed SRD covariance

```yaml
cov_options:
    cov_type: 'SRD'
    SRD_cov_path: "{{ env['AUGUR_DIR'] }}/data/Y1_3x2_SRD_cov.npy"
```

| Key | Type | Description |
|-----|------|-------------|
| `SRD_cov_path` | `str` | Path to `.npy` file with the covariance matrix. Y1 vs Y10 is auto-detected from the filename. |

The files use the SRD v1 binning, 20 bins with `ell_edges: np.geomspace(20, 15000, 21)`,
and the SRD tracer pairs, so the data vector must use them too.

#### Option 3: `tjpcov` — TJPCov package

```yaml
cov_options:
    cov_type: 'tjpcov'
    fsky: 0.3
    IA: 0.0
    binning_info:
        ell_edges: np.geomspace(20, 15000, 21, endpoint=True).astype(np.int32)
```

| Key | Type | Description |
|-----|------|-------------|
| `fsky` | `float` | Fraction of sky. |
| `IA` | `float` or `None` | IA amplitude for the covariance. Without it, the covariance leaves out IA. |
| `binning_info.ell_edges` | `str` (evaluable) | Multipole bin edges for TJPCov. Must equal the `ell_edges` of every harmonic statistic, including CMB lensing; Augur raises otherwise. |
| `nproc` | `int` | Worker processes for the covariance blocks (default `1`). At $\ell_{\max} = 15000$ each worker needs about 5 GB of memory. |

The CMB reconstruction noise comes from `cmb_lensing.noise_cl`.

#### Option 4: `none` — Identity matrix

```yaml
cov_options:
    cov_type: 'none'
```

For testing only.

---

### `fisher`

Controls the Fisher matrix forecast.

#### Parameter specification

There are two mutually exclusive ways to specify which parameters to vary. If
both are present, `parameters` takes precedence.

**Mode A — `var_pars`** (vary around fiducial values from `cosmo`/`systematics`):

```yaml
fisher:
    var_pars: ['Omega_c', 'sigma8', 'w0', 'wa', 'lens0_bias', 'ia_bias']
```

**Mode B — `parameters`** (explicit bounds and fiducial):

```yaml
fisher:
    parameters:
        Omega_c: [0.06, 0.26642, 0.46]   # [min, fiducial, max]
        sigma8: [0.3, 0.831, 1.2]
        w0: [-3.0, -1.0, -0.33]
        ia_bias: [-3.0, 5.92, 8.0]
```

Each value is `[min, fiducial, max]`. The min/max define bounds for normalized
stepping. A scalar value can also be given as the fiducial.

#### Derivative options

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `step` | `float` or `dict` | `0.01` | Step size for numerical differentiation: one number for every parameter, or a mapping from parameter name to step (see below). |
| `norm_step` | `bool` | `False` | If `true`, steps are fractions of each parameter's bounds width (max − min), so every varied parameter needs `[min, fiducial, max]`. With a `step` mapping, each entry is then a fraction too, and Augur warns as a reminder. Not applied to `'derivkit'`. The `norm_step` argument of `Analyze` overrides this. |
| `derivative_method` | `str` | `'numdifftools'` | Method for numerical derivatives. Options: `'5pt_stencil'`, `'numdifftools'`, `'derivkit'`. |
| `derivative_args` | `dict` | `{}` | Extra keyword arguments passed to the derivative calculator (used with `'derivkit'`). |

```yaml
fisher:
    step: {A_s: 2.e-11, wa: 0.05}          # the rest get the default
    step: {default: 1.e-3, A_s: 2.e-11}    # with a default of your own
```

Parameters a mapping leaves out get `0.01`, and Augur warns if that would step a
parameter through zero (for example `A_s`).

With `'derivkit'`, a single `step` is ignored, since derivkit samples as
`derivative_args` says. A mapping gives each parameter its own absolute step, for the
`'adaptive'` (the half-width of the sampling grid) and `'finite'` (the stencil step)
engines only. It works for any fiducial value, zero included, so leave `spacing`,
`stepsize`, `base_abs` and `domain` out of `derivative_args`. derivkit takes one spacing
for every parameter, so Augur differentiates in rescaled units, `x = fiducial + step * u`,
at a spacing of 1, and converts back.

##### Using `derivkit`

When `derivative_method: 'derivkit'`, Augur computes the Jacobian of the theory
vector with respect to the varied parameters using `derivkit`'s `CalculusKit.jacobian()` Augur reads the `method` key before the rest of `derivative_args` is passed through, where this denotes the derivkit differentiation engine: `'adaptive'` (default; a local Chebyshev polynomial fit), `'finite'` (central finite differences), `'local_polynomial'`, or `'fornberg'`. |

If `derivative_args` is omitted (or empty), Augur falls back to these defaults:

```yaml
fisher:
    derivative_method: 'derivkit'
    derivative_args:
        method: 'adaptive'
        n_points: 27       # points in the local sampling grid used for the polynomial fit
        spacing: '1%'      # half-width of the sampling grid, as a % of each fiducial value
        base_abs: 1.e-3    # absolute floor on spacing, used when a fiducial value is near 0
        ridge: 1.e-8       # ridge regularization for the polynomial fit
```

For `method: 'adaptive'` (the default engine), the most commonly-used remaining keys are:

| Key | Type | Description |
|-----|------|-------------|
| `n_points` | `int` | Number of points in the local sampling grid used to fit the polynomial. |
| `spacing` | `float` or `str` | Half-width of the sample grid around each parameter's fiducial value: an absolute float, a percentage string (e.g. `'1%'`), or `'auto'` (derivkit picks a scale from `x0`). |
| `base_abs` | `float` | Absolute floor for `spacing` when a fiducial value is close to zero. It applies to every parameter, so a floor small enough for `A_s` would also be the half-width of every parameter whose fiducial is zero (`wa`, photo-z shifts, multiplicative biases); give such runs a per-parameter `step` instead. |
| `ridge` | `float` | Ridge regularization added to the polynomial fit to stabilize it when the fit is ill-conditioned; `0.0` disables it. |
| `domain` | `tuple` | Optional `(lo, hi)` bounds so the sample grid stays inside a valid parameter range. |
| `return_error` | `bool` | If `True`, also returns an RMS-residual error estimate alongside each derivative. |

If you switch `method` to `'finite'` for plain central finite differences, the relevant
keys change to `stepsize` (step size), `num_points` (stencil size: 3, 5, 7, or 9), and
`extrapolation` (`None`, `'richardson'`, or `'ridders'`)—the adaptive-fit keys above no
longer apply.

#### Parameter transformations

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `transform_S8` | `bool` | `False` | Replace `sigma8` with $S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$ in the Fisher matrix. Requires `sigma8` and `Omega_c` to be varied. |
| `transform_Omega_m` | `bool` | `False` | Replace `Omega_c` with $\Omega_m = \Omega_c + \Omega_b + \Omega_\nu$. Requires `Omega_c` to be varied. |

#### Gaussian priors

```yaml
fisher:
    gaussian_priors:
        Omega_c: 0.01
        sigma8: 0.05
```

Adds $1/\sigma^2$ to the diagonal of the Fisher matrix for each specified
parameter.

#### External Fisher matrices

Adds Fisher matrices from independent analyses to this run's. Each one must be in
Augur's output format: the matrix written to `output` and the parameter file written
to `fid_output`, usually by another Augur run. To add a matrix that Augur did not make,
first write it in this format with
`augur.utils.config_io.write_fisher_to_file(fisher, names, fiducials, fisher_path, fid_path)`,
where `fiducials` maps each name to its fiducial value.

> **The data must be independent.** Adding Fisher matrices assumes the analyses share no
> correlated data or noise. Use this functionality appropriately.

```yaml
fisher:
    external_fishers:
        - fisher: output/other/fisher.dat
          fiducials: output/other/fiducials.dat
          rename: {Om: Omega_m}                   # optional
          marginalize: [lens0_bias, lens1_bias]   # optional, or 'nuisance'
          priors: {lens0_delta_z: 0.002}          # optional
          extend: false                           # optional
```

| Key | Type | Description |
|-----|------|-------------|
| `fisher` | `str` | Path to the external Fisher matrix. |
| `fiducials` | `str` | Path to its parameter file: a line of names, then a line of values. |
| `rename` | `dict` | Maps external parameter names to this run's names. |
| `marginalize` | `list` or `'nuisance'` | External parameters, named after renaming, to integrate out before adding. `'nuisance'` integrates out all of the external's own parameters (see below). |
| `priors` | `dict` | Gaussian prior widths on the external's own parameters, which that analysis assumes. They are added before marginalizing. |
| `extend` | `bool` | Keep external parameters that are not marginalized and not in this run as new parameters: cosmological ones under their own names, the external's own as `{name}_{file name}` (default `false`). |

The same can be done in Python with
`ao.add_external_fisher(fisher, fiducials, rename=..., marginalize=..., priors=..., extend=...)`.
The sum is `ao.Fij_combined`, also returned by `ao.get_combined_fisher()`, over the
parameters `ao.combined_pars`: this run's parameters in this run's order, then any that
`extend` adds. It is saved to `{output}.combined`, with its parameters and fiducial
values in `{fid_output}.combined`. It does not include this run's Gaussian priors, and the
Fisher bias uses it only with `fisher_bias: use_external: true`.

- Cosmological parameters (the arguments of `pyccl.Cosmology`, `Omega_m`, `S8` and the
  mu-Sigma modified-gravity parameters) are matched by name, after renaming, whether or not
  this run varies them. The external must use the basis this run reports (`Omega_m` and
  `S8` when transformed). A warning is given if fiducial values differ from this run's or
  another external's.
- Every other external parameter is the external's own, including one with the name of
  a nuisance parameter of this run (Augur runs all call theirs `lens0_bias`, etc.). Each
  must be marginalized over or kept with `extend`. Otherwise, if it has the name of one of
  this run's nuisance parameters it is treated as that parameter, with a warning; if not,
  it is an error.
- Marginalizing without that analysis's own priors can loosen it a lot: with photo-z
  shift parameters, the w0-wa errors of an LSST-like run double compared with SRD-like
  photo-z priors. Give those priors under `priors`. Priors on cosmological parameters
  belong under `gaussian_priors` instead.
- With `extend`, cosmological parameters this run does not vary (e.g. `n_s`) are added
  under their own names, so externals that constrain them combine. The external's own
  parameters are named after the external file, e.g. `lens0_bias` from `desi_fisher.dat`
  becomes `lens0_bias_desi_fisher`, so they never merge with this run's or another
  external's. Two external files with the same name cannot both be extended. For this run's parameters the constraints are the same as with
  `marginalize: nuisance`; `extend` also keeps the external's parameters in the matrix.
- A matrix that agrees with one already added, or with this run's, on every parameter
  they share is rejected as a double count. So are this run's own output and files that
  already contain priors or other matrices (`.with_priors`, `.priors_only`, `.combined`).
- An external matrix is given zeros for parameters it does not have, meaning it carries
  no information on them. If that analysis held one of them fixed, the combined
  constraints are too optimistic.
- A matrix that fails `np.allclose(F, F.T, rtol=1e-4)` is rejected; smaller round-off
  asymmetry is accepted as is.

#### Fisher bias

Computes parameter biases from unmodeled systematics:

$$b_i = F^{-1}_{ij} \sum_{\ell m} \Delta d_\ell \, C^{-1}_{\ell m} \frac{\partial d_m}{\partial \theta_j}$$

```yaml
fisher:
    fisher_bias:
        biased_dv: ''   # Path to file, or empty to compute internally
        bias_params:
            Omega_c: 0.27
            lens0_bias: 1.3
            lens0_delta_z: 0.01
        use_priors: false     # optional
        use_external: false   # optional
```

| Key | Type | Description |
|-----|------|-------------|
| `biased_dv` | `str` | Path to FITS/ASCII file with column `dv_sys` containing the shifted data vector. If empty, computed internally from `bias_params`. |
| `bias_params` | `dict` | Shifted parameter values used to compute $\Delta \mathbf{d} = \mathbf{d}_{\mathrm{biased}} - \mathbf{d}_{\mathrm{fid}}$. |
| `use_priors` | `bool` | Add the Gaussian priors to $F$ (default `false`). Saved to `{fid_output}.biased_params.with_priors`. |
| `use_external` | `bool` | Add the external Fisher matrices to $F$, treating those analyses as unbiased (default `false`). Parameters they add with `extend` are marginalized over. Saved to `{fid_output}.biased_params.combined`, or `.combined.with_priors` with both. |

By default $F$ is this run's Fisher matrix alone, saved to `{fid_output}.biased_params`.
`ao.get_fisher_bias(use_priors=..., use_external=...)` overrides the config, and the
data-vector shift is computed only once, so the variants can be compared cheaply.

#### Output paths

| Key | Type | Description |
|-----|------|-------------|
| `output` | `str` | Path for the Fisher matrix text file. Also used as base for derivative files (`.theory_vector`, `.derivatives`). |
| `fid_output` | `str` | Path for fiducial parameter values. Also base for `.biased_params`. |

---

### `postprocess`

Controls Fisher matrix visualization and figure-of-merit computation.

```yaml
postprocess:
    latex_table: "{{ env['AUGUR_DIR'] }}/output/latex_table.tex"
    triangle_plot: "{{ env['AUGUR_DIR'] }}/output/triangle_plot.pdf"
    outdir: "{{ env['AUGUR_DIR'] }}/output/"
    facecolor: blue
    pairplots: [(w0, wa), (omega_c, sigma8)]
    CL:
        - 0.68
        - 0.95
```

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `triangle_plot` | `str` | — | Output path for the triangle (corner) plot. |
| `latex_table` | `str` | — | Output path for LaTeX table with FoM, $\sigma_{w_0}$, $\sigma_{w_a}$. |
| `outdir` | `str` | — | Output directory for pair plots. |
| `pairplots` | `list[tuple]` | `[]` | List of parameter pairs for individual 2D contour plots. |
| `CL` | `float` or `list[float]` | `[0.68]` | Confidence level(s) for ellipses. Multiple values produce nested contours. |
| `facecolor` | `str` | `'none'` | Fill color for ellipses. |
| `linecolor` | `str` | (auto) | Edge color for ellipses. |
| `linestyle` | `str` | `'-'` | Matplotlib line style. |
| `linewidth` | `float` | `1` | Line width for ellipses. |
| `size` | `tuple` | `(48, 48)` | Figure size in inches. |
| `labels` | `list` | (auto) | Custom axis labels for the triangle plot. |
| `centers` | `list` | (fiducial) | Center values for the ellipses. |

---

## Output Files

Running a full Augur pipeline produces the following files:

| File | Stage | Contents |
|------|-------|----------|
| `{fiducial_sacc_path}` | generate | SACC FITS file with fiducial data vector + covariance |
| `{output}` | analyze | Fisher matrix (text) |
| `{output}.theory_vector` | analyze | Fiducial theory vector |
| `{output}.derivatives` | analyze | Numerical derivatives matrix |
| `{output}.priors_only` | analyze | Gaussian prior contribution |
| `{output}.with_priors` | analyze | Fisher matrix + priors combined |
| `{output}.combined` | analyze | Fisher matrix + external Fisher matrices, without priors |
| `{fid_output}` | analyze | Fiducial parameter values |
| `{fid_output}.biased_params` | analyze | Fisher bias on each parameter |
| `{output}.theory_vector_biased` | analyze | Biased $C_\ell$ difference vector |
| `{triangle_plot}` | postprocess | Triangle plot (PDF) |
| `{latex_table}` | postprocess | LaTeX FoM table |
| `{outdir}/*.pdf` | postprocess | Individual pair plots |

---

## Quick-Start Checklist

1. **Set environment variables** — e.g. `export AUGUR_DIR=/path/to/augur`.
2. **Prepare $n(z)$ files** — either use SRD analytic forms or provide text/numpy files.
3. **Choose a covariance** — `tjpcov` (computed on the fly), or `SRD` for the pre-computed SRD binning. `gaus_internal` still works but is deprecated.
4. **Define systematics** — set fiducial values for all nuisance parameters you plan to vary.
5. **Configure the factory** — use `Firecrown_Factory` to specify which systematics enter the likelihood.
6. **Select Fisher parameters** — list parameters to vary in `fisher.parameters` with `[min, fid, max]`.
7. **Run** — `augur config.yml` or use the Python API.

See [config_test.yml](config_test.yml), [srd_y1_3x2.yml](srd_y1_3x2.yml),
[srd_y10_3x2.yml](srd_y10_3x2.yml), and [srd_y1_3x2_mg.yml](srd_y1_3x2_mg.yml)
for complete working examples.

---

## Example Files

| File | Description |
|------|-------------|
| [config_test.yml](config_test.yml) | Small test configuration (factory path, SRD covariance). |
| [srd_y1_3x2.yml](srd_y1_3x2.yml) | SRD Year 1 3×2pt (factory path). |
| [srd_y10_3x2.yml](srd_y10_3x2.yml) | SRD Year 10 3×2pt (factory path). |
| [srd_y1_3x2_mg.yml](srd_y1_3x2_mg.yml) | SRD Year 1 3×2pt with modified gravity ($\mu$–$\Sigma$). |
| [srd_y1_3x2_real.yml](srd_y1_3x2_real.yml) | SRD Year 1 cosmic shear in real space ($\xi_\pm$). |
| [srd_y1_cmb_lensing_tjpcov.yml](srd_y1_cmb_lensing_tjpcov.yml) | CMB lensing only, with TJPCov covariance. |
| [srd_y1_3x2pt_cmb_lensing_tjpcov.yml](srd_y1_3x2pt_cmb_lensing_tjpcov.yml) | SRD Year 1 3×2pt plus CMB lensing, with TJPCov covariance. |
| [run_cmb_lensing_tjpcov.py](run_cmb_lensing_tjpcov.py), [run_joint_3x2pt_cmb_lensing_tjpcov.py](run_joint_3x2pt_cmb_lensing_tjpcov.py) | Scripts running the two CMB lensing forecasts. |
| [srd_y1_3x2_like.py](srd_y1_3x2_like.py) | CosmoSIS likelihood module that wraps `augur.generate`. |
| [srd_y1_3x2_cosmosis.ini](srd_y1_3x2_cosmosis.ini) | CosmoSIS pipeline config for sampling with Augur's likelihood. |
| [srd_y1_3x2_values.ini](srd_y1_3x2_values.ini) | CosmoSIS parameter priors/values. |
