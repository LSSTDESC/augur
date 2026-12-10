"""Per-parameter derivative steps and `norm_step` from the config (augur#151)."""
from contextlib import nullcontext

import numpy as np
import pytest

from augur.analyze import Analyze
from augur.utils.diff_utils import five_pt_stencil
from augur.tests.test_analyze_helpers import DummyTools

AMP = 2.1e-9
BOUNDS = {'Omega_c': [0.06, 0.27, 0.46], 'A_s': [1.e-9, AMP, 3.e-9],
          'wa': [-2.0, 0.0, 2.0], 'dz': [-0.05, 0.0, 0.05]}
X0 = np.array([0.27, AMP, 0.0, 0.0])
WIDTH = np.array([v[-1] - v[0] for v in BOUNDS.values()])
STEP = {'default': 1e-3, 'A_s': 2e-11, 'wa': 0.05}
# Augur's derivative method and derivative_args for each engine.
METHODS = {'5pt_stencil': ('5pt_stencil', {}), 'numdifftools': ('numdifftools', {}),
           'adaptive': ('derivkit', {}), 'finite': ('derivkit', {'method': 'finite'})}


def toy(p):
    """A theory vector with very different parameter scales and a known Jacobian."""
    oc, a_s, wa, dz = p
    r = a_s / AMP
    return np.array([oc**2 * r, np.exp(0.4 * wa) * r, (1 + wa)**3 * oc, np.exp(5 * dz) * r])


def toy_jacobian(p):
    oc, a_s, wa, dz = p
    r = a_s / AMP
    return np.array([[2 * oc * r, 0, (1 + wa)**3, 0],
                     [oc**2 / AMP, np.exp(0.4 * wa) / AMP, 0, np.exp(5 * dz) / AMP],
                     [0, 0.4 * np.exp(0.4 * wa) * r, 3 * (1 + wa)**2 * oc, 0],
                     [0, 0, 0, 5 * np.exp(5 * dz) * r]])


class Toy(Analyze):
    """Analyze whose theory vector is `toy`."""

    def compute_new_theory_vector(self, _sys_pars, _pars):
        return toy([_pars['Omega_c'], _pars['A_s'], _pars['wa'], _sys_pars['dz']])


class ToyLikelihood:
    def get_data_vector(self):
        return np.zeros(4)


def build(method='5pt_stencil', keyword=None, bounds=BOUNDS, **fisher):
    """Toy Analyze; `fisher` goes into the config, `keyword` is its norm_step argument."""
    name, args = METHODS[method]
    if name == 'derivkit':
        pytest.importorskip('derivkit')
    cfg = dict({'output': 'out', 'fid_output': 'fid', 'derivative_method': name,
                'derivative_args': dict(args), 'parameters': dict(bounds)}, **fisher)
    return Toy({'fisher': cfg}, likelihood=ToyLikelihood(), norm_step=keyword,
               tools=DummyTools({'Omega_c': 0.27, 'A_s': AMP, 'wa': 0.0, 'h': 0.67}),
               req_params={'dz': 0.0})


def one_at_a_time(method, steps):
    """Differentiate `toy` one parameter at a time, each with its own (scalar) step."""
    rows = []
    for j, h in enumerate(steps):
        def f_j(t, j=j):
            p = X0.copy()
            p[j] = np.squeeze(t)
            return toy(p)
        if method == '5pt_stencil':
            rows.append(five_pt_stencil(lambda t: np.array([f_j(r) for r in t]), X0[j], h=h)[0])
        elif method == 'numdifftools':
            import numdifftools as nd
            rows.append(nd.Jacobian(f_j, step=h)(X0[j]).ravel())
        else:
            from derivkit.derivative_kit import DerivativeKit
            args = ({'spacing': h, 'n_points': 27, 'ridge': 1e-8} if method == 'adaptive'
                    else {'stepsize': h})
            rows.append(DerivativeKit(f_j, X0[j]).differentiate(method=method, order=1, **args))
    return np.array(rows)


def row_rel_diff(derivs, ref):
    return np.max(np.abs(derivs - ref).max(axis=1) / np.abs(ref).max(axis=1))


@pytest.mark.parametrize('method, step, expected', [
    ('5pt_stencil', None, [0.01] * 4),
    ('5pt_stencil', '1e-3', [1e-3] * 4),          # YAML reads 1e-3 as a string
    ('5pt_stencil', {'A_s': '2e-11', 'wa': 0.05}, [0.01, 2e-11, 0.05, 0.01]),
    ('numdifftools', {'default': 1e-3, 'A_s': 2e-11}, [1e-3, 2e-11, 1e-3, 1e-3]),
    ('adaptive', 1e-3, None),                     # derivkit ignores a single step
    ('finite', {'A_s': 2e-11}, [0.01, 2e-11, 0.01, 0.01]),
])
def test_step_forms(method, step, expected):
    a = build(method, **({} if step is None else {'step': step}))
    assert a._steps() == expected


@pytest.mark.parametrize('method, step, derivative_args, match', [
    ('5pt_stencil', {'Omega_cc': 1e-3}, None, 'Omega_cc'),
    ('5pt_stencil', {'wa': 0.0}, None, 'positive'),
    ('5pt_stencil', {'default': -1e-3}, None, 'positive'),
    ('adaptive', {'A_s': 2e-11}, {'spacing': '1%'}, 'spacing'),
    ('adaptive', {'A_s': 2e-11}, {'method': 'local_polynomial'}, "'adaptive' or 'finite'"),
])
def test_bad_steps_raise(method, step, derivative_args, match):
    args = {} if derivative_args is None else {'derivative_args': derivative_args}
    with pytest.raises(ValueError, match=match):
        build(method, step=step, **args)


@pytest.mark.parametrize('norm_step', [False, True])
@pytest.mark.parametrize('method', METHODS)
def test_steps_match_one_parameter_at_a_time(method, norm_step):
    """Each parameter moves alone, by its own step: A_s ~ 2e-9 and wa, dz at zero alike.
    Under norm_step the steps are fractions of the bounds width, except for derivkit."""
    derivkit = METHODS[method][0] == 'derivkit'
    normalized = norm_step and not derivkit
    warns = pytest.warns(UserWarning, match='not applied to derivkit') if norm_step and derivkit \
        else nullcontext()
    with warns:
        a = build(method, norm_step=norm_step, step={'wa': 0.005} if normalized else STEP)
        derivs = a.get_derivatives()
    physical = np.array(a._steps()) * (WIDTH if normalized else 1.0)
    assert row_rel_diff(derivs, one_at_a_time(method, physical)) < 1e-10
    assert row_rel_diff(derivs, toy_jacobian(X0)) < 1e-3


@pytest.mark.parametrize('keyword, config, expected', [
    (None, None, False),    # off by default
    (None, True, True),     # from the config
    (False, True, False),   # the argument wins
])
def test_norm_step_setting(keyword, config, expected):
    a = build(keyword=keyword, **({} if config is None else {'norm_step': config}))
    assert a.norm_step is expected
    if expected:
        np.testing.assert_allclose(a.norm, WIDTH)


def test_norm_step_needs_every_bound():
    with pytest.raises(ValueError, match='every varied parameter'):
        build(keyword=True, bounds=dict(BOUNDS, wa=0.0))
