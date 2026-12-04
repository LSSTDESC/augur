import ast
import types
import numpy as np
from pathlib import Path


# Restricted namespace for safe evaluation of array expressions in configs.
# Only numpy array-construction helpers and dtypes are exposed — no builtins, no I/O.
_np_ns = types.SimpleNamespace(
    **{attr: getattr(np, attr) for attr in (
        'linspace', 'logspace', 'geomspace', 'arange',
        'array', 'zeros', 'ones', 'concatenate',
        'pi', 'inf',
        # dtypes users may reference in config strings
        'int32', 'int64', 'float32', 'float64',
    )}
)
_SAFE_NUMPY_NS = {'np': _np_ns}


def parse_array(value):
    """Safely evaluate a config string to a numpy array.

    Accepts either a plain list literal (``"[1, 2, 3]"``) or a limited
    set of numpy expressions (``"np.linspace(20, 15000, 21)"``).

    Parameters
    ----------
    value : str or array-like
        If already an array/list, returned as ``np.asarray(value)``.

    Returns
    -------
    np.ndarray
    """
    if not isinstance(value, str):
        return np.asarray(value)

    # Fast-path: plain list literal → use ast.literal_eval (no code exec)
    stripped = value.strip()
    if stripped.startswith('['):
        try:
            return np.asarray(ast.literal_eval(stripped))
        except (ValueError, SyntaxError):
            pass  # Fall through to restricted eval

    # Restricted eval with only safe numpy helpers
    try:
        result = eval(value, {"__builtins__": {}}, _SAFE_NUMPY_NS)  # noqa: S307
    except Exception as exc:
        raise ValueError(
            f"Cannot safely evaluate array expression: {value!r}"
        ) from exc
    return np.asarray(result)


def validate_amplitude_parameter(cosmo_cfg):
    """
    Validate that exactly one of sigma8 or A_s is specified in the cosmology config.
    Raises ValueError if both are defined as non-None values, which is ambiguous.
    """
    has_sigma8 = cosmo_cfg.get('sigma8') is not None
    has_A_s = cosmo_cfg.get('A_s') is not None
    if has_sigma8 and has_A_s:
        raise ValueError(
            'Both sigma8 and A_s are specified in the cosmo config. '
            'These parameters are mutually exclusive: use sigma8 (RMS matter '
            'fluctuation in 8 h^-1 Mpc spheres) OR A_s (scalar amplitude of '
            'the primordial power spectrum), not both.'
        )
    if not has_sigma8 and not has_A_s:
        raise ValueError(
            'Neither sigma8 nor A_s is specified in the cosmo config. '
            'Exactly one amplitude parameter must be provided.'
        )


BANDPOWER_WINDOWS = ('none', 'tophat', 'namaster')


def bandpower_windows(config):
    """``general.bandpower_windows`` in lower case: ``'none'``, ``'tophat'`` or ``'namaster'``."""
    mode = str((config.get('general') or {}).get('bandpower_windows')).lower()
    if mode not in BANDPOWER_WINDOWS:
        raise ValueError(f"general.bandpower_windows must be one of {BANDPOWER_WINDOWS} "
                         f"(any case), got '{mode}'.")
    return mode


def parse_config(config):
    """
    Utility to parse configuration file
    """
    if isinstance(config, str):
        from augur.parser import parse
        config = parse(config)
    elif isinstance(config, dict):
        pass
    else:
        raise ValueError('config must be a dictionary or path to a config file')
    return config


def read_fisher_from_file(base):
    '''
    Helper function to add external Fisher evaluations to the computed Fisher matrix in Augur.
    Requires the path have two files in the Augur format: fiducial and Fisher.

    This function does not check the compatibility of the fiducial systematic parameters
     or cosmology with the current Augur run; that is the user's responsibility.
    :param base: base path to the files (without _fiducials.dat or _fisher.dat)
    :return: fisher matrix and fiducial vector as numpy arrays
    '''
    try:
        fiducials = np.loadtxt(f"{base}_fiducials.dat")
        fisher = np.loadtxt(f"{base}_fisher.dat")
        # TODO: If we wind up changing the format of the Analyze object, we may want
        # to do some additional processing here to ensure compatibility/ease of use.
        return fisher, fiducials
    except Exception as e:
        raise RuntimeError(f"Could not read files at {base}. Exception: {e}")


def _check_path_exists(path):
    """
    Check if a given path exists.
    Creates it if it does not exist, and raises an error if the path is invalid.

    Parameters
    ----------
    path : str or Path
        The path to check, including the filename.
    """
    parent = Path(path).parent
    if not parent.exists():
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            raise OSError(f"The specified path does not exist: {parent}") from e
    return path
