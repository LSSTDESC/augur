# flake8: noqa
import firecrown
from packaging.version import Version

# Checked first: older firecrown versions fail later with unrelated import errors.
MIN_FIRECROWN = '1.16.0'
if Version(firecrown.__version__) < Version(MIN_FIRECROWN):
    raise ImportError(f"augur needs firecrown >= {MIN_FIRECROWN}, found "
                      f"{firecrown.__version__} at {firecrown.__file__}.")

from .parser import parse
from .generate import generate
from .analyze import Analyze
from .postprocess import postprocess
# implement in due time
#def postprocess(config):
#    return None
