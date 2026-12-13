"""S2F fold-change model package."""
from importlib.metadata import version, PackageNotFoundError
try:
    __version__ = version("s2f_fold_change")
except PackageNotFoundError:
    __version__ = "0.0.0"
