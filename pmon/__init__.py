"""pmon: multivariate statistical process monitoring and soft sensors."""

from .plant import simulate, VARIABLES, SHORT, FAULTS, Params
from .pca import PCAMonitor, lagged, detection_stats
from .pls import PLS, cross_validate

__version__ = "0.1.0"
