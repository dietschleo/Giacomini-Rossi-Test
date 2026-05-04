"""
Giacomini-Rossi Fluctuation Test for forecast comparisons.

This package implements the Giacomini-Rossi (2010) fluctuation test for
comparing forecast accuracy in unstable environments.

Reference:
Giacomini, R. and B. Rossi, "Forecast Comparisons in Unstable Environments". 
Journal of Applied Econometrics 25(4), April 2010, 595-620.
"""

from .core import fluctuation_test

__all__ = ['fluctuation_test']
__version__ = "0.1.0"
