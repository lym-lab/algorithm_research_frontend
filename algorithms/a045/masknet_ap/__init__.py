"""A045 independent reimplementation of the paper's MaskNet(A, P).

Identity boundary: this package is not the authors' MaskNet and does not claim
to reproduce their unreleased weights, training recipe or numerical results.
"""
from .model import MaskNetAP, RouterConfig, route
from .losses import LossWeights

__all__ = ["MaskNetAP", "RouterConfig", "route", "LossWeights"]