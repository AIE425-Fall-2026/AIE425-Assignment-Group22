# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Hazem Mohamed Aboelrous - 223105573
# Ahmed Nabil Hasan - 223103503
# Hussien Naser Mahdy - 223103491
"""Significance weighting: DS = similarity x min(common ratings / beta, 1)."""
import numpy as np


def discount(similarity, n, beta):
    """beta=None means no discounting. Sign is preserved; NaN stays NaN."""
    if beta is None:
        return similarity
    return similarity * np.minimum(n / beta, 1.0)
