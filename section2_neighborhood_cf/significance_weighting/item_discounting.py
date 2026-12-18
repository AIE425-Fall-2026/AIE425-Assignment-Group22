# AIE425 Intelligent Recommender Systems - Group 22, Fall 2026-2027
# Hazem Mohamed Aboelrous - 223105573
# Ahmed Nabil Hasan - 223103503
# Hussien Naser Mahdy - 223103491
"""Item-pair significance weighting, using exactly the Part 1 definition."""
import numpy as np

from discounting import discount    # DS = similarity * min(common / beta, 1)


def ranked_similar_items(sims, beta=None):
    """Positive similar items ordered by weight, then common raters, then item id."""
    weight = np.round(discount(sims.similarity.to_numpy(), sims.common_raters.to_numpy(), beta), 12)
    out = sims.assign(weight=weight)
    out = out[out.weight > 0]                     # drops negative, zero and undefined
    out = out.sort_values(["weight", "common_raters", "candidate_id"], ascending=[False, False, True])
    return out.assign(rank=np.arange(1, len(out) + 1))
