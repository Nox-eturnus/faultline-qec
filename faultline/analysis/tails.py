"""Exact binomial limits found by inverting the two tails directly.

An implementation independent of the beta quantiles used in faultline.analysis.site_cost.
"""
import math

from scipy.optimize import brentq
from scipy.special import betainc


def exact(k, n, alpha):
    if not 0 <= k <= n or n <= 0:
        raise ValueError("invalid binomial count")
    tail = alpha/2

    def solve(a, b):
        if a == 1:
            return -math.expm1(math.log1p(-tail)/b)
        return brentq(lambda x: betainc(a, b, x)-tail, 0., 1., xtol=1e-17)
    return (solve(k, n-k+1) if k else 0., 1.-solve(n-k, k+1) if k < n else 1.)


def contrast(r, alpha):
    """Signed excess (harm - repair)/n with simultaneous limits."""
    n, a, b = r["n"], r["harm"], r["repair"]
    al, ah = exact(a, n, alpha)
    bl, bh = exact(b, n, alpha)
    return [(a-b)/n, al-bh, ah-bl]
