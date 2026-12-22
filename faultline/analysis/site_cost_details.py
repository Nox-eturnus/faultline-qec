"""Per-setting detail behind the site-cost results: change and repair rates at each noise level,
the effect of raising the event-bit error rate step by step, and every point of the additive law.

    python -m faultline.analysis.site_cost_details      (after faultline.analysis.site_cost)
"""
from math import expm1, log1p

from faultline.analysis.site_cost import DISTANCES, NOISE, ROOT, SAFE, SCI, totals, write_csv
from faultline.analysis.tails import contrast, exact
from faultline.io import read


def increments(N, ppm):
    e = ppm/1e6
    assert 0 <= N*e < 1
    p1 = N*e*(1-e)**(N-1)
    return p1, -expm1(N*log1p(-e))-p1


def envelope(N, lo, hi, klo, khi, qhi):
    """Bounds on the extra failures when the event-bit error rate rises from lo to hi.

    Each binomial mass with at least one flip increases while N*e < 1, and only a clean failure
    can be repaired by several flips.
    """
    a, b = increments(N, lo)
    c, d = increments(N, hi)
    u, m = c-a, d-b
    assert u > 0 and m >= 0 and 0 <= qhi <= 1
    return dict(delta_one=u, delta_multi=m, worst_lower=u*klo-m,
                clean_lower=u*klo-m*qhi, upper=u*khi+m)


def adjacent(t, report):
    flags = {tuple(r["key"]): r for r in report["monotonicity"]}
    law = {tuple(r["key"]): r for r in report["law"]}
    for key, r in sorted(t.items()):
        mode, b, d, m, p, label, *_ = key
        if mode != "validation" or label == "clean":
            continue
        high = int(label)
        low = {5: 0, 10: 5, 20: 10}[high]
        prev = t[mode, b, d, m, p, str(low) if low else "clean"]
        f, n = flags[key], r["n"]
        assert r["k"]-prev["k"] == r["up"]-r["down"] and n == prev["n"]
        N = m*d*(d*d-1)
        clean = t["baseline", b, d, m, p, "clean"]
        _, kl, ku = contrast(t["single", b, d, m, p, "S2"], SCI)
        qhi = exact(clean["k"], clean["n"], SCI)[1]
        grow = envelope(N, low, high, kl, ku, qhi)
        # If both fault masks change the same answer, their effects cancel.
        cancel = r["harm"]+prev["repair"]-r["up"]
        assert 0 <= cancel == r["repair"]+prev["harm"]-r["down"]
        parts = {field+"_counts": n*(law[b, d, m, p, high][field]-(law[b, d, m, p, low][field] if low else 0))
                 for field in ("term", "frequency", "single", "multiple")}
        assert abs(sum(parts.values())-(r["up"]-r["down"])) < 1e-7
        yield dict(basis=b, d=d, m=m, ppm=p, low=low, high=high, N=N, n=n,
                   low_k=prev["k"], high_k=r["k"], up=r["up"], down=r["down"],
                   low_harm=prev["harm"], low_repair=prev["repair"], high_harm=r["harm"], high_repair=r["repair"],
                   both_changed=cancel, low_flips=prev.get("flips", 0), high_flips=r["flips"],
                   low_multi=prev.get("multi_n", 0), high_multi=r["multi_n"],
                   estimate=f["value"], lower=f["lo"], upper_direct=f["hi"], decision=f["decision"],
                   s2_lower=kl, s2_upper=ku, clean_upper=qhi, **parts, **grow,
                   intersects=max(grow["clean_lower"], f["lo"]) <= min(grow["upper"], f["hi"]))


def vulnerability(t, report):
    for f in report["spread"]:
        b, d, m = f["key"]
        for p in NOISE:
            s = t["single", b, d, m, p, "S2"]
            n, harm, rep = s["n"], s["harm"], s["repair"]
            k, l, h = contrast(s, SCI)
            hl, hu = exact(harm, n, SCI)
            rl, ru = exact(rep, n, SCI)
            yield dict(basis=b, d=d, m=m, ppm=p, n=n, clean_k=t["single", b, d, m, p, "clean"]["k"],
                       harm=harm, repair=rep, change=(harm+rep)/n, repair_rate=rep/n, kappa=k,
                       lower=l, upper=h, change_lo=hl+rl, change_hi=hu+ru, repair_lo=rl, repair_hi=ru)


def points(t, report):
    law = {tuple(x["key"]): x for x in report["law"]}
    for f in report["curves"]:
        b, m, p, e = f["key"]
        a = f["grid_choice"]
        for d in DISTANCES:
            r, q = law[b, d, m, p, e], t["baseline", b, d, m, p, "clean"]
            yield dict(basis=b, m=m, ppm=p, eps=e, d=d, n=q["n"], clean_k=q["k"], clean_sparse=q["k"] < 100,
                       term=r["term"], prediction=r["predicted"][0], pred_lo=r["predicted"][1],
                       pred_hi=r["predicted"][2], observed=r["observed"][0], obs_lo=r["observed"][1],
                       obs_hi=r["observed"][2], pred_possible=d in a["pred_set"],
                       obs_possible=d in a["obs_set"], eligible=r["eligible"])


def main():
    report = read(ROOT/"summary.json")
    t = totals(report)
    write_csv("adjacent_noise_levels.csv", adjacent(t, report))
    write_csv("boundary_vulnerability.csv", vulnerability(t, report))
    write_csv("additive_law_points.csv", points(t, report))


if __name__ == "__main__":
    main()
