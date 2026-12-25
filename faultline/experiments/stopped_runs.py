"""Register flips of the union-find decoder, split into runs that stop and runs that return an answer.

A flipped root pointer can take a value that no vertex uses or close a loop. The bit-level decoder then stops and
returns an empty correction, which is scored like any other answer. The checked arm replays the union-find records of the protection experiment
from the same seeds, must reproduce their counts, and counts the stopped runs apart. It repeats every flip at a
random growth step, from before the first to after the last one. The codes arm does the first part for the
union-find records of the cross_code experiment.

    python -m faultline.experiments.stopped_runs {checked,codes,check} [--workers N]
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from faultline.decoders import kernels
from faultline.decoders.common import GRID, Surface
from faultline.decoders.interfaces import ct
from faultline.decoders.union_find import planes
from faultline.experiments import protection
from faultline.io import encode, results

ROOT = results("stopped_runs")
SEED = 0x53544F50
N, BLOCKS, CODE_BLOCKS = 10_000, 10, 76
CODES = [(d, p) for d in (5, 7) for p in (5000, 20000)]


def decode(g, s, field=0, bit=0, loc=None, when=None):
    """Answer, state (0 valid, 1 invalid, 2 stopped) and number of growth steps of every run."""
    n = len(s)
    loc = np.zeros(n, np.int32) if loc is None else loc
    steps = np.zeros(n, np.int32) if when is None else when.astype(np.int32)
    assert s.shape[1] == g.n and s.dtype == g.logical.dtype == np.uint8 and g.ends.dtype == loc.dtype == np.int32
    answer, state = np.zeros(n, np.uint8), np.zeros(n, np.uint8)
    f = ct.CDLL(str(kernels.library("union_find_timed"))).uf_timed
    f.restype = None
    f(*(ct.c_void_p(a.ctypes.data) if isinstance(a, np.ndarray) else int(a)
        for a in (g.n, g.e, n, g.ends, g.logical, s, field, bit, loc, steps, answer, state)))
    return answer, state, steps


def split(clean, failed, state):
    """Harm and repair of all runs, of the stopped ones, and of those whose answer passes the check."""
    harm, repair = failed & ~clean, clean & ~failed
    return dict(harm=int(harm.sum()), repair=int(repair.sum()), stopped=int((state == 2).sum()), rejected=int((state > 0).sum()),
                stopped_harm=int((harm & (state == 2)).sum()), stopped_repair=int((repair & (state == 2)).sum()),
                left=int((harm & (state == 0)).sum()), restored=int((repair & (state == 0)).sum()))


def checked(d, p, b):
    """One block of the protection experiment."""
    g = Surface(d, p)
    seq = np.random.SeedSequence([protection.SEED, 100, d, p, b]).spawn(32)
    s, t = g.sample(N, int(seq[0].generate_state(1, dtype=np.uint64)[0]))
    ref, state, steps = decode(g, s)
    assert not state.any()
    clean, rows = ref != t, {}
    old = json.loads(protection.filename(("surface", d, b, p, 1)).read_bytes())["blocks"][0]["rows"]
    for j, (name, field, bit) in enumerate(planes(g.n), 1):
        width = g.e if field == 3 else g.n
        loc = np.random.default_rng(seq[j]).integers(width, size=N, dtype=np.int32)
        rows[name] = dict(width=width)
        for moment, when in (("start", None), ("random", np.random.default_rng([SEED, d, p, b, j]).integers(0, steps + 1))):
            answer, state, _ = decode(g, s, field, bit, loc, when)
            rows[name][moment] = split(clean, answer != t, state)
        new = rows[name]["start"]
        assert [new[k] for k in ("harm", "repair", "left", "restored", "stopped", "rejected")] == [
            old[name][k] for k in ("harm", "repair", "left", "restored", "traps", "retry")], (d, p, b, name)
    return dict(distance=d, physical_ppm=p, block=b, n=N, clean=int(clean.sum()), growth_steps=int(steps.sum()), rows=rows)


def codes(d, p, b):
    """One block of the cross_code experiment."""
    from faultline.codes import memory
    from faultline.experiments import cross_code
    a, key = memory("surface", d, p), ("surface", d, p, b)
    seed, seq = cross_code.streams(key)
    _, s, t = a.sample(N, seed)
    s = s.astype(np.uint8)
    ref, state, _ = decode(a.g, s)
    assert not state.any()
    clean, rows = ref != t, {}
    old = json.loads(cross_code.file(key).read_bytes())["rows"]
    for j, (name, field, bit) in enumerate(planes(a.width), 10):
        width = a.g.e if field == 3 else a.width
        answer, state, _ = decode(a.g, s, field, bit, np.random.default_rng(seq[j]).integers(width, size=N, dtype=np.int32))
        rows[name] = dict(width=width, start=split(clean, answer != t, state))
        assert [rows[name]["start"][k] for k in ("harm", "repair", "stopped")] == [
            old["UF/" + name][k] for k in ("harm", "repair", "traps")], (d, p, b, name)
    return dict(distance=d, physical_ppm=p, block=b, n=N, clean=int(clean.sum()), rows=rows)


def total(parts):
    """Sum over blocks. Widths are the same in all of them."""
    out = {k: parts[0][k] for k in ("distance", "physical_ppm")} | dict(blocks=len(parts))
    out |= {k: sum(x[k] for x in parts) for k in ("n", "clean", "growth_steps") if k in parts[0]}
    out["rows"] = {name: {"width": r["width"]} | {m: {k: sum(x["rows"][name][m][k] for x in parts) for k in r[m]}
                                                  for m in r if m != "width"} for name, r in parts[0]["rows"].items()}
    return out


def path(arm, d, p):
    return ROOT / "records" / f"{arm}-{d:02}-{p:05}.json"


def main():
    q = argparse.ArgumentParser()
    q.add_argument("arm", choices=("checked", "codes", "check"))
    q.add_argument("--workers", type=int, default=6)
    a = q.parse_args()
    (ROOT / "records").mkdir(parents=True, exist_ok=True)
    plan = {"checked": (checked, GRID["surface"], BLOCKS), "codes": (codes, CODES, CODE_BLOCKS)}
    if a.arm == "check":
        for arm, (_, cells, _) in plan.items():
            print(arm, sum(path(arm, *c).exists() for c in cells), "of", len(cells), "settings")
        return
    work, cells, blocks = plan[a.arm]
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {pool.submit(work, *c, b): c for c in cells if not path(a.arm, *c).exists() for b in range(blocks)}
        parts = {}
        for f in as_completed(jobs):
            c = jobs[f]
            parts.setdefault(c, []).append(f.result())
            if len(parts[c]) == blocks:
                path(a.arm, *c).write_bytes(encode(total(sorted(parts.pop(c), key=lambda x: x["block"]))))
                print(a.arm, *c, flush=True)


if __name__ == "__main__":
    main()
