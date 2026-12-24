"""Clean failure rate of the bit-level union-find decoder, the reference for faults in its registers.

The decoder is the one whose registers are flipped in decoder_faults and protection, on the same Z memories
with d rounds. Each part has its own seed.

    python -m faultline.experiments.union_find_memory {run,check} [--workers N]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from faultline.decoders.common import GRID, Surface
from faultline.io import encode, results

ROOT = results("union_find_memory")
SEED = 0x55464D45
BLOCK, PARTS = 10_000, 50
SHOTS = {3: 10_000_000, 5: 10_000_000, 7: 10_000_000, 9: 6_000_000, 11: 6_000_000}
FEWER = 500_000                                         # enough at 0.5% noise


def shots(d, ppm):
    return FEWER if ppm == 5000 else SHOTS[d]


def part(d, ppm, j):
    g, failed = Surface(d, ppm), 0
    flips = np.flatnonzero(g.logical)
    for k in range(shots(d, ppm) // BLOCK // PARTS):
        seq = np.random.SeedSequence([SEED, d, ppm, j, k])
        s, t = g.sample(BLOCK, int(seq.generate_state(1, dtype=np.uint64)[0]))
        y, trap = g.uf(s)
        assert not trap.any()
        failed += int((np.bitwise_xor.reduce(y[:, flips], axis=1) != t).sum())
    return failed


def path(d, ppm):
    return ROOT / "records" / f"{d:02}-{ppm:04}.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("run", "check"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    (ROOT / "records").mkdir(parents=True, exist_ok=True)
    todo = [c for c in GRID["surface"] if not path(*c).exists()]
    if a.arm == "check":
        print(len(GRID["surface"]) - len(todo), "of", len(GRID["surface"]), "settings")
        return
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = {c: [pool.submit(part, *c, j) for j in range(PARTS)] for c in todo}
        for (d, ppm), fs in jobs.items():
            failed = [f.result() for f in fs]
            path(d, ppm).write_bytes(encode(dict(distance=d, physical_ppm=ppm, n=shots(d, ppm), failed=sum(failed), parts=failed)))
            print(d, ppm, sum(failed), flush=True)


if __name__ == "__main__":
    main()
