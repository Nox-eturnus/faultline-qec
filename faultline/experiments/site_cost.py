"""Cost of one classical flip at each site of a surface-code memory.

Rotated surface codes of distance 3 to 21, both bases, d or 3d rounds and five physical noise
levels. For every setting the experiment measures single flips in raw readings, detection events
and compressed link formats, clean failure rates, failure rates under an added event-bit error
rate, bursts, stability runs, and a circuit-duality check between the two bases.

site_cost_plan.json lists all 837 cells as [mode, basis, distance, rounds/distance, physical ppm,
shots, block size, ...]. Shot allocations were sized from pilot runs before these data were taken.

    python -m faultline.experiments.site_cost {run,check} [--workers N] [--cells I ...]
"""
import argparse
import gzip
import json
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib.metadata import version
from pathlib import Path

from faultline.io import results, save
from faultline.sampling import simulate

ROOT = results("site_cost")
CONFIG = ROOT / "records" / "config.json"
SEED = 3046712580


def plan():
    return json.loads(Path(__file__).with_name("site_cost_plan.json").read_text())


def config():
    return dict(seed=SEED, plan=plan(), python=sys.version,
                versions={s: version(s) for s in ("stim", "numpy", "pymatching", "scipy")})


def filename(i):
    return ROOT / "records" / f"{i:03}.jsonl.gz"


def read(i, cell):
    """All blocks of one cell in order."""
    with gzip.open(filename(i), "rt", encoding="utf8") as f:
        blocks = [json.loads(line) for line in f]
    if len(blocks) != cell[5] // cell[6]:
        raise ValueError(f"cell {i} holds {len(blocks)} blocks")
    return blocks


def write(i, blocks):
    text = "".join(json.dumps(b, separators=(",", ":")) + "\n" for b in blocks)
    tmp = filename(i).with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(text.encode(), mtime=0))
    tmp.replace(filename(i))


def batch(i, cell, first, last):
    return i, first, [simulate(cell, j, SEED + i) for j in range(first, last)]


def jobs(todo, cells):
    for i in todo:
        c = cells[i]
        per = 1 if c[0] == "dual" else max(1, (10000 if c[2] >= 11 else 100000) // c[6])
        total = c[5] // c[6]
        for first in range(0, total, per):
            yield i, c, first, min(first + per, total)


def run(todo, cells, workers):
    """Simulate the missing cells. A cell is written once, when all its blocks are in."""
    parts = defaultdict(dict)
    left = {i: cells[i][5] // cells[i][6] for i in todo}
    queue = jobs(todo, cells)
    with ProcessPoolExecutor(workers) as pool:
        pending = set()
        while True:
            while len(pending) < 2 * workers and (job := next(queue, None)) is not None:
                pending.add(pool.submit(batch, *job))
            if not pending:
                return
            ready, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in ready:
                i, first, blocks = f.result()
                parts[i][first] = blocks
                left[i] -= len(blocks)
                if not left[i]:
                    done = parts.pop(i)
                    write(i, [b for first in sorted(done) for b in done[first]])
                    print(f"cell {i} written", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run", "check"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--cells", type=int, nargs="+", help="run only these plan entries")
    args = parser.parse_args()
    cells = plan()
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    if not CONFIG.exists():
        save(CONFIG, config())
    if json.loads(CONFIG.read_bytes())["plan"] != cells:
        raise ValueError("results folder holds another configuration")
    chosen = range(len(cells)) if args.cells is None else args.cells
    if args.mode == "run":
        run([i for i in chosen if not filename(i).exists()], cells, args.workers)
    print(sum(len(read(i, cells[i])) for i in chosen), "blocks in", len(chosen), "cells")


if __name__ == "__main__":
    main()
