"""Cost of a flipped bit of the address list when the receiver asks again for frames that cannot be valid.

A frame of the address list is invalid when an address lies outside the record, the addresses do not increase or the
end mark is wrong. The site_cost experiment decodes such frames as they arrive. Here the same flips are replayed from
the same seeds, and invalid frames count as sent again without a flip. In the run-length format every single flip
gives an invalid frame, so nothing is left to count there.

Settings with d rounds are also evaluated on the middle line, as in readout_line. The codes arm does the same for the
records of the cross_code experiment on one line.

    python -m faultline.experiments.resent_frames {surface,codes,check} [--workers N] [--cells I ...]
"""
import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from faultline.experiments import site_cost
from faultline.experiments.readout_line import every_line, surface_model
from faultline.io import encode, results
from faultline.syndrome import convert, decode, link, words

ROOT = results("resent_frames")
CELLS = [i for i, c in enumerate(site_cost.plan()) if c[0] == "single"]


def shots(cell):
    _, _, d, m, _ = cell[:5]
    return 40_000 if d * m == 3 else 20_000 if d * m <= 33 else 10_000 if m == 1 else 4_000


def block(i, j):
    """Block of a single-flip cell with the random streams of faultline.sampling."""
    _, b, d, m, ppm, _, n = site_cost.plan()[i][:7]
    pipe, column = surface_model(b, d, m, ppm)
    ss = np.random.SeedSequence([site_cost.SEED + i, j]).spawn(24)
    seed = int(ss[0].generate_state(1, dtype=np.uint64)[0])
    det, obs = convert(pipe, pipe.circuit.compile_sampler(seed=seed).sample(n, bit_packed=True))
    clean, w = decode(pipe, det, obs), pipe.n_syn
    frame = words(det, w)
    sizes = np.diff(frame[2]) * w.bit_length()
    changed, invalid = link(det, w, frame, np.random.default_rng(ss[3]).integers(sizes), False)
    failed = decode(pipe, changed, obs)
    r, c = np.nonzero(np.unpackbits(changed ^ det, axis=1, count=w, bitorder="little"))
    kept = ~invalid[r]
    every = every_line(d, column, r[kept], c[kept], np.where(invalid, clean, failed), clean)
    return dict(n=n, clean=int(clean.sum()), bits=int(sizes.sum()), invalid=int(invalid.sum()),
                harm=int((failed & ~clean).sum()), repair=int((clean & ~failed).sum()),
                sha256=hashlib.sha256(np.packbits(failed)).hexdigest(), every=every)


def path(i):
    return ROOT / "records" / (f"surface-{i:03}.json" if isinstance(i, int) else "codes-%s-%03d-%05d.json" % i)


def run(i):
    cell = site_cost.plan()[i]
    d, blocks = cell[2], shots(cell) // cell[6]
    with gzip.open(site_cost.filename(i), "rt", encoding="utf8") as f:
        known = [json.loads(next(f)) for _ in range(blocks)]
    parts = [block(i, j) for j in range(blocks)]
    for new, old in zip(parts, known):
        old = old["sparse"]
        assert [new[k] for k in ("harm", "repair", "bits", "invalid", "sha256")] == [
            old[k] for k in ("harm", "repair", "bits", "malformed", "sha256")], i
    out = dict(cell=i, key=cell[1:5], blocks=blocks, **{k: sum(x[k] for x in parts) for k in ("n", "clean", "bits", "invalid", "harm", "repair")})
    for name, line in (("edge", 1), ("middle", (d + 1) // 2)):
        if name == "edge" or cell[3] == 1:
            out |= {f"{name}_{k}": sum(x["every"][k][line - 1] for x in parts) for k in ("harm", "repair")}
    path(i).write_bytes(encode(out))
    return i


def code_block(kind, d, p, b):
    """One block of the cross_code experiment, for every decoder of the code."""
    from faultline.codes import csr_matrix, memory
    from faultline.decoders.union_find import inspect
    from faultline.experiments import cross_code as cc
    a, key = memory(kind, d, p), (kind, d, p, b)
    seed, seq = cc.streams(key)
    _, s, t = a.sample(cc.N, seed)
    packed = np.packbits(s, axis=1, bitorder="little")
    frame = words(packed, a.width)
    sizes = np.diff(frame[2]) * a.width.bit_length()
    changed, invalid = link(packed, a.width, frame, np.random.default_rng(seq[3]).integers(sizes, size=cc.N, dtype=np.int32), False)
    x = a.project(np.unpackbits(changed, axis=1, count=a.width, bitorder="little"))[0]
    old, out = json.loads(cc.file(key).read_bytes())["rows"], {}
    solve = dict(matching=lambda y: inspect(a.g, a.edge.decode_batch(y), y)[0], UF=lambda y: inspect(a.g, a.uf(y)[0], y)[0],
                 colour=lambda y: a.colour(y).astype(bool), bicycle=lambda y: (a.bp(y)[0] @ a.obs % 2).astype(bool))
    for name in ("matching", "UF") if kind == "surface" else (kind,):
        f = solve["matching" if name == "toric" else name]
        clean, failed = f(s) != t, f(x) != t
        harm, repair = failed & ~clean, clean & ~failed
        out[name] = dict(n=cc.N, invalid=int(invalid.sum()), harm=int(harm.sum()), repair=int(repair.sum()),
                         kept_harm=int((harm & ~invalid).sum()), kept_repair=int((repair & ~invalid).sum()))
        assert [out[name][k] for k in ("invalid", "harm", "repair")] == [
            old[name + "/sparse"][k] for k in ("malformed", "harm", "repair")], (key, name)
    return out


def codes(kind, d, p, workers):
    from faultline.experiments import cross_code as cc
    blocks = [k[3] for k in cc.grid() if k[:3] == (kind, d, p)]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(code_block, *zip(*((kind, d, p, b) for b in blocks))))
    path((kind, d, p)).write_bytes(encode(dict(code=kind, size=d, physical_ppm=p, blocks=len(blocks), decoders={
        k: {f: sum(x[k][f] for x in parts) for f in parts[0][k]} for k in parts[0]})))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("surface", "codes", "check"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--cells", type=int, nargs="+", help="site_cost plan entries to run")
    a = p.parse_args()
    (ROOT / "records").mkdir(parents=True, exist_ok=True)
    if a.arm == "check":
        print(sum(path(i).exists() for i in CELLS), "of", len(CELLS), "surface settings,",
              len(list((ROOT / "records").glob("codes-*.json"))), "of 16 on other codes and in the simplified model")
        return
    if a.arm == "codes":
        from faultline.experiments import cross_code as cc
        for c in dict.fromkeys(k[:3] for k in cc.grid()):
            if not path(c).exists():
                codes(*c, a.workers)
                print(*c, flush=True)
        return
    with ProcessPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(run, i) for i in a.cells or CELLS if not path(i).exists()]):
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
