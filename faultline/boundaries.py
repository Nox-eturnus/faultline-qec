"""Stability experiments and burst faults, which need their own circuits and boundaries."""
from functools import lru_cache

import numpy as np
import pymatching
import stim

from faultline.pipeline import Fault, Pipeline, inject
from faultline.syndrome import counts, setup


def parity_patch(basis, d, rounds, p):
    """Unrotated planar graph. Each edge data qubit belongs to exactly two stars.

    The product of all vertex checks is identity. Dualize X and Z by reversing
    the CNOT roles and using the opposite data preparation and readout.
    """
    if basis not in ("X", "Z") or rounds < 2 or d < 2:
        raise ValueError("Expected X or Z and at least two vertices and rounds")
    side = 2*d-1
    xy = [(x, y) for y in range(side) for x in range(side)]
    q = {v:i for i, v in enumerate(xy)}
    data = [q[x,y] for x,y in xy if (x+y)%2]
    stars = [q[x,y] for x,y in xy if not (x%2 or y%2)]
    faces = [q[x,y] for x,y in xy if x%2 and y%2]
    checks = stars + faces
    xchecks = stars if basis == "X" else faces
    size = len(checks)
    c = stim.Circuit()
    for i, v in enumerate(xy):
        c.append("QUBIT_COORDS", [i], v)
    c.append("R" if basis == "X" else "RX", data)
    flip = "X_ERROR" if basis == "X" else "Z_ERROR"
    c.append(flip, data, p)
    layers = []
    for dx, dy in [(0,-1), (1,0), (-1,0), (0,1)]:
        layer = []
        for a in checks:
            x,y = xy[a]
            b = q.get((x+dx, y+dy))
            if b is not None:
                layer.extend([a,b] if a in xchecks else [b,a])
        layers.append(layer)
    rec = stim.target_rec
    for t in range(rounds):
        c.append("R", checks)
        c.append("X_ERROR", checks, p)
        c.append("DEPOLARIZE1", data, p)
        c.append("H", xchecks)
        c.append("DEPOLARIZE1", xchecks, p)
        for layer in layers:
            c.append("TICK")
            c.append("CX", layer)
            c.append("DEPOLARIZE2", layer, p)
        c.append("TICK")
        c.append("H", xchecks)
        c.append("DEPOLARIZE1", xchecks, p)
        c.append("X_ERROR", checks, p)
        c.append("M", checks)
        for i, a in enumerate(checks):
            if t or a in faces:
                targets = [rec(i-size)] + ([rec(i-2*size)] if t else [])
                c.append("DETECTOR", targets, [*xy[a], t])
        if not t:
            c.append("OBSERVABLE_INCLUDE", [rec(i-size) for i in range(d*d)], 0)
    c.append(flip, data, p)
    c.append("M" if basis == "X" else "MX", data)
    for a in faces:
        x,y = xy[a]
        neighbors = [q[x-1,y], q[x+1,y], q[x,y-1], q[x,y+1]]
        targets = [rec(data.index(b)-len(data)) for b in neighbors]
        targets.append(rec(checks.index(a)-size-len(data)))
        c.append("DETECTOR", targets, [x,y,rounds])
    return c, size*rounds


class Windows:
    """Commit edges by their earlier endpoint and pass crossing parity forward."""

    def __init__(self, pipe, commit, buffer):
        if commit < 1 or buffer < 1:
            raise ValueError("Positive commit and buffer required")
        coords = pipe.circuit.get_detector_coordinates()
        times = np.array([int(coords[i][2]) for i in range(len(coords))])
        self.windows = []
        start = 0
        stop = int(times.max()) + 1
        while start < stop:
            cut = min(start+commit, stop)
            if cut == stop-1:  # include the closing data layer
                cut = stop
            end = min(stop, cut+buffer)
            nodes = np.flatnonzero((times >= start) & (times < end))
            local = {v:i for i,v in enumerate(nodes)}
            carry = np.flatnonzero(times == cut)
            carry_ids = {v:i+1 for i,v in enumerate(carry)}
            graph = pymatching.Matching()
            for a,b,meta in pipe.decoder.edges():
                if b is not None and times[b] < times[a]:
                    a,b = b,a
                if a not in local:
                    continue
                ids = set()
                if times[a] < cut:
                    ids.update(meta["fault_ids"])
                    if b is not None and times[b] >= cut:
                        ids.add(carry_ids[b])
                if b is None or b not in local:
                    graph.add_boundary_edge(local[a], fault_ids=ids, weight=meta["weight"],
                                            merge_strategy="smallest-weight")
                else:
                    graph.add_edge(local[a], local[b], fault_ids=ids, weight=meta["weight"])
            graph.ensure_num_fault_ids(1+len(carry))
            self.windows.append((nodes, carry, graph))
            start = cut

    def predict(self, det):
        residual = det.copy()
        pred = np.zeros(len(det), dtype=bool)
        for nodes, carry, graph in self.windows:
            result = graph.decode_batch(np.ascontiguousarray(residual[:,nodes])).astype(bool)
            pred ^= result[:,0]
            residual[:,carry] ^= result[:,1:]
        return pred


@lru_cache(maxsize=2)
def prepare(mode, basis, d, m, ppm):
    if mode == "stress":
        pipe = setup(basis, d, m, ppm)
        return pipe, Windows(pipe, d, d)
    circuit, n_syn = parity_patch(basis, d, m*d, ppm/1e6)
    return Pipeline(circuit, n_syn), d*d


def measurements(pipe, n, stream):
    seed = int(stream.generate_state(1, dtype=np.uint64)[0])
    return pipe.circuit.compile_sampler(seed=seed).sample(n)


def stability(config, n, streams):
    pipe, stars = config
    meas = measurements(pipe, n, streams[0])
    clean = pipe.decode(*pipe.convert(meas), n)
    result = {"clean":counts(clean, clean)}
    for i, (label, width) in enumerate([("raw", pipe.n_syn), ("parity", stars)], 1):
        changed = meas.copy()
        inject(changed[:,:width], Fault("S1"), np.random.default_rng(streams[i]))
        # A parity constituent affects both syndrome and recorded observable.
        failed = pipe.decode(*pipe.convert(changed), n)
        result[label] = counts(failed, clean, bits=n*width)
    return result


def stress(config, n, streams):
    pipe, windows = config
    meas = measurements(pipe, n, streams[0])
    det, obs = pipe.convert(meas)
    clean = pipe.decode(det, obs, n)
    online = windows.predict(det) ^ obs[:,0]
    guess = np.random.default_rng(streams[1]).integers(2, size=n).astype(bool)
    padded = np.pad(det, ((0,0),(0,1)))
    padded[:,-1] ^= True
    result = {"clean":counts(clean, clean), "window":counts(online, online),
              "guess":counts(guess ^ obs[:,0], clean),
              "padding":counts(pipe.decode(padded[:,:-1], obs, n), clean)}
    for i, site in enumerate(("S1","S2")):
        for length in range(1, 9):
            rng = np.random.default_rng(streams[2+i*8+length-1])
            fault = Fault(site, "burst", length=length)
            if site == "S1":
                changed = meas.copy()
                inject(changed[:,:pipe.n_syn], fault, rng)
                edited, _ = pipe.convert(changed)
            else:
                edited = det.copy()
                inject(edited, fault, rng)
            if length == 1:
                failed = windows.predict(edited) ^ obs[:,0]
                result["window_"+site] = counts(failed, online)
            else:
                failed = pipe.decode(edited, obs, n)
                result[f"{site}_{length}"] = counts(failed, clean)
    return result
