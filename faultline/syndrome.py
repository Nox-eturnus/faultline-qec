"""Rotated surface-code memories and the classical syndrome path: raw readings, detection events and
compressed link formats. All bit indices are little endian within packed bytes."""
from functools import lru_cache
import hashlib

import numpy as np
import stim

from faultline.pipeline import Pipeline


@lru_cache(maxsize=2)
def setup(basis, d, multiplier, ppm):
    p = ppm / 1e6
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_" + basis.lower(), distance=d, rounds=d*multiplier,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p)
    width = (d*d-1)*d*multiplier
    if circuit.num_measurements - d*d != width or circuit.num_detectors != width:
        raise ValueError("Unexpected memory layout")
    return Pipeline(circuit, width)


def toggle(packed, rows, bits):
    np.bitwise_xor.at(packed, (rows, bits >> 3), (1 << (bits & 7)).astype(np.uint8))


def convert(pipe, meas):
    return pipe.converter.convert(measurements=meas, separate_observables=True,
                                  bit_packed=True)


def decode(pipe, det, obs):
    pred = pipe.decoder.decode_batch(det, bit_packed_shots=True)
    return pred[:, 0] != obs[:, 0]


def words(det, width):
    """Ragged arrays represented by row ids, absolute positions and offsets."""
    n = len(det)
    row, pos = np.nonzero(np.unpackbits(det, axis=1, count=width, bitorder="little"))
    offsets = np.cumsum(np.r_[0, np.bincount(row, minlength=n)+1])
    absolute = np.full(offsets[-1], width, dtype=np.int32)
    absolute[np.arange(len(pos))+row] = pos
    return np.repeat(np.arange(n), np.diff(offsets)), absolute, offsets


def link(det, width, frame, choice, run_length):
    """Flip a bit on the wire and reconstruct the entire frame, terminal included."""
    rows, absolute, offsets = frame
    bits = width.bit_length()
    if np.any(choice < 0) or np.any(choice >= np.diff(offsets)*bits):
        raise ValueError("Bit outside frame")
    index = offsets[:-1] + choice // bits
    mask = 1 << (choice % bits)
    out = np.zeros_like(det)
    end = offsets[1:]-1
    if run_length:
        # Changing one zero count translates this event and the entire suffix.
        prior = np.where(index == offsets[:-1], -1, absolute[index-1])
        gap = absolute[index]-prior-1
        delta = (gap ^ mask)-gap
        pos = absolute + np.where(np.arange(len(rows)) >= index[rows], delta[rows], 0)
        malformed = pos[end] != width
    else:
        pos = absolute.copy()
        pos[index] ^= mask
        invalid = (pos >= width)
        invalid[end] = pos[end] != width
        unordered = np.r_[False, np.diff(pos) <= 0]
        unordered[offsets[:-1]] = False
        malformed = np.logical_or.reduceat(invalid | unordered, offsets[:-1])
    keep = pos < width
    toggle(out, rows[keep], pos[keep])
    return out, malformed


def counts(failed, clean, **extra):
    return dict(n=len(failed), k=int(failed.sum()), harm=int((failed & ~clean).sum()),
                repair=int((clean & ~failed).sum()),
                sha256=hashlib.sha256(np.packbits(failed)).hexdigest(), **extra)


def single(pipe, n, streams):
    width = pipe.n_syn
    seed = int(streams[0].generate_state(1, dtype=np.uint64)[0])
    meas = pipe.circuit.compile_sampler(seed=seed).sample(n, bit_packed=True)
    det, obs = convert(pipe, meas)
    clean = decode(pipe, det, obs)
    results = {"clean": counts(clean, clean)}
    for i, label in enumerate(("S1", "S2"), 1):
        index = np.random.default_rng(streams[i]).integers(width, size=n)
        if i == 1:
            toggle(meas, np.arange(n), index)
            failed = decode(pipe, *convert(pipe, meas))
        else:
            changed = det.copy()
            toggle(changed, np.arange(n), index)
            failed = decode(pipe, changed, obs)
        results[label] = counts(failed, clean, bits=n*width)
    frame = words(det, width)
    sizes = np.diff(frame[2])*width.bit_length()
    for i, label in enumerate(("sparse", "rle"), 3):
        choice = np.random.default_rng(streams[i]).integers(sizes)
        changed, bad = link(det, width, frame, choice, i == 4)
        results[label] = counts(decode(pipe, changed, obs), clean, bits=int(sizes.sum()),
                                malformed=int(bad.sum()))
    return results


RATES = (5, 10, 20)


def rate(pipe, n, streams):
    width = pipe.n_syn
    seed = int(streams[0].generate_state(1, dtype=np.uint64)[0])
    det, obs = pipe.circuit.compile_detector_sampler(seed=seed).sample(
        n, separate_observables=True, bit_packed=True)
    clean = decode(pipe, det, obs)
    results = {"clean": counts(clean, clean)}
    for i, ppm in enumerate(RATES, 1):
        rng = np.random.default_rng(streams[i])
        # Uniform subset given the population is exactly an iid Bernoulli field.
        population = rng.binomial(n*width, ppm/1e6)
        rows, bits = divmod(rng.choice(n*width, population, replace=False), width)
        active, local, multiplicity = np.unique(rows, return_inverse=True, return_counts=True)
        failed = clean.copy()
        if len(active):
            changed = det[active]
            toggle(changed, local, bits)
            failed[active] = decode(pipe, changed, obs[active])
        groups = {}
        for name, indices in (("one", active[multiplicity == 1]),
                              ("multi", active[multiplicity > 1])):
            groups[name+"_n"] = len(indices)
            groups[name+"_k"] = int(failed[indices].sum())
            groups[name+"_clean"] = int(clean[indices].sum())
        results[str(ppm)] = counts(failed, clean, flips=int(population), **groups)
    return results
