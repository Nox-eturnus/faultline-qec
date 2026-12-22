"""Memory circuits, single-site fault models and the paired clean/faulty decoding pipeline."""
from dataclasses import dataclass
from math import sqrt
from statistics import NormalDist

import numpy as np
import pymatching
import stim


@dataclass(frozen=True)
class Fault:
    site: str
    mode: str = "single"
    rate: float = 0
    length: int = 1
    index: int = 0
    value: int = 0

    def __post_init__(self):
        if self.site not in ("S1", "S2") or self.mode not in ("single", "rate", "burst", "stuck"):
            raise ValueError("Unknown site or fault model")
        if not 0 <= self.rate <= 1 or (self.mode != "rate" and self.rate):
            raise ValueError("Only rate mode takes an epsilon in [0, 1]")
        if self.length < 1 or (self.mode != "burst" and self.length != 1):
            raise ValueError("Only bursts can have length > 1")
        if self.value not in (0, 1) or self.index < 0:
            raise ValueError("Invalid stuck bit")
        if self.mode != "stuck" and (self.index or self.value):
            raise ValueError("Only stuck faults take an index and value")


def inject(bits, fault, rng):
    """Mutate a shot-by-bit view, returning the starts for single flips or bursts."""
    n, width = bits.shape
    if fault.mode == "stuck":
        bits[:, fault.index] = fault.value
    elif fault.mode == "rate":
        # Bernoulli field conditional on its population is a uniform subset.
        size = bits.size
        count = rng.binomial(size, fault.rate)
        if count:
            positions = rng.choice(size, count, replace=False)
            bits[positions // width, positions % width] ^= True
    else:
        start = rng.integers(width - fault.length + 1, size=n)
        rows = np.arange(n)
        for offset in range(fault.length):
            bits[rows, start + offset] ^= True
        return start


def memory(basis, d, p):
    if basis not in ("X", "Z"):
        raise ValueError("Use X or Z")
    return stim.Circuit.generated(
        "surface_code:rotated_memory_" + basis.lower(), distance=d, rounds=d,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p,
    )


class Pipeline:
    def __init__(self, circuit, n_syn, decoder=None):
        if circuit.num_observables != 1 or not 0 < n_syn <= circuit.num_measurements:
            raise ValueError("Expected one observable and a valid syndrome prefix")
        self.circuit = circuit
        self.n_syn = n_syn
        self.converter = circuit.compile_m2d_converter()
        if decoder is None:
            dem = circuit.detector_error_model(decompose_errors=True)
            decoder = pymatching.Matching.from_detector_error_model(dem)
        self.decoder = decoder

    def sample(self, shots, faults, seed, batch_size=10000):
        """Return failure flags, paired clean flags for single mode and S2 positions.

        A fixed Stim call per seed makes decoder batch boundaries irrelevant.
        S1 assumes the supplied prefix excludes logical readout measurements.
        """
        if shots <= 0 or batch_size <= 0:
            raise ValueError("Shots and batch size must be positive")
        streams = np.random.SeedSequence(seed).spawn(1 + len(faults))
        stim_seed = int(streams[0].generate_state(1, dtype=np.uint64)[0])
        meas = self.circuit.compile_sampler(seed=stim_seed).sample(shots)
        paired = len(faults) == 1 and faults[0].mode == "single"
        clean = self.decode(*self.convert(meas), batch_size) if paired else None
        for fault, stream in zip(faults, streams[1:]):
            if fault.site == "S1":
                inject(meas[:, :self.n_syn], fault, np.random.default_rng(stream))
        det, obs = self.convert(meas)
        positions = None
        for fault, stream in zip(faults, streams[1:]):
            if fault.site == "S2":
                positions = inject(det, fault, np.random.default_rng(stream))
        return self.decode(det, obs, batch_size), clean, positions

    def convert(self, meas):
        return self.converter.convert(measurements=meas, separate_observables=True)

    def decode(self, det, obs, batch_size):
        failed = np.empty(len(det), dtype=bool)
        for start in range(0, len(det), batch_size):
            sl = slice(start, start + batch_size)
            failed[sl] = self.decoder.decode_batch(det[sl])[:, 0] != obs[sl, 0]
        return failed

    def run(self, shots, faults, seed, batch_size=10000):
        failed, clean, _ = self.sample(shots, faults, seed, batch_size)
        return summarize(failed, clean)


def wilson(k, n, z=1.96):
    if not 0 <= k <= n or n == 0:
        raise ValueError("Invalid count")
    center = (k + z*z/2) / (n + z*z)
    half = z * sqrt(k*(1-k/n) + z*z/4) / (n + z*z)
    return (center - half if k else 0.0, center + half if k < n else 1.0)


def summarize(failed, clean=None):
    """Keep pilot P(fail|fault) distinct from the paired excess over clean shots."""
    n, k = len(failed), int(failed.sum())
    lo, hi = wilson(k, n)
    result = dict(shots=n, failures=k, probability=k/n, lo=lo, hi=hi,
                  upper_bound_only=k < 100)
    if clean is not None:
        harm = int((failed & ~clean).sum())
        repair = int((clean & ~failed).sum())
        # Bonferroni difference of two 97.5% Wilson intervals for paired outcomes.
        z = NormalDist().inv_cdf(0.9875)
        h, r = wilson(harm, n, z), wilson(repair, n, z)
        result.update(harm=harm, repair=repair, kappa=(harm-repair)/n,
                      kappa_lo=h[0]-r[1], kappa_hi=h[1]-r[0])
    return result
