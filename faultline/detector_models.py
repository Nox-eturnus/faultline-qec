"""Detector-error-model tools: boundary geometry, raw-reading supports and decoders told about
classical faults."""
import numpy as np
import pymatching
import stim


def geometry(circuit, basis, d):
    xyz = np.array(list(circuit.get_detector_coordinates().values()), dtype=int)
    same = (xyz[:, 0] + xyz[:, 1]) % 4 == (2 if basis == 'X' else 0)
    axis = xyz[:, int(basis == 'Z')]
    near = same & (axis < d)
    edge = same & (axis == 2)
    rounds = circuit.num_detectors // (d*d - 1)
    if 4*near.sum() != (rounds+1)*(d*d-1) or edge.sum() != (rounds+1)*(d+1)//2:
        raise ValueError("Unexpected check lattice")
    return near, edge, np.where(same, axis//2, 0)


def raw_supports(pipe):
    """Columns of the detector parity map restricted to syndrome measurements."""
    columns = [[] for _ in range(pipe.n_syn)]
    measured = detector = 0
    for inst in pipe.circuit.flattened():
        measured += inst.num_measurements
        if inst.name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
            for t in inst.targets_copy():
                if not t.is_measurement_record_target:
                    raise ValueError("Expected record targets")
                index = measured + t.value
                if index < pipe.n_syn:
                    if inst.name != 'DETECTOR' or index < 0:
                        raise ValueError("Unexpected syndrome observable")
                    columns[index].append(detector)
            detector += inst.name == 'DETECTOR'
    if not all(len(c) in (1, 2) for c in columns):
        raise ValueError("Unexpected syndrome signature")
    return columns


def mechanisms(pipe, site, rate):
    if not 0 <= rate < .5:
        raise ValueError("Expected a classical probability in [0, 0.5)")
    if site == 'S2':
        return stim.DetectorErrorModel(
            f'error({rate}) D0\nshift_detectors 1') * pipe.circuit.num_detectors
    if site != 'S1':
        raise ValueError("Only S1 and S2 have fixed input columns here")
    extra = stim.DetectorErrorModel()
    for column in raw_supports(pipe):
        extra.append('error', rate, [stim.target_relative_detector_id(i) for i in column])
    return extra


def extended(pipe, site, rate):
    physical = pipe.circuit.detector_error_model(decompose_errors=True)
    extra = mechanisms(pipe, site, rate)
    # Reset relative detector indices. Physical edges come first to retain
    # the dominant physical logical label at coincident boundary edges.
    return physical.flattened() + extra if rate else physical


def decoder(dem):
    return pymatching.Matching.from_detector_error_model(dem)


def predict(graph, det):
    return graph.decode_batch(det, bit_packed_shots=True)[:, 0].astype(bool)


def distances(pipe, physical, aware, edge):
    """Graphlike undetected distances and an actual one-fault decoder witness."""
    bit = int(np.flatnonzero(edge)[0])
    syndrome = np.zeros((2, (len(edge)+7)//8), dtype=np.uint8)
    syndrome[1, bit//8] = 1 << (bit % 8)
    for g in (pipe.decoder, *aware):
        if predict(g, syndrome).tolist() != [False, True]:
            raise ValueError("Invalid single-S2 witness")
    # Positive supports are identical for all three nonzero priors.
    mixed = physical.flattened() + mechanisms(pipe, 'S2', 1e-5)
    witness = mixed.shortest_graphlike_error()
    return dict(physical=len(physical.shortest_graphlike_error()),
                mixed=len(witness), mixed_witness=str(witness),
                classical_s2=1, bit=bit)
