"""Shared settings and bookkeeping for decoder fault injection: seeds, block size, the code grid
and the four fates of an injected fault (masked, visibly invalid, silently harmless, silent logical)."""
from pathlib import Path
from hashlib import sha256
from itertools import product
import numpy as np
import pymatching
import stim
from faultline.decoders.interfaces import Surface, Bicycle
from faultline.io import digest

MODELS = Path(__file__).resolve().parent / "models"
SEED = 0xC3201226
N = 10000
GRID = {"priors":[(0,0)] + list(product((1,2),range(1,17))),
        "surface":list(product((3,5,7,9,11),(1000,2000,5000))),
        "bicycle":list(product((72,144),(20000,50000))),
        "neural":[(d,5000) for d in (3,5,7)]}


def stream(*args):
    return np.random.default_rng([SEED,*args])


def seed(*args):
    return int(np.random.SeedSequence([SEED,*args]).generate_state(1,dtype=np.uint64)[0])


def count(flags):
    return int(np.count_nonzero(flags))


def fates(changed,invalid,logical,clean,bad):
    changed=changed|invalid
    silent=changed & ~invalid
    assert not (logical & ~changed).any()
    flags=np.stack([changed,invalid,logical,clean,bad],axis=1)
    return dict(n=len(clean),masked=count(~changed),visible=count(invalid),
                harmless=count(silent & ~logical),silent=count(silent & logical),
                wrong=count(silent & bad),clean=count(clean),faulty=count(bad),
                harm=count(bad & ~clean),repair=count(clean & ~bad),
                sha256=sha256(np.packbits(flags).tobytes()).hexdigest())


