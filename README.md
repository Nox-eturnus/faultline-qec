# faultline

Fault injection for the classical half of quantum error correction. Every bit that a qubit readout
produces passes through classical hardware before it becomes a logical answer. `faultline` flips
classical bits at named places on that path and measures what each flip does to the logical failure
rate of a memory experiment.

Each corrupted shot is decoded next to its clean twin. New failures (*harm*) and accidental fixes
(*repair*) are counted separately, and the cost of a site is the signed excess per flip,
(harm − repair) / shots.

| Site | What is flipped | Module |
|---|---|---|
| S1 | raw ancilla readings | `faultline.pipeline`, `faultline.syndrome` |
| S2 | detection events | `faultline.pipeline`, `faultline.syndrome` |
| S3 | sparse and run-length link formats | `faultline.syndrome` |
| S4, S5 | decoder priors, registers, messages and weights | `faultline.decoders` |
| S6, S7 | corrections and the logical frame bit | `faultline.experiments.protection`, `cross_code` |

## Install

Python 3.12 or later and a C++17 compiler are needed.

```
pip install -r requirements.txt
pip install -e .
python -m faultline.decoders.kernels g++
python -m unittest discover tests
```

The third command compiles the bit-level union-find and belief-propagation kernels. The published
results used MinGW-w64 GCC 8.1.0 on Windows.

## Use

```python
from faultline import Fault, Pipeline, memory

distance = 5
pipe = Pipeline(memory("Z", distance, 0.002), distance * (distance**2 - 1))
print(pipe.run(100_000, [Fault("S2")], seed=1))   # one flipped detection event per shot
print(pipe.run(100_000, [Fault("S1")], seed=1))   # one flipped raw reading per shot
```

## Layout

```
faultline/
  pipeline, syndrome, boundaries   circuits, fault models, paired decoding, link formats, bursts
  sampling, detector_models        block samplers, fault-aware matching graphs
  codes                            surface, colour, toric and bivariate bicycle memories
  signatures, encoding             which encodings of detection events can behave like raw readings
  protection, certificates         parity relations, checkers, SECDED, voting, cost model, optimality proofs
  decoders/                        union-find, BP+OSD, neural and matching decoders with injectable state
  experiments/                     runners that write per-block records
  analysis/                        records to tables, with simultaneous exact intervals
figures/                           draws the article figures from the tables
data/                              published records and tables (see data/README.md)
tests/
```

## Reproduce the published tables and figures

Results are read from and written to the folder in `FAULTLINE_RESULTS` (default `./results`).
Point it at a copy of `data` to rebuild every table from the published records:

```
cp -r data results
python -m faultline.analysis
python figures/make_figures.py results
```

Three steps (`signatures`, `encoding` and `encoding_bound`) and the two hardware experiments read
Google's public Willow records (Zenodo record 17566522). Download
`google_reinforcement_learning_qec.zip` and set `FAULTLINE_WILLOW` to its path. Without the archive
these steps are skipped and the published tables stay in place.

## Repeat the experiments

Start from an empty results folder. Runs are deterministic, resume after an interruption, and skip
records that already exist.

| Command | Measures | Shares its data with |
|---|---|---|
| `python -m faultline.experiments.site_cost run` | cost per flip, additive law, bursts, stability | `rate_limits`, `budgets` |
| `python -m faultline.experiments.detector_priors run` | decoders told about classical errors | |
| `python -m faultline.experiments.decoder_faults run` | faults in decoder registers, messages and weights | |
| `python -m faultline.experiments.protection link run` and `decoder run` | checked links and checked decoders | `budgets` |
| `python -m faultline.experiments.cross_code run` | the same faults in four code families | `budgets` |
| `python -m faultline.experiments.suppression run` | error suppression with corrupted readings | `rate_limits` |
| `python -m faultline.experiments.willow_costs` | flips in hardware records | `encoding_bound` |
| `python -m faultline.experiments.boundary_geometry run` | the boundary formula in simulation and hardware | `encoding_bound` |
| `python -m faultline.experiments.readout_line surface` and `willow` | cost of a flip when the logical value is read along any line | reads `site_cost`, `boundary_geometry` |
| `python -m faultline.experiments.final_readings surface` and `willow` | cost of a flipped event when the decoder also uses the final data readings | reads `site_cost`, `boundary_geometry` |
| `python -m faultline.experiments.data_readings surface` and `willow` | cost of a flipped final data reading, before or after the last events are formed | reads `site_cost`, `boundary_geometry` |
| `python -m faultline.experiments.correlated_matching willow` | the flips of `geometry`, `readout_line` and `final_readings` on Willow records, decoded with correlated matching | reads `boundary_geometry` |
| `python -m faultline.experiments.raw_rate run` | rate of random raw-reading flips that a memory tolerates | reads `readout_line` |
| `python -m faultline.experiments.union_find_memory run` | clean failure rate of the bit-level union-find decoder | |
| `python -m faultline.experiments.stopped_runs checked` and `codes` | register flips split into runs that stop and runs that finish | reads `protection`, `cross_code` |
| `python -m faultline.experiments.resent_frames surface` and `codes` | address-list flips when invalid frames are sent again | reads `site_cost`, `cross_code` |

The full set is a long computation, so start with a part. `--cells` runs part of the site-cost
plan, for example `python -m faultline.experiments.site_cost run --cells 229`, and
`python -m unittest tests.test_records` recomputes one published block from most experiments and
compares it with the stored record.

The three small neural decoders ship with the package. `python -m faultline.decoders.training`
retrains them on a GPU with CuPy.

## Third-party code

`faultline/decoders/kernels/third_party/ldpc` contains headers from
[ldpc](https://github.com/quantumgizmos/ldpc) 2.4.1 by Joschka Roffe under the MIT licence.

## Licence

The code is released under the MIT licence (`LICENSE`). Everything in `data/` is released under the
Creative Commons Attribution 4.0 International licence (`data/LICENSE`). The bundled ldpc headers
keep their own MIT licence.
