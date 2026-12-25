# Data

Measured counts and derived tables behind every figure, table and number of the article "Where a
flipped classical bit matters in quantum error correction".

Every injected shot was decoded twice, once clean and once with the fault, so all counts are paired:
`harm` counts shots that failed only with the fault, `repair` shots that failed only without it, and
the signed excess per flip is (harm − repair)/n. Intervals are simultaneous 95% Clopper–Pearson
bounds unless a column says otherwise. Bounds resting on fewer than 100 events carry a zero lower
endpoint, except in `final_readings`, `data_readings`, `correlated_matching` and `stopped_runs`, whose tables keep the exact bounds.

Each folder has the same structure. `records/` holds the output of the matching runner in
`faultline.experiments`, one entry per block of shots with its seed or checksum, and `config.json`
the plan it followed (`readout_line`, `final_readings`, `data_readings` and `correlated_matching` follow the plans of `site_cost` and `geometry`, and the
plans of `raw_rate`, `union_find_memory`, `stopped_runs` and `resent_frames` are in their runners). The tables next to it are written by `faultline.analysis` from those records,
and `summary.json` keeps all quantities at full precision. `SHA256SUMS.txt` lists a checksum for
every file.

## site_cost (Sections 3.1 and 3.2, Fig. 2)

Surface-code memories in both bases, distances 3–21, *d* or 3*d* rounds, physical noise 500–5,000
parts per million (ppm). `records/NNN.jsonl.gz` holds entry NNN of
`faultline/experiments/site_cost_plan.json`, one block per line.

| File | Content |
|---|---|
| `paired_counts.csv` | Every paired count. `experiment` is `single` (one flip per shot at a named site), `baseline` and `validation` (clean and rate-controlled runs), `stress` (bursts of 2–8 adjacent flips), `stability` (stability experiment) or `trend` (two error rates compared). `condition` names the site or arm: `S1` raw reading, `S2` detection event, `sparse`/`rle` compressed link formats, `*_swap` swapped field order, `pair` two random bits, `S1_k`/`S2_k` bursts of k bits, plain numbers an added event-bit error rate in ppm. |
| `raw_and_event_bounds.csv` | Signed excess and bounds for raw-reading and detection-event flips in all 200 settings. |
| `additive_law.csv`, `additive_law_points.csv` | Observed and predicted logical failure under an added event-bit error rate, 600 points, with the eligibility cut (classical term below 0.05). |
| `noise_spread.csv` | Spread of the detection-event cost across physical noise levels, 40 groups. |
| `distance_curves.csv` | Predicted and observed best distance on 60 curves. |
| `boundary_vulnerability.csv` | Change and repair rates per setting. |
| `adjacent_noise_levels.csv` | Effect of raising the event-bit error rate one step. |

## readout_line

Cost of the same flips when the logical value is read along any of the *d* parallel lines of the
surface code instead of the edge line used elsewhere. `records/` replays 10,000 or 40,000 shots of the 100
`site_cost` settings with *d* rounds and all 36 Willow sets of `geometry`. `surface.csv` lists every line and
`willow.csv` the edge and middle lines. `memory_rates.csv` gives the clean failure rate per round in the
200 settings, measured or extrapolated in the distance, and `rate_limits.csv` the flip rates per bit
that add one tenth of it.

## final_readings

Cost of a flipped detection event when the decoder also uses the final readings of the data qubits,
whose parity around a check of the stored type equals that of all events of the check. `records/`
replays 10,000 to 200,000 shots of the 200 `site_cost` settings and all 36 Willow sets of `geometry`.
`surface.csv` and `willow.csv` give counts and bounds, and `allowed` is the flip rate per bit that adds one tenth
to the failure rate of the memory.

## data_readings

Cost of a flipped final reading of a data qubit. `before` is a flip before the last events are formed, `standard` a flip
after that with the standard decoder, and `final` the same with the decoder of `final_readings`. Settings, shots and the
columns `lo`, `hi` and `allowed` are those of `final_readings`, with one tenth of the failures of a memory shared by
its *d*² readings.

## correlated_matching

The flips on the 36 Willow sets of `geometry`, decoded with the second pass of correlated matching, which Google's archive
uses with the same prior. The other folders use this prior without the pass. `S1` is a raw reading, `S2` a detection event on the edge
line, `middle` the same flips on the middle line and `final` the same with the decoder of `final_readings`. `clean` counts
the unflipped records of a set that fail, of 10,000, and `archive` those of correlated matching in Google's archive.

## raw_rate

Raw readings flipped at random at 0.05% to 0.4% per reading in the 54 settings with *d* rounds and a measured
failure rate, and at higher rates where 0.4% adds less than one tenth. `tolerance.csv` gives the added failures as a share of the clean ones (`share_*`, with standard
errors `error_*`) and the interpolated rate that adds one tenth (`tolerated`, with its `relative_error`).

## union_find_memory

Clean failures of the bit-level union-find decoder in the 15 settings of `protection`. `registers.csv` combines
them with `budgets/reliability.csv` and gives the cost of a flipped register bit, over all registers (`all_*`)
and for the cluster parities (`parity_*`), without and with the check of the answer, and the flip rate per bit and
decoding that adds one tenth to these failures.

## stopped_runs

Flips of union-find register bits, with the runs in which the decoder stops counted apart. A flipped root pointer can take
a value that no vertex uses, and the bit-level decoder then returns an empty correction. `records/checked-*` replays the
union-find part of `protection` and repeats each flip at a random growth step, and `records/codes-*` replays the union-find
part of `cross_code`. `registers.csv` lists every register plane. `mixtures.csv` gives a random register bit and a parity
bit per setting, with the cost of all, stopped (`stopped`) and other (`finished`) runs, the parts of the latter that a check
of the answer catches and leaves, and the flip rate per bit and decoding that adds one tenth to the failures of
`union_find_memory`.

## resent_frames

Flips of address-list bits when a frame that cannot be valid is sent again. `records/surface-*` replays 4,000 to 40,000
shots of the 200 `site_cost` settings, on the middle line too for *d* rounds, and `records/codes-*` replays the link part of
`cross_code`. `links.csv` compares the failures added at equal flip rates per bit, which are the bits sent times the cost of
a flip, with those of plain events. `codes.csv` gives the cost of a flip for frames decoded as received and sent again, and
`rank_correlations.csv` repeats the comparisons of `cross_code` with frames sent again and without stopped runs. In the
run-length format every single flip gives an invalid frame, so nothing is left to count.

## detector_priors (Section 3.4)

Matching graphs that include an event-bit error probability of 5, 10 or 20 ppm, compared with the
plain graph on the same shots. `decisions.csv` gives, for 600 settings, whether the informed decoder
lowers the cost of a flip, whether it does so threefold, and its effect on clean and corrupted shots.

## decoder_internals (Section 3.5, Fig. 4)

Faults in named decoder registers and messages for union-find, belief propagation with ordered
statistics, and quantized neural decoders. Each fault is masked, visibly invalid, silently harmless
or silently logical. `outcomes.csv` lists these fates with bounds. `persistent_prefixes.csv` and
`random_layouts.csv` hold persistent faults in the weights of matching edges.

## protection (Section 3.6, Fig. 5)

`residuals.csv` gives, for each site and decoder, the unchecked excess and what remains after a
check with resend or retry, triple modular redundancy and SECDED. `decision` applies the target of
at most 1% residual with less than 5% extra logic. `logic_cost.csv` gives register and checker logic
counts, `relation_checks.csv` the detection of single flips by linear relations among syndrome bits,
and `certificates.json` optimality proofs for small matching problems.

## cross_code (Section 3.7, Table 2, Fig. 6a)

Site rankings for surface codes with matching and union-find, colour codes with Chromobius, toric
codes with matching and two bivariate bicycle codes with belief propagation and ordered statistics,
at 0.5% and 2% noise. `rankings.csv` holds per-site estimates and allowed ranks,
`rank_correlations.csv` the rank correlations between decoder pairs, `outcomes.csv` the fates, and
`growth_reference.json` an independent check of the union-find growth registers.

## budgets (Section 3.8, Fig. 6b)

`event_bit_rate_limits.csv` gives the largest event-bit error rate that keeps the added logical
failure below 10⁻¹² per round in 200 settings, and `distance21_limits.csv` the distance-21 case.
`raw_noise_suppression.csv` is the paired test of error suppression with raw readings corrupted at
10⁻⁴ per bit. `reliability.csv`, `parity_break_even.csv`, `qubit_overhead.csv`,
`hypothetical_week.csv` and `energy_models.csv` hold the reliability targets, parity break-even
points, qubit cost, the hypothetical week of operation and the illustrative energy models.

## willow and geometry (Sections 3.2 and 3.3, Fig. 3)

Derived from Google's public Willow surface-code records (Zenodo record 17566522). Only counts
computed in this work are included, not the original records. `willow/site_cost.csv` gives the cost
of raw-reading and detection-event flips on the ten-cycle runs. `geometry/simulation.csv` and
`geometry/willow.csv` compare the boundary count g = (R + 1)/(4R) and its repair-corrected form
g(1 − 2p) with 36 simulated and 36 hardware settings. `geometry/representation_ranks.csv`
gives, for 88 layouts, the smallest fraction of bits of any lossless re-encoding that cannot behave
like raw readings, and `geometry/constructed_encoding_bound.csv` the cost bound for the
spanning-tree encoding.

## Licence

Creative Commons Attribution 4.0 International (CC BY 4.0), see `LICENSE`. Please cite the article
when using the data.
