# Challenger build — results (2026-08-13)

Generator at `gen/` (`generator.py`, `config.json`, `requirements.txt`).
Forked from king 8 (`angry-bird`), with king 10's deltas ported and four stages
of changes on top. Plan: `PLAN.md`.

## What was verified

| check | result |
|---|---|
| `cascade verify --skip-runtime` (layout, static guard, hash-locked deps, allowlist) | **OK: would be accepted by the trainer** |
| determinism — same seed, 2000 series, streamed sha256 | **PASS** (`d0594bd42ab38357…`) |
| determinism — different seed produces different corpus | **PASS** |
| output contract — 400 series: 1-D float64, finite, within float32 ceiling | **PASS**, all len 4096 |
| peak RSS | **429 MB** against the 4096 MB sandbox rlimit |

Stage 0 was validated by reproducing king 8 **bit-for-bit** (identical corpus
digest) after porting the numba kernels — proving the JIT kernels reproduce
`scipy.signal.lfilter` exactly and that the `calm_mode` plumbing left the RNG
stream untouched.

The full `cascade verify` (16384-series determinism build) could not run here:
it needs ~1.1 GB for two corpora and the box has ~900 MB free. **Run it before
submitting.**

## Terrain vs. the live pool

500–600 series per generator, same harness (`tune.py`), against the SHA-verified
Aug-11 snapshot `block-8820000`.

| | flat horizon | integer | zero-heavy | snaive median |
|---|---|---|---|---|
| **ours** | **7.50%** | **62.33%** | **9.50%** | **0.163** |
| king 10 (current) | 28.50% | 54.33% | 5.00% | 0.036 |
| king 8 (previous) | 30.00% | 20.67% | 12.00% | 0.036 |
| **eval pool (Aug 11)** | **4.20%** | **69.35%** | **8.46%** | **0.200** |

Mean relative distance from the pool across the four statistics:
**ours 29.8%, king 10 180.8%, king 8 202.1%** — about **6× closer** than the
incumbent.

## Throughput — measured honestly

Sequential trials on this box disagreed wildly (the same code measured 1392 and
911 ser/s minutes apart) because a miner and the editor server are competing for
CPU. **Interleaved** trials — all three generators alternating within each round,
which cancels load drift — give tight, trustworthy ratios:

| generator | median ser/s | IQR |
|---|---|---|
| **ours** | **712** | [706, 753] |
| king 10 | 615 | [603, 638] |
| king 8 | 471 | [466, 516] |

**ours vs king 10: 1.16×.** Not the 1.78× an earlier sequential run suggested.

Why the gain is modest: the conditional-stability rewrite cut that family's cost
by ~4× (667 → 2200-3800 ser/s per pinned variant), but Stages 3–4 spent much of
it — the three newly-enabled observation artifacts cost ~30% of wall time, and
the new count families carry their own cost. That was a deliberate trade of
compute for terrain fit.

Absolute rates here are depressed by contention; none of the three reaches the
903 ser/s feed rate on this box. **The ratio transfers; the absolute number must
be re-measured on the training host.**

## What changed

**Code** (`generator.py`, 1725 → ~1875 lines)
1. Three `@njit(cache=False, fastmath=False)` kernels — AR(1), AR(2), threshold-AR.
   `fastmath=False` is load-bearing: it preserves the byte-identical corpus.
2. `_conditional_stability` gains `calm_mode`, and four one-line families pin it
   (`cs_const`/`cs_drift`/`cs_counts`/`cs_sparse`), making the calm-mode mixture
   tunable instead of a hard-coded 25/25/25/25.
3. **CS resampler rewritten**: all randomness pre-drawn in vectorised calls, the
   segment assembly moved into a JIT kernel. Dynamic ingredients and calm-mode
   blocks are now drawn only for the rows that use them — the original built all
   four ingredients at full `(n, L)` and discarded three quarters.
4. `bounded_counts` and `weekly_demand` added to `preserve_nonnegative`;
   `bounded_counts` to `preserve_integers`. Both are integer-by-construction and
   were being floated by the artifact pipeline — invisible while they sat at
   weight 0.
5. A runtime guard that raises if `builders` and `_FAMILIES` fall out of
   alignment (the silent-corruption footgun in this engine).

**Config** — 30 active families (king 10 runs 25):
- flatness drivers cut: `step_level` 0.294 → 0.03
- count families raised from zero: `bounded_counts` 0.37, `sticky_station` 0.15,
  `seasonal_counts` 0.10, `weekly_demand` 0.09, `intermittent` 0.06, `epi_decay` 0.05
- tide/grid families switched on: `coastal_residual`, `tidal_harmonic`, `grid_flow`
- **three artifacts no king has ever used**: `regular_hold_rate` 0.20,
  `censor_rate` 0.10, `shock_row_rate` 0.08

## The verdict harness (`ab.py`)

Terrain numbers are a proxy. `ab.py` runs the actual test: both generators
trained under ONE shared `RoundSeeds`, scored on the SAME window set, judged by
the repo's own `cascade.eval.koth.evaluate_round` with `KothParams` built from
the live `chain.toml` (verified equal to `[scoring]`: margin 0.02, alpha 0.05,
B 10000, min_windows 200, dethrone_cp 1).

`--self-test` drives that bootstrap with synthetic paired scores and needs no
GPU. It calibrates what winning costs, at ~1200 windows and 15% per-window noise:

| true edge | LCB | clears margin |
|---|---|---|
| 2% | +0.0099 | no |
| **3%** | **+0.0143** | **no** |
| 5% | +0.0429 | yes |
| 8% | +0.0680 | yes |

That is the independent confirmation of the target in `PLAN.md` §1: a 3% edge
loses. Recent real challengers scored 2.97–3.09% and lost on exactly this.

## Sampling noise in the terrain numbers

The percentages above come from 400–600 series draws; re-running at a different
n moves them by 2–3 pp (flat measured 7.50% at n=600 and 5.75% at n=400). Treat
them as approximate, and prefer larger n when comparing close candidates.

## What is NOT verified

**That this beats the king.** Terrain proximity is a *hypothesis* about what the
round metric rewards, not a measurement of it. The only real test is a paired
GPU A/B against `king10:garuda-labs-uid124` at identical seeds — 6 GPU-h per
paired seed, 4–9 seeds, per `PLAN.md` §4. Nothing here substitutes for that.

Two specific ways this could be wrong:
- **Warm-start.** Since Aug 10 nobody trains from random init. Data complementary
  to the promoted checkpoint may beat data that matches the pool's marginals.
  DEC-CA-0014 exists because the team does not know either.
- **Flatness may be undershot.** At 7.5% we sit at 1.8× the pool, where the king
  is at 6.8×. If log-space leverage on near-zero-loss windows matters more than
  I judged, the optimum is above the pool rate and possibly above ours.

## Next

1. `cascade verify ./gen` in full, on a box with ≥2 GB free.
2. Replay round 8830800 from its published seeds and `window_ids`; confirm the
   harness lands near the published LCB of +0.0099.
3. Paired A/B vs king 10, 4–9 seeds, `num_samples=100`, per-window geomean.
4. Check the gain is uniform across sources — that is what buys the LCB.
