# Challenger build plan — beat `garuda-labs/gen-04f5171856b6` (uid 124)

Written 2026-08-13 against pool snapshot `block-8820000` (Aug 11) and receipt
`round 8830800`. Every number below is measured, not estimated; sources in
`../king-analysis/REPORT.md`.

---

## 1. Context

Two of the last three challengers already beat this king on the mean
(p = 2.6e-04 and 8.4e-05, point estimates 2.97% and 3.09%) and lost on the
confidence bound. So the goal is not "be better" — it is **be decisively better,
and survive a near-tied heat**.

### Target

```
LCB = point − 1.645·σ ≥ 0.02        observed σ ≈ 1.28 pp
```

| σ | point estimate needed |
|---|---|
| 1.28 pp (status quo) | **4.1%** |
| 0.90 pp | 3.5% |
| 0.64 pp | 3.05% |

**Primary target: ≥4.1% point estimate, or ≥3% with the per-source spread halved.**
Historical dethrones landed at LCB +0.0234 … +0.1085.

Secondary gate: the heat is a coin flip at the top (rank-1 `p_best` = 0.3923;
CRPS spans 4% across 21 ranked entrants; 12 of 23 are `cascade-private/*` forks
within 0.1% of each other). Only `finalists = 1` advances. A marginal gain will
not reliably reach the duel — this must be a step change.

---

## 2. Fork base: king 8, with king 10's deltas ported

**Fork `../kings-fetched/king8:angry-bird-uid49`** (readable, named identifiers),
not the current king.

Rationale: king 10 is fully obfuscated (`_k00…_k31`, `_qsv00…_qsv358`,
config keys `p00…k87`) **and carries 15 decoy config keys** — four of which hold
91% of the written `p03` mass and are silently ignored. Editing that safely is a
liability. We already have king 10 fully decoded, and its improvements over
king 8 are small and well understood:

| king 10 delta | port cost |
|---|---|
| CS calm-mode split (`k28…k31`) | one kw-only arg on `_conditional_stability` + 4 one-line wrappers |
| numba AR(1)/AR(2)/threshold-AR kernels | 3 small `@njit(cache=False, fastmath=False)` functions replacing the `lfilter` row loops |
| observation model re-enabled | config values only |
| observation refactor (136 → 86 lines) | skip; cosmetic |

`fastmath=False` is mandatory — `True` breaks the byte-identical-corpus
requirement that `cascade verify` enforces.

Working dir: `/root/workspace/cascade/challenger/gen/`
(`generator.py`, `config.json`, `requirements.txt`).

---

## 3. Stages

Each stage is independently testable. Do not combine before measuring —
you need to know which lever carried the result.

### Stage 0 — scaffold + baseline
- Copy king 8 → `gen/`; port the four deltas above; keep king 8's named families.
- Add `numba` to `requirements.txt` (allowlisted; hash-locked).
- Reproduce king 8's published corpus stats to prove the port is faithful:
  flat 30.0%, integer 21.0%, snaive 0.040 (±2pp tolerance).
- **Exit:** `cascade verify gen/` passes (layout, static guard, hash-locked deps,
  byte-identical corpus at fixed seed).

### Stage 1 — throughput (largest single lever)

The trainer must consume **3.70 M tokens/s** = **903 series/s at L=4096** to spend
its 40e9-token budget inside the 3-hour wall. Measured:

| | series/s | % of required |
|---|---|---|
| garuda-labs (king 10) | 443 – 527 | 49 – 58% |
| angry-bird (king 8) | 601 | 66% |

**Both incumbents are generator-bound and stop on the wall, not the token budget.**
Corroborated by wandb: miners recorded 15k vs 152k steps — a 10× compute spread.
DEC-CA-0001 makes this policy, not accident: *"generator throughput is a compute
multiplier."*

Where the time goes (measured, king 10, in-pipeline):

| stage | share of wall |
|---|---|
| observation model (`_measurement_artifacts`) | **27.9%** |
| family generation | ~60% |
| assembly / sanitize | remainder |

But the families in **isolation** sustain 2846 series/s. The gap is **batch
fragmentation**: 25 active families over a 2048-row chunk ⇒ ~82 rows per
vectorized call.

Fixes, in expected value order:
1. **Raise `_CHUNK` 2048 → 4096, then 8192.** One constant. Memory: 8192×4096×8 B
   = 268 MB/chunk, doubled by the observation model's `original.copy()`, times
   `prefetch_depth`. Measure RSS against the **4096 MB** sandbox rlimit; back off
   to 4096 if it exceeds ~2.5 GB.
2. **Restructure the conditional-stability sampler** (0.346 of mass, the only
   per-row Python loop). It currently makes **13 RNG calls inside the per-segment
   loop with data-dependent draw sizes**, so it cannot be JIT'd in place. Rewrite:
   pre-draw segment lengths as one `(n, max_segments)` call (max ≈ 24 at
   `_CS_*` bounds), pre-draw calm-mode noise as full `(n, L)` blocks, then make
   the assembly a pure `@njit` kernel over pre-drawn arrays. **This changes the
   corpus** — that is fine and intended; it is a new generator, not an
   accelerated copy of the old one.
3. **Cheapen the observation path**: the artifacts operate on full `(n, L)` rows
   even when only a fraction of rows are selected. Index first, transform the
   subset, write back.
4. Consolidate near-zero-weight families (king 10 has 17 families at ≤0.026)
   to raise per-family batch size.

**Exit: ≥903 series/s warm, single process.** Stretch: ≥1200 (a 2× compute
advantage over the incumbent).

### Stage 2 — terrain recalibration

| | king 10 | pool (Aug 11) | target |
|---|---|---|---|
| exactly-flat horizon | 29.5% | **4.2%** | **8 – 10%** |
| integer-valued | 55.5% | **69.4%** | **~68%** |
| snaive median | 0.036 | **0.200** | 0.10 – 0.15 |

Do **not** match the pool exactly. The round metric is a per-window geometric
mean, so log-space leverage still rewards over-representing easy regimes — just
not by 7×. Target ~2× the pool's flat rate as the hypothesis to test.

Mechanics: `step_level` 0.289 → ~0.10; reallocate to mid-activity dynamics and to
Stage 4's families. Keep the CS calm-mode split and re-tune `k28`/`k31` (flat and
sparse modes) downward relative to `k30` (integer counts).

### Stage 3 — observation artifacts nobody has ever used

`censor_rate`, `regular_hold_rate` and `shock_row_rate` are **0.0 in every king to
date**. The code is written, tested and wired — this is a config change.

| param | all kings | proposed | models |
|---|---|---|---|
| `regular_hold_rate` | 0.0 | **0.15 – 0.25** | sensor sampled slower than recorded (pool spans 5-min → hourly) |
| `censor_rate` | 0.0 | **0.08 – 0.12** | saturation — docks at capacity, gauges clipping |
| `shock_row_rate` | 0.0 | **0.05 – 0.10** | real outliers (`shock_prob` 0.001 – 0.005) |
| `quantize_rate` | 0.30 (king 10) | keep | discretised sensor grids |
| `irregular_hold_rate` | 0.50 (king 10) | keep | gappy/held telemetry |

### Stage 4 — activate the families built for this pool

King 10 zeroes families that map directly onto the pool's dominant feeds:

| family | king 10 | pool evidence |
|---|---|---|
| `sticky_station` — *"small-integer, extremely sticky, capacity-reflected random walk"* | **0.0** | literally a GBFS dock model; `gbfs_*_station_status` are the pool's most numerous and flattest feeds (Divvy 62%, Taipei 47%, Bergen 44%) |
| `bounded_counts` | 0.0 | integer occupancy under hard capacity |
| `tidal_harmonic`, `coastal_residual` | 0.0 | `marine_ie_tide_gauges`, `pegelonline_rhine_gauges` |
| `weekly_demand` | 0.0 | weekly cycles across energy/transport |
| `grid_flow` | 0.007 | `aemo_nem_5min`, `elexon_gb_generation_by_fuel_30min` |

These also serve Stage 2's integer target — `sticky_station` and `bounded_counts`
are integer by construction.

---

## 4. Verification

**CPU, free, every stage:**
- `cascade verify gen/` — layout, static guard, hash-locked deps, byte-identical
  corpus at a fixed seed. Must pass before anything else counts.
- `python ../king-analysis/measure.py gen/` — flat / integer / snaive / throughput
  against the Stage 2 targets.
- Compare against the extracted pool snapshot (`block-8820000`, SHA-verified).

**GPU, paid:**
- `cascade score gen/ --pool-dir <snapshot>` paired against
  `../kings-fetched/king10:garuda-labs-uid124` at an identical seed.
- Budget: heat fidelity 1.0 h × 2 = 2 GPU-h/pair; duel fidelity 3 h × 2 = 6 GPU-h/pair.
  **4 – 9 paired seeds** — one run's 95% half-width (±2.34 pp) is wider than the
  2 pp margin. Cache the king's checkpoint per seed to halve the cost.
- **Never reduce `num_samples` below 100.** The subnet made exactly this mistake
  and fixed it 2026-07-27: finite-sample CRPS bias grows with predictive spread,
  so a low-sample screen mis-prices precisely the tight-vs-wide-interval
  strategies at issue here.
- Score with the **per-window geomean** (DEC-CA-0009), never the pooled MWSQL.
- Check that the gain is **uniform across sources** — that is what buys the LCB.

**Harness validation (do this first, ~6 GPU-h):** receipts publish
`generation_seed`, `training_seed`, the pool ref and `eval_context.window_ids`.
Replay round 8830800 and check you land near the published LCB of +0.0099. Without
an L40S and the pinned worker image you will not match bit-exactly, but if you are
not in the neighbourhood, every later number is worthless.

---

## 5. Risks

- **Warm-start changes the question.** Since 2026-08-10 nobody trains from random
  init; runs start from a promoted *challenger* checkpoint. Complementary data may
  now beat reinforcing data. DEC-CA-0014 exists because the team does not know
  either. Treat all pre-Aug-10 mixture intuition — including Stage 2's targets —
  as provisional.
- **Heat coin-flip.** With `finalists = 1` and a 4%-wide field, a 1% edge advances
  ~40% of the time. Stack the levers; do not ship a tweak.
- **`_CHUNK` × memory.** 4096 MB rlimit is hard. Measure RSS.
- **Determinism.** numba `fastmath=False`; no RNG draws off the producer thread;
  no `hash()`, no set/dict-iteration-order dependence.
- **Dedup.** Structural changes are the safe category — DEC-CA-0008 drops only
  exact identity (tree/token/rename). Pure weight tweaks are shadow-labelled
  `config_only`.
- **Cost.** 0.1 TAO and a fresh hotkey per attempt; 12-hour rounds.

## 6. Sequencing

Stage 0 → Stage 1 (CPU-verifiable, largest lever, no GPU needed) → Stages 2–4
individually on CPU corpus stats → combine → GPU paired A/B → submit.

Stages 1 and 3 are the two nobody has touched. Stage 1 is measurable to
completion without spending a single GPU-hour.
