# cascade SN91 — throne analysis, updated 2026-08-13

Supersedes `REPORT-2026-08-05.md`. All data from public sources: the receipts index
and latest receipt on `s3.hippius.com/cascade-manifests`, the miners' public HF/Hub
generator repos (`cascade fetch`), and the byte-exact eval-pool snapshots on
`Tensor-Link/cascade-eval-pool` (SHA256-verified). Repo pulled to `5e885b3`.

---

## 1. Where the subnet is

**Ten kings.** Since the last report the throne moved twice:

| # | king | uid | crowned | reign |
|---|------|-----|---------|-------|
| 8 | `angry-bird/gen-d79b2f553e11` | 49 | 8758800 | **11 rounds** |
| 9 | `cascade-private/gen334` | 31 | 8794800 | 4 rounds |
| 10 | **`garuda-labs/gen-04f5171856b6`** | **124** | **8809200 (Aug 10)** | **5, current** |

angry-bird held far longer than the trend predicted. Current king's reign:

| block | chal | LCB | point est. | win rate | Wilcoxon p |
|---|---|---|---|---|---|
| 8809200 | 124 | +0.0220 | 3.85% | 0.608 | 2.7e-27 |
| 8812800 | 96 | −0.0194 | −0.55% | 0.496 | 7.0e-01 |
| 8816400 | 68 | −0.0060 | 0.74% | 0.519 | 9.7e-02 |
| 8820000 | 145 | −0.0040 | 1.10% | 0.534 | 3.7e-03 |
| 8823600 | 134 | −0.0130 | −0.13% | 0.486 | 6.4e-02 |
| 8827200 | 177 | +0.0079 | 2.97% | 0.532 | 2.6e-04 |
| 8830800 | 211 | **+0.0099** | **3.09%** | 0.533 | **8.4e-05** |

Latest round: king geomean **0.23539**, challenger **0.22810**, 2000 windows, 864 clusters.
The last two challengers were *statistically decisive* (p < 3e-4) with point estimates
above the 2% margin, and both lost on the LCB. That failure mode is now systematic.

**Warm-start is LIVE.** The manifest carries
`warm_start_ckpt = …ckpt-r13527411684103147578-challenger-toto2-4m`. Nobody trains from
random init any more — and the promoted checkpoint is a *challenger's*, not a king's.

**Protocol changes since Aug 5:** `heat_n_windows` **256 → 2000** (heat and duel now use
the same eval size), `bench_hold_max_hours` 3 → 6, `cascade_top_k = 3`,
`cascade_quality_epsilon = 0.05`. New nodes DEC-CA-0012 (tie-aware cohort duel, ships
inert), DEC-CA-0013 (warm-start top-K propose-and-verify), DEC-CA-0014 (staged scratch
control — the team's own hedge that warm-start may destroy the from-scratch signal),
DEC-CA-0015 (promotion members by measured error decorrelation). Round bench reports are
now public-read, and the TIME-skip that would have made Cascade inert is fixed.

---

## 2. The current king

`garuda-labs/gen-04f5171856b6`, 1,144 lines. **Fully obfuscated** — every identifier
(`_k00…_k31`, `_qsv00…_qsv358`, methods `_qsa00/_qsa09/_qsa11/_qsa17`) *and* every
config key (`p00…p95`, `k42…k87`). No `name`, no `description`.

It is nonetheless the same engine: the internal default-weight table `_qsv09` is
**byte-identical** to angry-bird's `_DEFAULT_WEIGHTS`, and `_qsv10` (the artifact-exempt
set) is exactly angry-bird's `_CLEAN`. That fixes the mapping with no ambiguity:
`k00…k27` = `trend_seasonal_ar … coastal_residual`, in order.

### 2.1 The config is boobytrapped

`__init__` uses the same silent-drop pattern as its ancestor — `if k in _qsv336` — so
config keys absent from the registry are **ignored without warning**. The shipped config
exploits this:

```
p03 raw sum        = 1.9078850000
  registry keys    = 1.0000000000   <- the real, already-normalised mixture
  decoy keys       = 0.9078850000   <- k80, k87, k42, k48 (+ p34-p37 at 0.0)
```

The four decoys carry **91% of the written mass and do nothing**. A naive read of
`config.json` reports the prior as dominated by four families that do not exist. The same
trick is repeated in `p20` (3 decoys: `p65`, `p80`, `k85`) and `p30` (4 decoys: `k81`,
`p95`, `p55`, `p87`) — 15 decoy keys in total.

> **Correction to the Aug 5 read.** I initially computed top-3 concentration as **0.434**
> from the raw file. That number is wrong — it counts the decoys. The **effective** top-3
> is **0.612**.

### 2.2 Effective mixture (25 active of 32)

| family | garuda-labs | angry-bird |
|---|---|---|
| `step_level` | **0.28903** | 0.29375 |
| `ar2` | **0.17007** | 0.23500 |
| `conditional_stability` (free) | **0.15288** | 0.41125 |
| `k29` CS·calm=drift | 0.06760 | — |
| `k28` CS·calm=const | 0.04829 | — |
| `k30` CS·calm=int-counts | 0.04829 | — |
| `k31` CS·calm=sparse | 0.02897 | — |
| `vol_regime_switch` | 0.02913 | 0.0 |
| 17 others | ≤0.026 each | ≤0.012 each |
| zeroed | chaotic, weekly_demand, tidal_harmonic, bounded_counts, held_rate, sticky_station, coastal_residual | 6 families |

Concentration trend: `0.31 → 0.44 → 0.54 → 0.77 → 0.94` (angry-bird) → **0.61**.
A partial reversal, not a collapse — `step_level` is untouched at ~0.29.

### 2.3 The "new" families are a decomposition, not new mathematics

`k28…k31` are one line each:

```python
def _k28(rng, n, L): return _k14(rng, n, L, _qsv284=0)   # ...=1, =2, =3 for k29/k30/k31
```

`_k14` is `conditional_stability`; the new keyword-only `_qsv284` overrides the per-row
`calm_kind` draw with a constant. Angry-bird's version sampled its four calm modes
uniformly (25% each) and could not tune them. **Splitting them into separately-weightable
families is the real innovation** — the search can now shape the calm-mode mixture.

Measured emission profile (N=300, L=4096, horizon=64, JIT warm):

| family | flat horizon | integer | ≥0 | zero-heavy | snaive | ser/s |
|---|---|---|---|---|---|---|
| `k14` CS free mix | 15.0% | 0% | 14.3% | 24.3% | 0.0339 | 1406 |
| `k28` calm=const | **40.0%** | 0% | 9.3% | 0.0% | 0.0344 | 2576 |
| `k29` calm=drift | 0.0% | 0% | 7.3% | 0.0% | 0.0326 | 2128 |
| `k30` calm=int-counts | 10.3% | 0% | **51.3%** | 2.7% | **0.0234** | 2340 |
| `k31` calm=sparse | 20.0% | 0% | 0.0% | **99.7%** | 0.0486 | 2618 |
| `k15` step_level | **62.0%** | **63.7%** | 32.0% | 1.3% | **0.0018** | 3386 |
| `k03` ar2 | 0.0% | 0% | 0.0% | 0.0% | 0.6939 | 8722 |

Aggregate conditional-stability mass is **0.346** (vs angry-bird's 0.411) but now *shaped*:
the flat mode (`k28`) and the intermittent/zero mode (`k31`) are dialled independently of
the count mode (`k30`).

### 2.4 The observation model was switched back ON

This is the substantive change and it is invisible in the family weights.

| observation param | angry-bird | garuda-labs |
|---|---|---|
| `quantize_rate` | 0.02 | **0.30** |
| `irregular_hold_rate` | 0.0 | **0.50** |
| `irregular_hold_prob` | — | 0.05 – 0.35 |
| `censor_rate` | 0.0 | 0.0 |
| `regular_hold_rate` | 0.0 | 0.0 |
| `shock_row_rate` | 0.0 | 0.0 |
| `augment.tsmixup` | 0.0 | **0.10** |

Angry-bird ran a deliberately pristine corpus. garuda-labs quantises 30% of rows onto
16–256-level grids and forward-fills 50% of rows at 5–35% per step. That is exactly the
texture of real sensor telemetry — discretised, with repeated held values — and it is
where the corpus-level integer gain comes from.

### 2.5 numba

Three `@njit(cache=False, fastmath=False)` kernels: AR(1) recursion, AR(2) recursion, and
a threshold/SETAR recursion with ±1e6 clamping — precisely the loops that cannot vectorise.
`fastmath=False` is the correct call: `True` would break the byte-identical-corpus
requirement. `cache=False` avoids a JIT cache on disk.

Even so it runs **slower** than its ancestor: 443 vs 601 series/s warm (1.81 vs
2.46 Mpts/s). The re-enabled observation model costs more than numba recovers. Given
DEC-CA-0001 ("wall is the law"), that is a real compute concession.

---

## 3. Corpus vs. terrain

400 series per generator, same harness (`measure.py`); pool figures from the SHA-verified
snapshots.

| | flat horizon | integer | zero-heavy | snaive median |
|---|---|---|---|---|
| angry-bird (king 8) | 30.0% | 21.0% | 11.8% | 0.0399 |
| **garuda-labs (king 10)** | **29.5%** | **55.5%** | 4.8% | 0.0363 |
| eval pool — Aug 03 | 7.5% | 82.7% | 5.8% | 0.0707 |
| **eval pool — Aug 11** | **4.2%** | **69.4%** | 8.5% | **0.1997** |

**What changed between kings 8 and 10 is essentially one axis: integer-valuedness,
21% → 55.5%.** Flatness, snaive activity and length are unchanged. That was the winning
delta, and it is exactly the gap the Aug 5 report identified as the largest unexploited
axis (pool 83% integer vs king 21%).

**The flatness overshoot got worse.** The Aug 4 rebalance shrank the pool 3516 → 1978
series, cut exactly-flat horizons 7.48% → 4.20% and raised median activity 2.8×
(0.071 → 0.200). Both kings sit near 30% flat — the current king is now **7× past** the
pool's flat rate and **5.5× flatter** in the median. That mismatch is the widest it has
ever been.

---

## 4. The field

Of 23 heat entrants in the latest round, **12 are `cascade-private/*`** — 6 of the ranked
top 10, plus the #1 that advanced, plus 2 that failed to train. `cascade-private/gen334`
(king 9) **cannot be fetched anonymously**: the Hub refuses the pull as a private repo.

The heat is also statistically tied at the top: rank 1 has `p_best = 0.3923`, ranks 2–4
have 0.236 / 0.120 / 0.163, and CRPS spans only 0.10816 → 0.11264 across all 21 ranked
entrants (4%). Which generator advances is close to a coin flip among the top four — the
exact condition DEC-CA-0012 was written for, and it ships inert.

---

## 5. Openings

1. **Flatness, still.** 29.5% emitted vs 4.2% in the pool. Every king since #6 has carried
   `step_level` at ~0.29 and none has re-tuned it against the rebalanced pool.
2. **Integer is now contested but not closed** — 55.5% emitted vs 69.4% in the pool.
3. **The observation model is the newly-opened front.** garuda-labs uses only 2 of its 6
   artifact types (quantise, irregular hold). `censor_rate`, `regular_hold_rate` and
   `shock_row_rate` are all still 0.0 in every king to date, and the pool's real feeds
   exhibit all three.
4. **Throughput.** The current king is 26% slower than its predecessor. A prior that
   matches its terrain *and* runs at angry-bird's speed gets more tokens under the wall.
5. **The margin, not the mean.** Two consecutive challengers were better at p < 3e-4 and
   still lost. Variance reduction — consistent gains across sources — is worth more than
   a larger spiky edge.

## 6. Caveats

* Emission statistics are 400-series draws at one seed; treat ±2pp as noise.
* `_qsv284` mode semantics are inferred from the ancestor's readable
  `_conditional_stability`; the mapping is verified by matching default tables and the
  `_CLEAN` set, not by upstream documentation.
* King 9 (`cascade-private/gen334`) could not be inspected — private repo.
