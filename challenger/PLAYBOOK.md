# Full loop — nothing to submitted

Paths assume this tree. `CV=/root/workspace/cascade/cascade/.venv/bin`,
`CT=/root/workspace/cascade/cascade/chain.toml`.

---

## 0. Setup — once

```bash
cd /root/workspace/cascade/cascade
uv sync --frozen --all-extras          # torch, hippius, chain, dev
uv pip install --python .venv/bin/python numba==0.66.0
```

Only the GPU box needs `torch`. Steps 1–4 run on any laptop.

---

## 1. Refresh state — every round, ~2 min, CPU

```bash
curl -sS -o /tmp/latest.json https://s3.hippius.com/cascade-manifests/receipts/latest.json
$CV/python -c "
import json; r=json.load(open('/tmp/latest.json')); v=r['verdict']
print('block', r['epoch_start_block'], 'king uid', v['king_uid'],
      'tenure', v.get('king_tenure_rounds'), 'last LCB', round(v['lcb'],4))
print('king gen:', r['manifest']['entries'][0]['gen_ref'])"
```

If the king changed, fetch it — you always fork the *current* king:

```bash
cd /root/workspace/cascade/kings-fetched
$CV/cascade fetch "<repo>@<full-digest>" --out ./king<N>:<name> --chain-toml $CT
```

Use the **full** digest (`hf:` + 40 hex, or `sha256:` + 64 hex). A truncated ref
fails the grammar check and silently falls through to a chain lookup.

---

## 2. Find targets — ~10 min, CPU

Get a retired pool snapshot (byte-exact, ~48 h lag) and verify it:

```bash
BLK=8820000; DATE=2026-08-11
curl -sSL -o pool.tar "https://huggingface.co/datasets/Tensor-Link/cascade-eval-pool/\
resolve/main/snapshots/$DATE-block-$BLK/block-$BLK.tar"
curl -sSL "https://huggingface.co/datasets/Tensor-Link/cascade-eval-pool/\
resolve/main/snapshots/$DATE-block-$BLK/POOL_SHA256"
sha256sum pool.tar        # must match
mkdir -p pool && tar -xf pool.tar -C pool
```

Use the `-block-<N>` folders only. The plain `snapshots/<date>/` folders are
rebuilds and will not reproduce a receipt.

```bash
cd /root/workspace/cascade/challenger/pipeline
$CV/python loop.py plan --gen ../cand --pool ../pool --receipt /tmp/latest.json --top 20
```

Output is sorted into three buckets:

- **A. TURN ON** — a family exists at weight 0 and is the nearest match. Config
  only. Three consecutive kings have shipped families they built, documented and
  left dead; check this first, every time.
- **B. RETUNE/EXTEND** — nearest family is weighted but fits badly. Usually a
  regime the family excluded (e.g. `_sticky_station` fitted at `hold_frac` 0.84,
  large rebalanced dock systems measure 0.23–0.29).
- **C. MISSING** — distance > 1.0, nothing covers it. New family.

Leverage is the number to trust: `n·(ln loss − ln median)/N`, i.e. round geomean
actually recoverable. Ranking by raw loss puts 2-window sources on top and is
worthless.

---

## 3. Build — hours, CPU

Work **one arm at a time** so you know what carried the result.

*Bucket A* — edit `cand/config.json` → `family_weights`. Note the engine drops
config keys absent from `_DEFAULT_WEIGHTS` **silently**, so a typo costs a round.

*Buckets B/C* — new family, registered at four sites, all index-aligned:

```
_FAMILIES        append name
_DEFAULT_WEIGHTS append 0.0
builders         append the callable  <-- SAME INDEX as _FAMILIES
config.json      set the weight
```

Plus, if it emits counts: add the name to `preserve_integers` and
`preserve_nonnegative`, or the artifact pipeline floats it. (This bug was live in
two kings; both had integer families being silently de-integered.)

Signature is `(rng, n, L) -> ndarray[n, L] float64`. Vectorise it — a per-row
Python loop costs real throughput, and throughput is compute (DEC-CA-0001).

Aim at the **predictive interval**, not the histogram. What should the model
believe about uncertainty for this feed? That is what a quantile loss scores.

---

## 4. Check on CPU — minutes, free

```bash
cd /root/workspace/cascade/challenger
$CV/cascade verify ./cand --chain-toml $CT --skip-runtime     # static
$CV/python pipeline/loop.py match --gen cand --profiles pipeline/_profiles.json
$CV/python tune.py cand 600                                   # sanity only
```

`match` should now show your target feed covered by a weighted family at a
smaller distance. If it doesn't, the family is wrong — stop before spending GPU.

Then the full determinism build (needs ~2 GB free RAM):

```bash
$CV/cascade verify ./cand --chain-toml $CT
```

---

## 5. Validate on GPU — 8–24 GPU-h, the only paid step

```bash
$CV/python ab.py --self-test --chain-toml $CT     # free; calibrates the bar

$CV/python ab.py --candidate cand \
  --king ../kings-fetched/king11:jenn11-uid81 \
  --pool-dir pool --seeds 4 --device cuda --json ab.json
```

Both roles train under one shared seed and score on the same windows — the
round's actual controlled experiment. Rules already wired in: `num_samples`
stays at 100 (a cheap screen mis-ranks tight-interval strategies), and scoring
uses the per-window geomean (DEC-CA-0009).

Costs: heat fidelity 2 GPU-h per paired seed, duel fidelity 6. Use **4–9 seeds** —
one run's 95% half-width (±2.3 pp) is wider than the 2 % margin. Cache the king's
checkpoint per seed to halve it.

**Gate.** From `--self-test`: a 3 % point estimate gives LCB ≈ +0.014 and *loses*;
~5 % clears. Also check `per-source` in the output — a gain concentrated in a few
feeds gives a wide bootstrap and a weak LCB no matter how good the mean looks.

---

## 6. Submit

```bash
$CV/cascade verify ./cand --chain-toml $CT            # must pass in full
$CV/cascade deploy ./cand --hub-repo <ns>/<name> \
   --wallet-name <coldkey> --wallet-hotkey <hotkey>
$CV/cascade round --hotkey <hotkey>                   # deadline
$CV/cascade reveal-status <hotkey>                    # did it land
```

Deploy defaults to a timed reveal just before the epoch boundary, which keeps
your code hidden until the round starts. One submission per hotkey — re-register
to try again. 12 h rounds; commit strictly before the boundary.

---

## 7. Observe, then repeat

```bash
$CV/cascade heat --hotkey <hotkey>     # where you placed in the screen
$CV/cascade duel                       # the settled verdict
```

Then back to step 1 with the new receipt. Whether you won or lost, the receipt
tells you which feeds you lose on — that is the next iteration's target list.

---

## Cadence and gates

| step | where | cost | gate to continue |
|---|---|---|---|
| 1 refresh | CPU | 2 min | — |
| 2 target | CPU | 10 min | leverage ≥ ~1 % available |
| 3 build | CPU | hours | — |
| 4 check | CPU | minutes | `verify` OK **and** `match` distance dropped |
| 5 validate | GPU | 8–24 GPU-h | **LCB ≥ 0.02, point ≥ ~5 %** |
| 6 submit | chain | 0.1 TAO + hotkey | — |

Steps 1–4 are free and kill most candidates. Only spend step 5 on something that
already passed step 4. At a 12 h cadence you get ~11 h of CPU discovery per round
and a short GPU burst at the end.

## Scale, honestly

Top 10 feeds ≈ 6.3 % leverage, top 20 ≈ 8.7 % — leverage is a ceiling, not a
prediction, and realised gain is a fraction of it. Expect to need the top 20–40
feeds, i.e. several turns of this loop, to hold a 5 % point estimate. One arm will
not do it.
