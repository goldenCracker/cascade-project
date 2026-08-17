# cascade challenger

A generator built to dethrone `garuda-labs/gen-04f5171856b6` (uid 124) on SN91.

```
gen/            the submission — generator.py, config.json, requirements.txt
PLAN.md         why these changes, with the target numbers
RESULTS.md      what was measured, and what was NOT
tune.py         corpus terrain vs the live eval pool  (CPU, seconds)
ab.py           paired A/B vs the king -> LCB verdict  (GPU, hours)
```

## Quick check (no GPU)

```bash
python tune.py gen 600           # terrain vs the Aug-11 pool
python ab.py --self-test         # statistics wiring + what edge clears the margin
cascade verify ./gen             # what the trainer will run (needs ~2 GB free)
```

## The real test (GPU)

Terrain proximity is a hypothesis. The verdict is a paired bootstrap on a shared
window set, which is what `ab.py` runs:

```bash
# 1. get a retired pool snapshot (byte-exact, ~48h lag) and verify it
curl -L -o pool.tar https://huggingface.co/datasets/Tensor-Link/cascade-eval-pool/\
resolve/main/snapshots/2026-08-11-block-8820000/block-8820000.tar
sha256sum pool.tar     # must match that folder's POOL_SHA256
mkdir -p pool && tar -xf pool.tar -C pool

# 2. paired A/B — both roles trained under ONE seed, scored on the SAME windows
python ab.py --candidate gen \
             --king ../kings-fetched/king10:garuda-labs-uid124 \
             --pool-dir pool --seeds 4 --device cuda --json ab.json
```

Cost: ~2 GPU-h per paired seed at the heat budget, ~6 at duel fidelity. Use
**4–9 seeds** — a single run's 95% half-width (±2.3 pp) is wider than the 2%
margin, so one seed cannot tell you anything.

Two rules the subnet learned the hard way, both already wired in:
- **never** drop `num_samples` below 100 — finite-sample CRPS bias grows with
  predictive spread, so a cheap screen mis-ranks exactly the tight-interval
  strategies at issue here (fixed upstream 2026-07-27);
- score with the **per-window geomean**, not pooled MWSQL (DEC-CA-0009).

## Reading the result

`lcb` is the verdict; it must clear `margin` (0.02). The self-test calibrates
what that costs: at ~1200 windows a **3% true edge gives LCB ≈ +0.014 and
loses**; ~5% clears. Recent real challengers scored 2.97–3.09% and lost on
exactly this.

`per-source` is the other half. A gain concentrated in a few feeds produces a
wide bootstrap and a weak LCB. Broad and uniform is what converts a point
estimate into a cleared bound.

## Submitting

```bash
cascade verify ./gen                      # must pass in full first
cascade deploy ./gen --hub-repo <ns/name> \
    --wallet-name <coldkey> --wallet-hotkey <hotkey>
```

One submission per hotkey — re-register to try again. Rounds are 12h; commit
strictly before the epoch boundary (`cascade round` shows the deadline).
