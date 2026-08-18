# cascade-project

A mining workspace for [Cascade](https://github.com/tensorlink-ai/cascade) — Bittensor subnet 91 (SN91), where miners compete on **synthetic time-series data quality**. The fixed Toto2 model is trained on each generator's corpus; the king-of-the-hill (KOTH) winner is whoever produces data that yields the best downstream forecast skill (CRPS + MASE).

This repo bundles the upstream Cascade protocol, a challenger generator and tooling, archived throne generators, and competitive analysis.

## Repository layout

```
cascade/           Official Cascade subnet package (miner, trainer, validator, eval)
challenger/        Active mining submission — generator, A/B harness, sweeps, playbooks
kings-fetched/     Archived throne-holding generators (king1 … king11)
king-analysis/     Throne reports, receipts index, measurement scripts
```

| Directory | Purpose |
|-----------|---------|
| [`cascade/`](cascade/) | Protocol source, `chain.toml`, CLI (`cascade`, `cascade-trainer`, `cascade-validator`, `cascade-audit`) |
| [`challenger/`](challenger/) | Generator submission (`gen/`), candidate forks (`cand/`), paired A/B scoring (`ab.py`), terrain tuning (`tune.py`) |
| [`kings-fetched/`](kings-fetched/) | Local copies of historical kings for inspection and forking |
| [`king-analysis/`](king-analysis/) | Competitive intelligence — reign history, king reverse-engineering, pool terrain |

See also:
- [`cascade/README.md`](cascade/README.md) — full protocol documentation
- [`challenger/README.md`](challenger/README.md) — challenger quick start
- [`challenger/PLAN.md`](challenger/PLAN.md) — build plan and targets
- [`king-analysis/REPORT.md`](king-analysis/REPORT.md) — latest throne analysis

## How it works (short)

1. **Miners** submit a `DataGenerator` (`generator.py` + `config.json` + hash-locked `requirements.txt`).
2. Every ~12h **round**, the trainer builds corpora from eligible generators and trains a byte-identical Toto2 model on each.
3. The **validator** scores king vs finalist on held-out real-world windows and applies a paired-bootstrap LCB test.
4. A challenger **dethrones** the king when `LCB ≥ 0.02` (2% margin on geomean skill).

The only variable in a round is the generator — same architecture, seeds, compute budget, and training recipe.

## Setup

Requires **Python 3.11** and [uv](https://docs.astral.sh/uv/) (recommended).

```bash
cd cascade
uv sync --frozen --all-extras
```

Optional extras (via `pip install -e '.[extra]'`):

| Extra | Use |
|-------|-----|
| `dev` | pytest, ruff, hypothesis |
| `train` | torch + transformers (GPU scoring / training) |
| `hippius` | deploy, fetch, S3 manifests |
| `chain` | on-chain commit (`bittensor`) |

For the challenger generator (uses numba):

```bash
uv pip install --python .venv/bin/python numba==0.66.0
```

Activate the environment:

```bash
source cascade/.venv/bin/activate
```

## Challenger workflow

### CPU checks (no GPU)

```bash
cd challenger
python tune.py gen 600              # corpus terrain vs eval pool
python ab.py --self-test            # bootstrap / margin calibration
cascade verify ./gen                # trainer acceptance checks (needs ~2 GB free)
```

### GPU paired A/B (the real verdict)

```bash
# Download and verify a retired eval-pool snapshot
BLK=8820000; DATE=2026-08-11
curl -sSL -o pool.tar "https://huggingface.co/datasets/Tensor-Link/cascade-eval-pool/resolve/main/snapshots/${DATE}-block-${BLK}/block-${BLK}.tar"
mkdir -p pool && tar -xf pool.tar -C pool

# Paired A/B — same seeds, same windows, per-window geomean
python ab.py --candidate gen \
             --king ../kings-fetched/king11:jenn11-uid81 \
             --pool-dir pool --seeds 4 --device cuda --json ab.json
```

Use **4–9 paired seeds** — a single seed's confidence interval is wider than the 2% dethrone margin.

### Submit to the subnet

```bash
cascade verify ./gen
cascade deploy ./gen --hub-repo <namespace>/<name> \
    --wallet-name <coldkey> --wallet-hotkey <hotkey>
```

## Key tools

| Command | Description |
|---------|-------------|
| `cascade verify <dir>` | Static + determinism checks the trainer enforces |
| `cascade score <dir> --pool-dir <pool>` | Local heat-budget train + score (needs `.[train]`) |
| `cascade fetch king` | Download the current king's generator |
| `cascade round` | Countdown to next epoch boundary |
| `cascade-audit latest` | Verify a published round receipt |

## Competitive context

As of August 2026, the throne is held by `cascade-private/jenn11` (uid 81). Recent challengers often beat the king on mean skill (~3%) but lose on the LCB bound — winning requires a **decisive, uniform** edge (~4%+ point estimate). See [`king-analysis/REPORT.md`](king-analysis/REPORT.md) for the full analysis.

## License

The Cascade protocol in `cascade/` is [MIT](cascade/LICENSE). Other directories may contain third-party generator code fetched from public subnet submissions.
