#!/usr/bin/env bash
# Bootstrap a rented GPU pod and run the paired A/B. Idempotent — safe to re-run
# after a disconnect; completed seeds are already on disk in ab_real.json.
set -euo pipefail

REPO="${REPO:-$HOME/cascade}"                     # the cascade checkout
WORK="${WORK:-$HOME/challenger}"                  # this directory, copied over
BLOCK="${BLOCK:-8834400}"                         # pool snapshot to score on
DATE="${DATE:-2026-08-13}"
SEEDS="${SEEDS:-4}"
HOURS="${HOURS:-1.0}"                             # heat fidelity; 3.0 = duel
KING="${KING:-$WORK/kings/king11:jenn11-uid81}"

echo "── 1. environment ─────────────────────────────────────────────"
cd "$REPO"
uv sync --frozen --all-extras                     # torch, hippius, chain, dev
uv pip install --python .venv/bin/python numba==0.66.0   # the king's generator imports it
PY="$REPO/.venv/bin/python"
$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA visible'; \
print('gpu:', torch.cuda.get_device_name(0))"

echo "── 2. eval pool (byte-exact, sha-verified) ────────────────────"
cd "$WORK"
if [ ! -d pool ]; then
  BASE="https://huggingface.co/datasets/Tensor-Link/cascade-eval-pool/resolve/main/snapshots/$DATE-block-$BLOCK"
  curl -sSL -o pool.tar "$BASE/block-$BLOCK.tar"
  WANT=$(curl -sSL "$BASE/POOL_SHA256"); GOT=$(sha256sum pool.tar | cut -d' ' -f1)
  [ "$WANT" = "$GOT" ] || { echo "POOL SHA MISMATCH: $GOT != $WANT"; exit 1; }
  mkdir -p pool && tar -xf pool.tar -C pool
fi
echo "pool: $(ls pool/*.npy | wc -l) series"

echo "── 3. preflight ───────────────────────────────────────────────"
$PY ab.py --preflight --candidate cand --king "$KING" --pool-dir pool \
  --seeds "$SEEDS" --n-windows 2000 --train-hours "$HOURS" --device cuda \
  --chain-toml "$REPO/chain.toml"

echo "── 4. confirm the king has not changed ────────────────────────"
curl -sS -o /tmp/latest.json https://s3.hippius.com/cascade-manifests/receipts/latest.json
$PY - <<'EOF'
import json
r = json.load(open("/tmp/latest.json"))
ref = r["manifest"]["entries"][0]["gen_ref"]
print("  live king:", ref)
print("  ^ if this is not the generator in --king, STOP and re-fork before spending GPU")
EOF

echo "── 5. paired A/B ──────────────────────────────────────────────"
nohup $PY ab.py --candidate cand --king "$KING" --pool-dir pool \
  --seeds "$SEEDS" --n-windows 2000 --train-hours "$HOURS" --device cuda \
  --chain-toml "$REPO/chain.toml" --json ab_real.json > ab_real.log 2>&1 &
echo "running as pid $! — tail -f $WORK/ab_real.log"
echo "results append to ab_real.json after EVERY seed, so a dropped pod keeps them"
