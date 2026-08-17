"""Paired A/B: does this generator dethrone the king?

`cascade score` gives each generator its own number on its own seed. The round
does something stricter — it trains king and challenger under ONE shared
``RoundSeeds``, scores both on the SAME windows, and judges the difference with
a paired bootstrap. A one-sided LCB must clear the margin. This runs that.

Everything statistical is the repo's own code (``cascade.eval.koth`` /
``cascade.eval.scoring``), so the verdict here is computed by the same functions
the validator uses — including the per-window geomean rule (DEC-CA-0009).

    python ab.py --candidate gen --king ../kings-fetched/king10:garuda-labs-uid124 \
                 --pool-dir /tmp/cascade-analysis/pool2 --seeds 4 --train-hours 1.0 \
                 --device cuda

Needs the ``[train]`` extra and a GPU to be useful. ``--self-test`` exercises the
statistics path with synthetic scores and needs neither.

Reading the output
------------------
``lcb`` is the number that matters: the challenger takes the throne only if it
clears ``margin`` (0.02). ``point`` is the observed improvement — expect it to sit
well above the LCB. ``per-source`` shows whether the gain is broad or concentrated;
broad is what shrinks the bootstrap spread and turns a point estimate into a
cleared LCB.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pickle
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path


def _contract_and_seeds(cfg, hours: float, seed: int):
    from cascade.trainer.contract import RoundSeeds

    contract = cfg.screen_contract().for_hours(
        hours,
        guard_factor=cfg.round.heat_guard_factor,
        guard_floor_seconds=cfg.round.heat_guard_floor_seconds,
    )
    return contract, RoundSeeds.derive(seed, cfg.training)


def _score_key(repo, seed, contract, n_windows, pool_dir, num_samples) -> str:
    """Identity of a (generator, seed, budget, window-set) score run.

    The generator's own bytes are in the key, so editing your candidate always
    invalidates its cache while the king's — unchanged across your iterations —
    keeps hitting. That is what halves the GPU bill.
    """
    repo = Path(repo)
    h = hashlib.sha256()
    for f in sorted(repo.glob("*")):
        if f.is_file() and f.suffix in (".py", ".json", ".txt"):
            h.update(f.name.encode())
            h.update(f.read_bytes())
    for part in (seed, contract.train_tokens, contract.arch_preset, n_windows,
                 str(Path(pool_dir).resolve()), num_samples):
        h.update(str(part).encode())
    return h.hexdigest()[:24]


def train_and_score(repo, cfg, contract, seeds, windows, *, device, cache,
                    trainer_spec, cache_key=None, log=print):
    """Train ``repo``'s corpus under ``seeds`` and score the checkpoint on ``windows``.

    Returns the per-window scores in ``windows`` order, so two calls with the same
    ``windows`` are paired by construction — which is what the bootstrap requires.

    With ``cache_key`` the resulting scores are memoised on disk. The king is
    identical across every candidate you test, so on the second run onward its
    half of each paired seed is free.
    """
    from cascade.trainer.main import _load_trainer
    from cascade.trainer.stream import open_round_stream
    from cascade.validator.evaluator import evaluate_checkpoint

    repo = Path(repo)
    cached = Path(cache) / "scores" / f"{cache_key}.pkl" if cache_key else None
    if cached is not None and cached.is_file():
        with cached.open("rb") as fh:
            scores, meta = pickle.load(fh)                      # noqa: S301 — our own file
        log(f"    {repo.name}: cache hit ({len(scores)} windows, no GPU spent)")
        return scores, meta

    t0 = time.time()
    base_trainer = _load_trainer(trainer_spec)
    with tempfile.TemporaryDirectory(dir=cache, prefix=f"ab-{repo.name[:12]}-") as td:
        with open_round_stream(
            contract.corpus_mode, repo, seeds.generation_seed, cfg.generator,
            token_budget=contract.train_tokens, use_sandbox=False,
            blocked=cfg.static_guard.blocked,
        ) as rs:
            result = base_trainer.train(
                rs.series(), contract,
                training_seed=seeds.training_seed,
                token_budget=contract.train_tokens,
                out_dir=Path(td),
            )
            digest, n_series = rs.digest, rs.n_series
        t_train = time.time() - t0
        log(f"    {repo.name}: trained {n_series} series in {t_train/60:.1f} min"
            f" ({result.train_seconds:.0f}s reported), scoring {len(windows)} windows …")
        scores = evaluate_checkpoint(
            result.local_dir, windows, num_samples=cfg.eval.num_samples, device=device
        )
    meta = dict(corpus_digest=digest, n_series=n_series,
                train_seconds=result.train_seconds,
                wall_train_s=t_train, wall_total_s=time.time() - t0)
    log(f"    {repo.name}: done in {meta['wall_total_s']/60:.1f} min")
    if cached is not None:
        cached.parent.mkdir(parents=True, exist_ok=True)
        with cached.open("wb") as fh:
            pickle.dump((scores, meta), fh)
    return scores, meta


def preflight(args, cfg) -> int:
    """Check everything that can fail cheaply, before burning GPU-hours."""
    ok = True

    def chk(label, good, detail=""):
        nonlocal ok
        ok = ok and good
        print(f"  [{'OK ' if good else 'FAIL'}] {label}{'  ' + detail if detail else ''}")

    try:
        import torch
        chk("torch", True, torch.__version__)
        if args.device.startswith("cuda"):
            avail = torch.cuda.is_available()
            chk("cuda available", avail)
            if avail:
                p = torch.cuda.get_device_properties(0)
                vram = p.total_memory / 1e9
                chk("gpu", True, f"{p.name}  {vram:.1f} GB")
                chk("vram >= 6 GB", vram >= 6.0, f"{vram:.1f} GB")
    except ImportError:
        chk("torch", False, "pip install '.[train]'")
    try:
        import numba
        chk("numba", True, numba.__version__)
    except ImportError:
        chk("numba", False, "the current king's generator imports it")

    for name, d in (("candidate", args.candidate), ("king", args.king)):
        p = Path(d)
        chk(f"{name} dir", (p / "generator.py").is_file() and (p / "config.json").is_file(), str(p))

    pool = Path(args.pool_dir) if args.pool_dir else None
    n = len(list(pool.glob("*.npy"))) if pool and pool.is_dir() else 0
    chk("pool snapshot", n > 0, f"{n} series in {pool}")

    need = args.n_windows or min(cfg.round.heat_n_windows, cfg.eval.n_windows)
    chk("n_windows >= min_windows", need >= cfg.scoring.min_windows,
        f"{need} vs {cfg.scoring.min_windows} (below this the round is inconclusive)")
    if need < 2000:
        print("  [WARN] per-source breakdown needs ~2000 windows to be meaningful")

    free = shutil.disk_usage(".").free / 1e9
    chk("disk >= 10 GB", free >= 10.0, f"{free:.1f} GB free")
    hours = args.train_hours if args.train_hours is not None else cfg.round.heat_train_hours
    est = args.seeds * 2 * hours
    print(f"\n  estimated: {args.seeds} seeds x 2 roles x {hours}h = ~{est:.1f} GPU-h"
          f"  (~{est/2:.1f} after the king's scores cache)")
    return 0 if ok else 1


def per_source_breakdown(king, chal):
    """Relative improvement by pool source — the uniformity check.

    A gain concentrated in a few sources produces a wide bootstrap and a weak
    LCB even when the point estimate looks strong.
    """
    import numpy as np
    from cascade.eval.crps import wql_per_window

    def geo(rows):
        q = np.array([r.qloss_per_q for r in rows], dtype=float)
        a = np.array([r.abs_target for r in rows], dtype=float)
        m = np.array([r.mase for r in rows], dtype=float)
        wql = wql_per_window(q, a)[0]
        return np.sqrt(np.maximum(wql, 1e-12) * np.maximum(m, 1e-12))

    kg, cg = geo(king), geo(chal)
    by = collections.defaultdict(list)
    for i, r in enumerate(king):
        by[getattr(r, "source", None) or "?"].append(i)
    out = []
    for src, idx in by.items():
        if len(idx) < 8:
            continue
        k = float(np.exp(np.log(kg[idx]).mean()))
        c = float(np.exp(np.log(cg[idx]).mean()))
        out.append((100.0 * (k - c) / k, src, len(idx)))
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", default="gen")
    ap.add_argument("--king", default="../kings-fetched/king10:garuda-labs-uid124")
    ap.add_argument("--pool-dir", default=None, help="extracted pool snapshot (block-<N>.tar)")
    ap.add_argument("--chain-toml", default="../cascade/chain.toml")
    ap.add_argument("--seeds", type=int, default=4, help="paired runs; 1 cannot resolve 2%%")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--train-hours", type=float, default=None, help="default: heat budget")
    ap.add_argument("--n-windows", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache", default="./_ab_work")
    ap.add_argument("--trainer", default="cascade.trainer.toto2_trainer:Toto2Trainer")
    ap.add_argument("--json", default=None, help="write the full result here")
    ap.add_argument("--no-cache", action="store_true",
                    help="recompute even if cached scores exist")
    ap.add_argument("--preflight", action="store_true",
                    help="check env/GPU/pool/config and exit without training")
    ap.add_argument("--self-test", action="store_true",
                    help="exercise the statistics path on synthetic scores; no GPU/torch")
    args = ap.parse_args()

    from cascade.eval.koth import KothParams, evaluate_round
    from cascade.shared.config import load_chain_config

    cfg = load_chain_config(args.chain_toml)
    # Built from the live chain.toml so the verdict uses the same margin/alpha/B
    # the validators do — verified equal to [scoring] at 2026-08-13.
    s = cfg.scoring
    params = KothParams(
        win_margin_start=s.win_margin_start, win_margin_end=s.win_margin_end,
        margin_warmup_rounds=s.margin_warmup_rounds, min_windows=s.min_windows,
        min_clusters=s.min_clusters, bootstrap_B=s.bootstrap_B,
        bootstrap_alpha=s.bootstrap_alpha, dethrone_cp=s.dethrone_cp,
    )

    if args.preflight:
        return preflight(args, cfg)

    if args.self_test:
        return _self_test(params, evaluate_round)

    if not args.pool_dir:
        ap.error("--pool-dir is required (extract a snapshot tar from "
                 "Tensor-Link/cascade-eval-pool)")

    from cascade.miner.score import _load_pool_windows

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    hours = args.train_hours if args.train_hours is not None else cfg.round.heat_train_hours
    n_win = args.n_windows or min(cfg.round.heat_n_windows, cfg.eval.n_windows)

    rows = []
    for i in range(args.seeds):
        seed = args.seed0 + i
        contract, seeds = _contract_and_seeds(cfg, hours, seed)
        # ONE window set per seed, shared by both roles -> paired by construction.
        windows, pool_label = _load_pool_windows(
            cfg, pool_dir=args.pool_dir, pool_ref="", n_windows=n_win,
            seed=seed, cache_dir=cache,
        )
        print(f"[seed {seed}] ({i+1}/{args.seeds}) {len(windows)} windows from {pool_label}",
              flush=True)
        log = lambda m: print(m, flush=True)  # noqa: E731
        king_scores, king_meta = train_and_score(
            args.king, cfg, contract, seeds, windows,
            device=args.device, cache=cache, trainer_spec=args.trainer, log=log,
            cache_key=None if args.no_cache else _score_key(
                args.king, seed, contract, len(windows), args.pool_dir, cfg.eval.num_samples))
        chal_scores, chal_meta = train_and_score(
            args.candidate, cfg, contract, seeds, windows,
            device=args.device, cache=cache, trainer_spec=args.trainer, log=log,
            cache_key=None if args.no_cache else _score_key(
                args.candidate, seed, contract, len(windows), args.pool_dir,
                cfg.eval.num_samples))
        verdict = evaluate_round(king_scores, chal_scores, params, seed=seed)
        point = 100.0 * (verdict.king_geomean - verdict.chal_geomean) / verdict.king_geomean
        print(f"[seed {seed}] lcb {verdict.lcb:+.4f}  point {point:+.2f}%  "
              f"margin {verdict.margin:.3f}  win={verdict.challenger_wins_round}  "
              f"king {verdict.king_geomean:.5f} / chal {verdict.chal_geomean:.5f}", flush=True)
        rows.append(dict(seed=seed, lcb=verdict.lcb, point=point,
                         margin=verdict.margin, win=verdict.challenger_wins_round,
                         king_geomean=verdict.king_geomean, chal_geomean=verdict.chal_geomean,
                         n_windows=len(windows),
                         king_corpus=king_meta["corpus_digest"],
                         chal_corpus=chal_meta["corpus_digest"],
                         per_source=per_source_breakdown(king_scores, chal_scores)))
        if args.json:                       # write after EVERY seed — a pod that
            Path(args.json).write_text(json.dumps(rows, indent=1))   # dies keeps the rest

    lcbs = [r["lcb"] for r in rows]
    pts = [r["point"] for r in rows]
    print("\n" + "=" * 68)
    print(f"{len(rows)} paired seeds")
    print(f"  LCB    median {statistics.median(lcbs):+.4f}   "
          f"min {min(lcbs):+.4f}  max {max(lcbs):+.4f}   margin {rows[0]['margin']:.3f}")
    print(f"  point  median {statistics.median(pts):+.2f}%  "
          f"min {min(pts):+.2f}%  max {max(pts):+.2f}%")
    print(f"  rounds won: {sum(r['win'] for r in rows)}/{len(rows)}")
    if len(pts) > 1:
        sd = statistics.stdev(pts) / 100.0
        print(f"  seed-to-seed sigma {100*sd:.2f} pp -> "
              f"point needed for LCB>=margin: {100*(rows[0]['margin'] + 1.645*sd):.2f}%")
    ps = rows[-1]["per_source"]
    if ps:
        print("\n  weakest sources (challenger vs king, % better):")
        for v, s, n in ps[:5]:
            print(f"    {v:+7.2f}%  {s[:44]:44} n={n}")
        print("  strongest:")
        for v, s, n in ps[-3:]:
            print(f"    {v:+7.2f}%  {s[:44]:44} n={n}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))
        print(f"\nwrote {args.json}")
    return 0


def _self_test(params, evaluate_round) -> int:
    """Drive evaluate_round with synthetic paired scores — checks the wiring and
    shows what separation is needed to clear the margin."""
    import numpy as np

    from cascade.eval.scoring import WindowScore

    rng = np.random.default_rng(0)
    n = 1200
    print("self-test: synthetic paired scores through the real bootstrap\n")
    print(f"{'true edge':>10} {'lcb':>9} {'point':>8} {'clears margin':>14}")
    for edge in (0.0, 0.01, 0.02, 0.03, 0.05, 0.08):
        base = np.exp(rng.normal(0.0, 1.0, size=n))
        k, c = [], []
        for i in range(n):
            kk = float(base[i])
            cc = kk * (1.0 - edge) * float(np.exp(rng.normal(0, 0.15)))
            args_ = dict(series_id=f"w{i}", channel=0, abs_target=2.0,
                         source="s%d" % (i % 40))
            k.append(WindowScore(mase=kk, qloss_per_q=np.full(9, kk / 9), **args_))
            c.append(WindowScore(mase=cc, qloss_per_q=np.full(9, cc / 9), **args_))
        v = evaluate_round(k, c, params, seed=1)
        pt = 100.0 * (v.king_geomean - v.chal_geomean) / v.king_geomean
        print(f"{100*edge:9.1f}% {v.lcb:+9.4f} {pt:+7.2f}% {str(v.challenger_wins_round):>14}")
    print("\nwiring OK — evaluate_round/KothParams/WindowScore all resolve.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
