"""The feed-targeting loop, as tooling.

This is the method king 11 documents in `_grid_flow` — *"fitted to the feeds our
king actually LOSES on in the duel receipt"* — turned into something repeatable.
It replaces "match the pool's marginal statistics", which the same generator's
`_bounded_counts` explicitly rejects: *"matching the marginal statistics was
never the point."*

Four steps, all CPU:

  feeds   receipt  -> which sources the king loses on, ranked by LEVERAGE
                     (how much round geomean is actually recoverable), not by
                     raw loss — a terrible feed with 2 windows is worth nothing.
  probe   pool     -> what those feeds physically ARE: persistence, stickiness,
                     dispersion, tails, dominant period, boundedness.
  match   generator-> which family already covers each feed profile, and how
                     badly the nearest one misses.
  plan             -> the three together: ranked, measured, and attributed to a
                     family to fix or a gap to fill.

Everything is scored through one `profile()` feature vector so a real feed and a
generated family are directly comparable. That comparability is the whole point;
without it "fit a family to a feed" is vibes.

    python loop.py plan --gen ../cand --pool ../../../tmp/cascade-analysis/pool2
"""

from __future__ import annotations

import argparse
import collections
import glob
import importlib.util
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

RECEIPT_URL = "https://s3.hippius.com/cascade-manifests/receipts/latest.json"
H = 64  # [training] horizon

# ── profile ──────────────────────────────────────────────────────────────────
# Scale-free where possible: two series describing the same process should
# profile alike regardless of units. Anything unit-bearing is normalised by the
# series' own scale, exactly as the round metric normalises each window.
FEATURES = (
    "lag1", "hold_frac", "is_int", "nonneg", "zero_frac", "log_cv2",
    "diff_kurt", "tail_frac", "seasonal_ac", "flat_h", "step_ratio", "bounded",
)


def profile(x: np.ndarray) -> np.ndarray | None:
    """Feature vector for one series. None if too short to characterise."""
    x = np.asarray(x, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size < 3 * H:
        return None
    d = np.diff(x)
    sd = float(np.std(d)) or 1e-12
    sx = float(np.std(x)) or 1e-12

    lag1 = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if sx > 1e-12 else 1.0
    hold = float(np.mean(d == 0.0))
    is_int = float(np.allclose(x, np.rint(x)))
    nonneg = float(x.min() >= 0.0)
    zero_frac = float(np.mean(x == 0.0))

    m = float(np.mean(x))
    cv2 = float(np.var(x) / (m * m)) if abs(m) > 1e-9 else np.nan
    log_cv2 = float(np.log10(cv2)) if np.isfinite(cv2) and cv2 > 0 else -3.0

    dz = d / sd
    # log10 — raw kurtosis spans 2 to 900+ across pool feeds and would
    # otherwise dominate every distance it appears in.
    k4 = float(np.mean(dz**4)) if sd > 1e-12 else 3.0
    diff_kurt = float(np.log10(max(k4, 1.0)))
    tail = float(np.mean(np.abs(dz) > 3.0))

    # dominant period via autocorrelation of the mean-removed series
    y = x - x.mean()
    n = min(y.size, 4096)
    ac = np.correlate(y[-n:], y[-n:], mode="full")[n - 1:]
    ac = ac / (ac[0] or 1e-12)
    lo, hi = 4, min(len(ac) - 1, 800)
    seasonal_ac = float(np.max(ac[lo:hi])) if hi > lo else 0.0

    flat_h = float(np.ptp(x[-H:]) == 0.0)
    step_ratio = float(np.median(np.abs(d)) / sd) if sd > 1e-12 else 0.0
    # reflecting boundary: mass piled at the observed extremes
    edge = float(np.mean((x <= np.quantile(x, 0.001)) | (x >= np.quantile(x, 0.999))))
    bounded = float(edge > 0.02)

    return np.array([lag1, hold, is_int, nonneg, zero_frac, log_cv2,
                     diff_kurt, tail, seasonal_ac, flat_h, step_ratio, bounded])


# Per-feature scale for the distance metric, so a kurtosis of 11 does not swamp
# a hold fraction of 0.84. Values are the spread each feature plausibly spans.
_SCALE = np.array([0.5, 0.4, 1.0, 1.0, 0.3, 2.0, 0.8, 0.05, 0.5, 1.0, 0.5, 1.0])


def dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(((a - b) / _SCALE) ** 2)))


def summarize(profiles: list[np.ndarray]) -> np.ndarray:
    return np.median(np.vstack(profiles), axis=0)


def fmt(p: np.ndarray) -> str:
    return "  ".join(f"{k}={v:.2f}" for k, v in zip(FEATURES, p))


# ── step 1: which feeds is the king losing on ────────────────────────────────
def load_receipt(path: str | None):
    if path and Path(path).is_file():
        return json.loads(Path(path).read_text())
    with urllib.request.urlopen(RECEIPT_URL, timeout=60) as r:      # noqa: S310
        return json.loads(r.read().decode())


def window_geomeans(scores):
    from cascade.eval.crps import wql_per_window
    q = np.array([s["qloss_per_q"] for s in scores], dtype=float)
    a = np.array([s["abs_target"] for s in scores], dtype=float)
    m = np.array([s["mase"] for s in scores], dtype=float)
    wql = wql_per_window(q, a)[0]
    return np.sqrt(np.maximum(wql, 1e-12) * np.maximum(m, 1e-12))


def cmd_feeds(args):
    r = load_receipt(args.receipt)
    king = next(e for e in r["entry_scores"] if e["role"] == "king")
    g = window_geomeans(king["scores"])
    overall = float(np.exp(np.log(g).mean()))
    med = float(np.median(g))
    by = collections.defaultdict(list)
    for i, s in enumerate(king["scores"]):
        by[s.get("source") or "?"].append(i)

    rows = []
    for src, idx in by.items():
        ix = np.array(idx)
        gm = float(np.exp(np.log(g[ix]).mean()))
        if gm <= med:
            continue
        # LEVERAGE: round-geomean improvement if this source dropped to median.
        lev = float(len(ix) * (np.log(gm) - np.log(med)) / len(g))
        rows.append(dict(source=src, loss=gm, n=len(ix), xover=gm / overall,
                         leverage=100 * lev))
    rows.sort(key=lambda d: -d["leverage"])
    print(f"round {r['epoch_start_block']}  king uid {r['verdict']['king_uid']}  "
          f"geomean {overall:.4f}  median window {med:.4f}  {len(g)} windows")
    print(f"\n{'leverage':>9} {'loss':>8} {'xover':>6} {'n':>4}  source")
    for d in rows[:args.top]:
        print(f"{d['leverage']:8.3f}% {d['loss']:8.4f} {d['xover']:6.2f} {d['n']:4d}  {d['source'][:52]}")
    cum = np.cumsum([d["leverage"] for d in rows])
    for k in (10, 20, 40, 80):
        if k <= len(cum):
            print(f"  cumulative top {k:3d}: {cum[k-1]:6.2f}%")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))
        print(f"\nwrote {args.out} ({len(rows)} sources above median)")
    return rows


# ── step 2: what those feeds physically are ──────────────────────────────────
def cmd_probe(args):
    targets = args.feeds
    if args.feeds_json:
        rows = json.loads(Path(args.feeds_json).read_text())
        targets = [d["source"] for d in rows[: args.top]]
    files = glob.glob(os.path.join(args.pool, "*.npy"))
    idx = collections.defaultdict(list)
    for f in files:
        base = os.path.basename(f).replace("tsforge__", "").rsplit(".", 1)[0]
        idx[base.split("__")[0]].append(f)

    out = {}
    print(f"{'feed':46} {'series':>7}  profile")
    for t in targets:
        hits = idx.get(t) or [f for k, v in idx.items() if t in k for f in v]
        profs = []
        for f in hits[: args.max_series]:
            try:
                p = profile(np.load(f, allow_pickle=False))
            except Exception:
                continue
            if p is not None:
                profs.append(p)
        if not profs:
            print(f"{t[:46]:46} {'--':>7}  (not in this snapshot)")
            continue
        s = summarize(profs)
        out[t] = s.tolist()
        print(f"{t[:46]:46} {len(profs):7d}  {fmt(s)}")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
        print(f"\nwrote {args.out}")
    return out


# ── step 3: which family covers each feed ────────────────────────────────────
def load_gen(gen_dir: str):
    gen_dir = str(Path(gen_dir).resolve())
    spec = importlib.util.spec_from_file_location("candgen", Path(gen_dir) / "generator.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m, gen_dir


def family_profiles(gen_dir: str, n: int, L: int, seed: int):
    """Profile every family the generator exposes, one batch each."""
    m, _ = load_gen(gen_dir)
    fams = getattr(m, "_FAMILIES", ())
    out = {}
    for name in fams:
        fn = getattr(m, f"_{name}", None)
        if fn is None:
            continue
        try:
            fn(np.random.default_rng(0), 4, 512)            # warm / feasibility
            block = fn(np.random.default_rng(seed), n, L)
        except Exception as e:                              # noqa: BLE001
            out[name] = ("error", str(e)[:60])
            continue
        profs = [p for p in (profile(row) for row in block) if p is not None]
        if profs:
            out[name] = ("ok", summarize(profs))
    return out


def cmd_match(args):
    feeds = json.loads(Path(args.profiles).read_text())
    fam = family_profiles(args.gen, args.n, args.L, args.seed)
    ok = {k: v[1] for k, v in fam.items() if v[0] == "ok"}
    bad = {k: v[1] for k, v in fam.items() if v[0] == "error"}
    print(f"{len(ok)} families profiled" + (f", {len(bad)} failed" if bad else ""))
    for k, e in list(bad.items())[:5]:
        print(f"   ! {k}: {e}")

    weights = {}
    cfg = Path(args.gen) / "config.json"
    if cfg.is_file():
        weights = json.loads(cfg.read_text()).get("family_weights", {})

    print(f"\n{'feed':40} {'nearest family':24} {'dist':>6} {'weight':>8}")
    gaps = []
    for feed, p in feeds.items():
        p = np.array(p)
        ranked = sorted(((dist(p, q), name) for name, q in ok.items()))
        d, name = ranked[0]
        w = weights.get(name, None)
        wtxt = "ABSENT" if w is None else (f"{w:.4f}" if w > 0 else "ZERO")
        flag = ""
        if w is not None and w == 0:
            flag = "  <-- implemented but OFF"
        elif d > args.gap:
            flag = "  <-- no family covers this"
        print(f"{feed[:40]:40} {name:24} {d:6.2f} {wtxt:>8}{flag}")
        gaps.append(dict(feed=feed, nearest=name, dist=d, weight=w,
                         runner_up=ranked[1][1] if len(ranked) > 1 else None))
    if args.out:
        Path(args.out).write_text(json.dumps(gaps, indent=1))
        print(f"\nwrote {args.out}")
    return gaps


# ── step 4: the whole loop ───────────────────────────────────────────────────
def cmd_plan(args):
    print("=" * 76 + "\n1. FEEDS the king loses on (ranked by recoverable geomean)\n" + "=" * 76)
    rows = cmd_feeds(argparse.Namespace(receipt=args.receipt, top=args.top,
                                        out="_feeds.json"))
    print("\n" + "=" * 76 + "\n2. PROBE those feeds in the pool snapshot\n" + "=" * 76)
    feeds = cmd_probe(argparse.Namespace(pool=args.pool, feeds=[], feeds_json="_feeds.json",
                                         top=args.top, max_series=args.max_series,
                                         out="_profiles.json"))
    if not feeds:
        print("no target feed matched this snapshot — is --pool the right block?")
        return
    print("\n" + "=" * 76 + "\n3. MATCH against the candidate's families\n" + "=" * 76)
    gaps = cmd_match(argparse.Namespace(gen=args.gen, profiles="_profiles.json",
                                        n=args.n, L=args.L, seed=args.seed,
                                        gap=args.gap, out="_gaps.json"))
    print("\n" + "=" * 76 + "\n4. ACTIONS\n" + "=" * 76)
    lev = {d["source"]: d["leverage"] for d in rows}
    off = [g for g in gaps if g["weight"] == 0]
    absent = [g for g in gaps if g["weight"] is None]
    far = [g for g in gaps if g["weight"] and g["dist"] > args.gap]
    thin = [g for g in gaps
            if g["weight"] and g["weight"] < args.thin and g["dist"] < args.gap
            and lev.get(g["feed"], 0) > 0.2]
    if thin:
        tot = sum(lev.get(g["feed"], 0) for g in thin)
        print(f"\nA2. UNDERWEIGHTED — family FITS but is nearly off ({tot:.2f}% leverage, config-only):")
        for g in sorted(thin, key=lambda g: -lev.get(g["feed"], 0)):
            print(f"     {g['nearest']:22} w={g['weight']:.4f} fits {g['feed'][:30]:30} "
                  f"dist {g['dist']:.2f}  ({lev.get(g['feed'],0):.3f}%)")
    if off:
        tot = sum(lev.get(g["feed"], 0) for g in off)
        print(f"\nA. TURN ON — family exists at weight 0 ({tot:.2f}% leverage, config-only):")
        for g in off:
            print(f"     {g['nearest']:24} covers {g['feed'][:34]:34} ({lev.get(g['feed'],0):.3f}%)")
    if far:
        tot = sum(lev.get(g["feed"], 0) for g in far)
        print(f"\nB. RETUNE / EXTEND — nearest family is weighted but a poor fit ({tot:.2f}%):")
        for g in sorted(far, key=lambda g: -lev.get(g["feed"], 0))[:8]:
            print(f"     {g['feed'][:34]:34} nearest {g['nearest']:20} dist {g['dist']:.2f}")
    if absent:
        print("\nC. MISSING — no family at all:")
        for g in absent:
            print(f"     {g['feed'][:40]}")
    print("\n   then: python ../ab.py --candidate <gen> --king <king> --pool-dir <pool> --seeds 4")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("feeds", help="rank the king's weak feeds from a receipt")
    f.add_argument("--receipt", default=None, help="local receipt json (default: fetch latest)")
    f.add_argument("--top", type=int, default=25)
    f.add_argument("--out", default=None)
    f.set_defaults(func=cmd_feeds)

    p = sub.add_parser("probe", help="measure those feeds in a pool snapshot")
    p.add_argument("--pool", required=True, help="extracted snapshot dir")
    p.add_argument("--feeds", nargs="*", default=[])
    p.add_argument("--feeds-json", default=None)
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--max-series", type=int, default=40)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_probe)

    m = sub.add_parser("match", help="which family covers each measured feed")
    m.add_argument("--gen", required=True)
    m.add_argument("--profiles", required=True)
    m.add_argument("--n", type=int, default=48)
    m.add_argument("--L", type=int, default=4096)
    m.add_argument("--seed", type=int, default=7)
    m.add_argument("--gap", type=float, default=1.0, help="distance above which a feed is uncovered")
    m.add_argument("--out", default=None)
    m.set_defaults(func=cmd_match)

    a = sub.add_parser("plan", help="run the whole loop")
    a.add_argument("--gen", required=True)
    a.add_argument("--pool", required=True)
    a.add_argument("--receipt", default=None)
    a.add_argument("--top", type=int, default=20)
    a.add_argument("--max-series", type=int, default=40)
    a.add_argument("--n", type=int, default=48)
    a.add_argument("--L", type=int, default=4096)
    a.add_argument("--seed", type=int, default=7)
    a.add_argument("--gap", type=float, default=1.0)
    a.add_argument("--thin", type=float, default=0.02,
                   help="weight below which a well-fitting family counts as underweighted")
    a.set_defaults(func=cmd_plan)

    args = ap.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
