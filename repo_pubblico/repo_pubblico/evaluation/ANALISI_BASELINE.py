# ANALISI_BASELINE.py -- baseline classiche (DISTMULT, TRANSE, RGCN) contro E1 ed E3, seed 5-6, 5 fold. Solo CPU, descrittiva: non sceglie niente.
# Uso (cartella ~/tesi, ambiente tesi):  python ANALISI_BASELINE.py 2>&1 | tee ~/tesi/analisi_baseline.txt
import os, numpy as np
ROOT = os.path.expanduser("~/tesi/cv"); NB = 1000
def load(d, pat):
    L = []
    for k in range(5):
        p = f"{ROOT}/fold{k}/{d}/" + pat.format(k=k)
        if not os.path.exists(p): return None
        L.append(dict(np.load(p)))
    return L
SRC = {}
for K in ("E1", "E3"): SRC[K] = (load("out_epi2", f"episcore2_{K}_fold{{k}}.npz"), f"{K}base")
for K in ("DISTMULT", "TRANSE", "RGCN"): SRC[K] = (load("out_base", f"basescore_{K}_base_fold{{k}}.npz"), f"{K}base")
SRC = {n: v for n, v in SRC.items() if v[0]}
assert "E1" in SRC, "manca E1 (out_epi2)"
R0 = SRC["E1"][0]
for n, (L, _) in SRC.items():
    for k in range(5):
        for key in ("drug", "dis", "grp"): assert np.array_equal(R0[k][key], L[k][key]), f"righe non allineate: {n} fold {k}"
cat = lambda L, key: np.concatenate([d[key] for d in L])
FOLD, DIS, GRP, DEG = [cat(R0, x) for x in ("fold", "dis", "grp", "deg")]
DEFS = {"Low56": GRP == 0, "deg<=10": DEG <= 10, "deg<=4": DEG <= 4, "High56": GRP == 1, "Tutte": np.ones(len(DIS), bool)}
def rr(n, lam): return cat(SRC[n][0], f"{SRC[n][1]}_l{lam}_rr")
rng = np.random.default_rng(0)
def boot(diff, mask):
    d, f, di = diff[mask], FOLD[mask], DIS[mask]
    u, inv = np.unique(di, return_inverse=True)
    s = np.bincount(inv, weights=d); c = np.bincount(inv)
    out = []
    for _ in range(NB):
        ix = rng.integers(0, len(u), len(u)); out.append(s[ix].sum() / c[ix].sum())
    lo, hi = np.percentile(out, [2.5, 97.5])
    fc = sum(float(d[f == k].mean()) > 0 for k in range(5) if (f == k).any())
    return float(d.mean()), lo, hi, fc
print("MRR (righe impilate dei 5 fold, seed 5-6); ensemble di 2 seed")
for lam in ("0.0", "0.25"):
    print(f"\n== lambda {lam} ==")
    print("modello".ljust(10) + "".join(k.rjust(10) for k in DEFS))
    for n in SRC:
        x = rr(n, lam); print(n.ljust(10) + "".join(f"{x[m].mean():10.4f}" for m in DEFS.values()))
print("\nDifferenza E1 - baseline (MRR, sola rete lambda 0), IC 95% per malattia (descrittivo), fold con differenza > 0")
for n in SRC:
    if n in ("E1",): continue
    for lam in ("0.0",):
        diff = rr("E1", lam) - rr(n, lam)
        for dn, m in DEFS.items():
            d, lo, hi, fc = boot(diff, m)
            print(f"  E1 - {n:9s} {dn:8s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]  {fc}/5")
