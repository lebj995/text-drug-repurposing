"""Iperbolico (T3, U3) contro euclideo (E1, E3) sulle definizioni di Low, tra cui deg<=10.
Nessun training: legge cv/fold{k}/out/cvscore_fold{k}.npz (ensemble a 2 seed, sola rete 'gnn' e rete+kNN 'ens025').
Uso:  python iperbolico_deg10.py  [cartella_cv]   (default ~/tesi/cv)
"""
import sys
import numpy as np

import os
DATA_DIR = os.environ.get("DATA_DIR", os.path.expanduser("~/tesi"))
CV = sys.argv[1] if len(sys.argv) > 1 else DATA_DIR + "/cv"
MODELS = ["E1", "E3", "T3", "U3"]
SCORES = [("gnn", "sola rete"), ("ens025", "rete+kNN")]
NBOOT, SEED = 1000, 5001

# ---------- carico i 5 fold e impilo le righe ----------
parts = []
for k in range(5):
    d = np.load(f"{CV}/fold{k}/out/cvscore_fold{k}.npz")
    parts.append({n: d[n] for n in d.files})
keys = [n for n in parts[0] if all(n in p for p in parts)]
D = {n: np.concatenate([p[n] for p in parts]) for n in keys}
fold, dis, tot, deg = D["fold"], D["dis"], D["tot"], D["deg"]
N = len(fold)
print(f"righe impilate: {N}, malattie distinte: {np.unique(dis).size}, fold: {sorted(np.unique(fold).tolist())}")

# ---------- definizioni di gruppo ----------
# deg = grado strutturale come salvato (ogni collegamento conta due volte: deg<=10 = al massimo 5 collegamenti distinti)
q = np.quantile(np.log1p(deg), [0.2, 0.4, 0.6, 0.8])
b = np.digitize(np.log1p(deg), q)
DEFS = {
    "Tutte": np.ones(N, bool),
    "deg<=10 (principale)": deg <= 10,
    "deg<=4": deg <= 4,
    "B0 (quintile piu' povero)": b == 0,
    "Low56 (tot<=56)": tot <= 56,
    "tot<=10": tot <= 10,
    "High56 (tot>56)": tot > 56,
    "B4 (quintile piu' connesso)": b == 4,
}


def mrr(model, sc):
    return D[f"{model}_k2_{sc}_rr"].astype(float)


def auroc(model, sc):
    p, n = D[f"{model}_k2_{sc}_pos"].astype(float), D[f"{model}_k2_{sc}_neg"].astype(float)
    return (p > n).astype(float) + 0.5 * (p == n)


def boot_diff(x, mask):
    """x = differenza per riga. Bootstrap per malattia (multinomiale). Ritorna media, IC95, fold con diff>0 / fold presenti."""
    m = mask
    ds, inv = np.unique(dis[m], return_inverse=True)
    s = np.bincount(inv, weights=x[m], minlength=ds.size)
    c = np.bincount(inv, minlength=ds.size).astype(float)
    rng = np.random.default_rng(SEED)
    W = rng.multinomial(ds.size, np.full(ds.size, 1.0 / ds.size), size=NBOOT)
    est = (W @ s) / (W @ c)
    lo, hi = np.percentile(est, [2.5, 97.5])
    pos_f, tot_f = 0, 0
    for f in np.unique(fold[m]):
        mm = m & (fold == f)
        tot_f += 1
        pos_f += int(x[mm].mean() > 0)
    return x[m].mean(), lo, hi, pos_f, tot_f


print("\nMalattie / righe per definizione:")
for g, m in DEFS.items():
    print(f"  {g:30s} {np.unique(dis[m]).size:5d} malattie  {m.sum():6d} righe")

# ---------- valori assoluti ----------
for metric, fn in (("MRR", mrr), ("AUROC (K=1, stessi negativi)", auroc)):
    print(f"\n=== {metric}: assoluto, sola rete | rete+kNN ===")
    print(f"{'gruppo':30s}" + "".join(f"{m:>16s}" for m in MODELS))
    for g, m in DEFS.items():
        row = f"{g:30s}"
        for mod in MODELS:
            a, bb = fn(mod, "gnn")[m].mean(), fn(mod, "ens025")[m].mean()
            row += f"{a:8.3f}|{bb:6.3f}  "
        print(row)

# ---------- differenze con intervalli ----------
COMP = [("T3", "E3"), ("T3", "U3"), ("U3", "E3"), ("E3", "E1")]
for metric, fn in (("MRR", mrr), ("AUROC (K=1)", auroc)):
    for a, bm in COMP:
        print(f"\n--- {metric}: {a} - {bm}  [IC95 per malattia, fold con diff>0]   sola rete || rete+kNN ---")
        for g, m in DEFS.items():
            out = []
            for sc, _ in SCORES:
                x = fn(a, sc) - fn(bm, sc)
                mu, lo, hi, pf, tf = boot_diff(x, m)
                out.append((mu, lo, hi, pf, tf))
            s = "  ||  ".join(f"{mu:+.3f} [{lo:+.3f},{hi:+.3f}] {pf}/{tf}" for mu, lo, hi, pf, tf in out)
            ok = all(mu > 0 and lo > 0 and pf >= 4 for mu, lo, hi, pf, tf in out)
            print(f"  {g:30s} {s}   {'SODDISFATTA (regola)' if ok else ''}")

print("\nNota: le righe del test sono duplicate (19.690 righe per 9.845 coppie); le medie non cambiano. "
      "Gli intervalli misurano solo la variabilita' tra malattie, non il rumore di addestramento (0,012-0,021 su Low56).")
