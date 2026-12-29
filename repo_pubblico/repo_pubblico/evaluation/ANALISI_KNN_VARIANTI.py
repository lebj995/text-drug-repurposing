# Analisi delle varianti del kNN (CPU). Uso: python ANALISI_KNN_VARIANTI.py   (legge ~/tesi/knn_varianti_results.pkl)
# Regola scritta prima: lambda* su validazione (media Low/High, griglia std), variante vincente = migliore media di validazione su tutti i 20 run,
# confronto appaiato sul test contro "max". Le altre varianti sono esplorative.
import os, pickle, numpy as np
from scipy import stats
R = pickle.load(open(os.path.expanduser("~/tesi/knn_varianti_results.pkl"), "rb"))
seeds = sorted({s for (_, s) in R}); kinds = ("E1", "E3")
VARS = list(R[("E1", seeds[0])]["var"].keys())
STD = [0.1, 0.25, 0.5, 1.0, 2.0]; EXT = [0.025, 0.05] + STD
def pick(d, grid):
    best, bl = -1, None
    for l in sorted(grid):
        sc = 0.5 * sum(d["val"][l])
        if sc > best + 1e-12: best, bl = sc, l
    return bl, best
def table(grid):
    T = {}
    for k in kinds:
        for v in VARS:
            rows = []
            for s in seeds:
                d = R[(k, s)]["var"][v]; l, vs = pick(d, grid)
                rows.append((vs, d["test"][l][0], d["test"][l][1], l))
            T[(k, v)] = np.array(rows)
    return T
def paired(a, b, nome):
    d = a - b; n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(0.975, n - 1)
    p = stats.ttest_1samp(d, 0).pvalue
    try: pw = stats.wilcoxon(d).pvalue
    except Exception: pw = float("nan")
    print(f"  {nome:<46} {m:+.4f}  IC95% [{m-t*se:+.4f}, {m+t*se:+.4f}]  p={p:.3f} (W {pw:.3f})  seed positivi {int((d>0).sum())}/{n}")
for nome, grid in (("GRIGLIA STANDARD {0,1..2}", STD), ("GRIGLIA ESTESA {0,025..2} (esplorativa)", EXT)):
    T = table(grid)
    print("\n" + "=" * 100 + f"\n{nome}\n" + "=" * 100)
    print("variante   |   media VAL (E1, E3) |  E1: Low  High   | E3: Low  High   | lambda* piu' frequente (E1/E3)")
    for v in VARS:
        e1, e3 = T[("E1", v)], T[("E3", v)]
        f = lambda x: max(set(x.tolist()), key=x.tolist().count)
        print(f"{v:>10} | {e1[:,0].mean():.4f} {e3[:,0].mean():.4f}   | {e1[:,1].mean():.4f} {e1[:,2].mean():.4f} | {e3[:,1].mean():.4f} {e3[:,2].mean():.4f} | {f(e1[:,3]):g}/{f(e3[:,3]):g}")
    best = max(VARS, key=lambda v: 0.5 * (T[("E1", v)][:, 0].mean() + T[("E3", v)][:, 0].mean()))
    print(f"\nVariante con la migliore media di VALIDAZIONE (E1+E3): {best}")
    print("--- differenze appaiate sul TEST, variante vincente - max ---")
    for k in kinds:
        for gi, g in ((1, "Low"), (2, "High")):
            paired(T[(k, best)][:, gi], T[(k, "max")][:, gi], f"{k} {g}: {best} - max")
    print("--- E3 - E1 con la variante vincente ---")
    for gi, g in ((1, "Low"), (2, "High")):
        paired(T[("E3", best)][:, gi], T[("E1", best)][:, gi], f"{g}: E3 - E1 ({best})")
    print("--- (esplorativo) tutte le varianti - max, solo E3 Low / High ---")
    for v in VARS:
        if v == "max": continue
        paired(T[("E3", v)][:, 1], T[("E3", "max")][:, 1], f"E3 Low {v} - max"); paired(T[("E3", v)][:, 2], T[("E3", "max")][:, 2], f"E3 High {v} - max")
print("\n=== qualita' del solo kNN (test, media sui seed, nessun lambda) ===")
for v in VARS:
    x = np.array([R[("E3", s)]["var"][v]["test_solo"] for s in seeds]).mean(0); y = np.array([R[("E1", s)]["var"][v]["test_solo"] for s in seeds]).mean(0)
    print(f"  {v:>10}  E1 Low {y[0]:.4f} High {y[1]:.4f} | E3 Low {x[0]:.4f} High {x[1]:.4f}")
