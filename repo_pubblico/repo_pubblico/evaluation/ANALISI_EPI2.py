# Uso (cartella ~/tesi, ambiente tesi):  python ANALISI_EPI.py 2>&1 | tee ~/tesi/analisi_epi.txt
import os, numpy as np, pandas as pd
from scipy.stats import rankdata
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
ROOT = os.path.expanduser("~/tesi/cv")
VARS = ["V2", "V3", "V23"]; KINDS = ["E3", "E1"]
BASE = [dict(np.load(f"{ROOT}/fold{k}/out_lam2/lam2score_fold{k}.npz")) for k in range(5)]        # seed 3-4, episodi uniformi (per il confronto combinato)
OLD = {kd: [dict(np.load(f"{ROOT}/fold{k}/out_epi/episcore_{kd}_fold{k}.npz")) for k in range(5)] for kd in KINDS}   # seed 3-4, V2/V3
EPI = {kd: [dict(np.load(f"{ROOT}/fold{k}/out_epi2/episcore2_{kd}_fold{k}.npz")) for k in range(5)] for kd in KINDS}  # seed 5-6: base, V2, V3, V23
GRID = [float(x) for x in BASE[0]["grid"]]
for kd in KINDS:
    for k in range(5):
        for key in ("drug", "dis", "grp"):
            assert np.array_equal(BASE[k][key], EPI[kd][k][key]), f"righe diverse fold {k} {kd} {key}"
            assert np.array_equal(BASE[k][key], OLD[kd][k][key]), f"righe diverse (seed 3-4) fold {k} {kd} {key}"
        assert np.allclose(EPI[kd][k]["grid"], BASE[k]["grid"])
cat = lambda L, key: np.concatenate([d[key] for d in L])
FOLD, DIS, TOT, GRP, DEG = cat(BASE, "fold"), cat(BASE, "dis"), cat(BASE, "tot"), cat(BASE, "grp"), cat(BASE, "deg")
print("righe:", len(DIS), "| malattie:", len(np.unique(DIS)), "| griglia lambda:", GRID)
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6))
band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side="right"), 0, 4)
GR = {"Low56": GRP == 0, "tot<=10": TOT <= 10, "High56": GRP == 1, "Tutte": np.ones(len(DIS), bool)}
for b in range(5): GR[f"B{b}"] = band == b
LOWD = ["Low56", "B0", "tot<=10"]; HIGHD = ["High56", "B3", "B4"]
# famiglie: nome -> funzione per leggere rr/pos/neg
FAMS = {}
for kd in KINDS:
    for v in ["base"] + VARS: FAMS[f"{kd}{v}"] = (EPI[kd], f"{kd}{v}")                  # seed 5-6
    FAMS[f"{kd}base_s34"] = (BASE, kd)                                                  # seed 3-4
    for v in ("V2", "V3"): FAMS[f"{kd}{v}_s34"] = (OLD[kd], f"{kd}{v}")
RR = {(n, l): cat(L, f"{p}_l{l}_rr") for n, (L, p) in FAMS.items() for l in GRID}
PO = {(n, l): cat(L, f"{p}_l{l}_pos") for n, (L, p) in FAMS.items() for l in GRID}
NE = {(n, l): cat(L, f"{p}_l{l}_neg") for n, (L, p) in FAMS.items() for l in GRID}
def auroc(p, n_):
    r = rankdata(np.concatenate([p, n_])); n1, n0 = len(p), len(n_)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def series(metric, n, lam=0.0):
    return RR[(n, lam)] if metric == "MRR" else (PO[(n, lam)], NE[(n, lam)])
def val(metric, n, m, lam=0.0):
    s = series(metric, n, lam); return float(s[m].mean()) if metric == "MRR" else auroc(s[0][m], s[1][m])
print("\n=== A. TABELLA sola rete (lambda 0): seed 5-6 (colonne senza suffisso) e seed 3-4 (_s34) ===")
rows = []
for g, m in GR.items():
    for metric in ("MRR", "AUROC"):
        r = dict(def_=g, metrica=metric, righe=int(m.sum()))
        for n in FAMS: r[n] = val(metric, n, m)
        rows.append(r)
TAB = pd.DataFrame(rows); print(TAB.round(4).to_string(index=False)); TAB.to_csv(f"{ROOT}/epi_analysis_summary.csv", index=False)
# bootstrap per malattia (stesso schema di ANALISI_LAMBDA_CONFERMA)
rng = np.random.default_rng(2152)
uniq = np.unique(DIS); inv = np.searchsorted(uniq, DIS); ND = len(uniq)
NB = 1000; W = rng.multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)
def boot_mrr(d, m):
    Sx = np.bincount(inv[m], weights=d[m], minlength=ND); N = np.bincount(inv[m], minlength=ND).astype(float)
    den = W @ N; ok = den > 0; return (W @ Sx)[ok] / den[ok]
rows_of = [np.where(inv == i)[0] for i in range(ND)]
rngA = np.random.default_rng(2153)
picks = [np.concatenate([rows_of[int(i)] for i in rngA.choice(ND, ND, replace=True)]) for _ in range(300)]
LO, HI = 100 * 0.05 / 3 / 2, 100 * (1 - 0.05 / 3 / 2)     # 98,33% (Bonferroni su 3 varianti)
def diff(metric, A, B, g, prim=True):
    m = GR[g]
    if metric == "MRR":
        d = series(metric, A) - series(metric, B); obs = d[m].mean(); bs = boot_mrr(d, m)
        nf = sum(d[m & (FOLD == k)].mean() > 0 for k in range(5))
    else:
        (pa, na), (pb, nb) = series(metric, A), series(metric, B)
        obs = auroc(pa[m], na[m]) - auroc(pb[m], nb[m]); bs = []
        for ix in picks:
            s = ix[m[ix]]; bs.append(auroc(pa[s], na[s]) - auroc(pb[s], nb[s]) if len(s) > 10 else np.nan)
        bs = np.array(bs); bs = bs[~np.isnan(bs)]
        nf = sum((auroc(pa[m & (FOLD == k)], na[m & (FOLD == k)]) - auroc(pb[m & (FOLD == k)], nb[m & (FOLD == k)])) > 0 for k in range(5))
    lo, hi = np.percentile(bs, [LO, HI] if prim else [2.5, 97.5]); return obs, lo, hi, nf
RES = {}
DEFS = LOWD + HIGHD
print("\n=== B. REPLICA (seed 5-6, sola rete, IC 98,33%): variante - episodi uniformi, stesso modello ===")
for kd in KINDS:
    for v in VARS:
        print(f"\n--- {kd}: {v} - uniforme ---")
        for metric in ("MRR", "AUROC"):
            for g in DEFS:
                obs, lo, hi, nf = diff(metric, f"{kd}{v}", f"{kd}base", g)
                RES[(kd, v, metric, g)] = (obs, lo, hi, nf)
                print(f"  [{metric:5s}] {g:8s} (righe {int(GR[g].sum()):5d}) {obs:+.4f} [{lo:+.4f},{hi:+.4f}] fold>0: {nf}/5")
print("\n>>> RIASSUNTO REGOLA (E3; E1 e' il controllo)")
for kd in KINDS:
    for v in VARS:
        out = {}
        for metric in ("MRR", "AUROC"):
            c1 = RES[(kd, v, metric, "Low56")][1] > 0 and RES[(kd, v, metric, "B0")][1] > 0
            c2 = RES[(kd, v, metric, "Low56")][3] >= 4
            out[metric] = c1 and c2
        cost = RES[(kd, v, "MRR", "High56")][0] < -0.03
        lab = ("RIPRODOTTA su entrambe le metriche" if out["MRR"] and out["AUROC"] else "riprodotta solo su MRR" if out["MRR"] else "riprodotta solo su AUROC" if out["AUROC"] else "NON riprodotta")
        print(f"  {kd} {v}: {lab} | " + ("con costo sulle High (MRR High56 < -0,03)" if cost else "High56 MRR non peggiorata oltre -0,03"))
print("\n=== C. V23 contro V2 e contro V3 (aggiunge qualcosa?), seed 5-6, IC 95% ===")
for kd in KINDS:
    for other in ("V2", "V3"):
        for metric in ("MRR", "AUROC"):
            for g in DEFS:
                obs, lo, hi, nf = diff(metric, f"{kd}V23", f"{kd}{other}", g, prim=False)
                print(f"  {kd} V23 - {other} [{metric:5s}] {g:8s} {obs:+.4f} [{lo:+.4f},{hi:+.4f}] fold>0: {nf}/5")
print("\n=== D. Guadagno E3 - guadagno E1 (la variante aiuta di piu' con il testo?), MRR sola rete, IC 95% ===")
for v in VARS:
    for g in DEFS:
        d = (RR[(f"E3{v}", 0.0)] - RR[("E3base", 0.0)]) - (RR[(f"E1{v}", 0.0)] - RR[("E1base", 0.0)]); m = GR[g]
        lo, hi = np.percentile(boot_mrr(d, m), [2.5, 97.5])
        print(f"  {v} {g:8s} {d[m].mean():+.4f} [{lo:+.4f},{hi:+.4f}]")
print("\n=== E. Con kNN fisso (lambda 0,1 e 0,25), E3 variante - E3 uniforme, MRR, seed 5-6, IC 95% ===")
for lam in (0.1, 0.25):
    for v in VARS:
        for g in DEFS:
            d = RR[(f"E3{v}", lam)] - RR[("E3base", lam)]; m = GR[g]
            lo, hi = np.percentile(boot_mrr(d, m), [2.5, 97.5])
            print(f"  lambda {lam} {v} {g:8s} {d[m].mean():+.4f} [{lo:+.4f},{hi:+.4f}]")
print("\n=== F. COMBINATO seed 3-4 + 5-6 (descrittivo): media per riga delle due differenze, MRR sola rete, E3, IC 95% ===")
for v in ("V2", "V3"):
    for kd in KINDS:
        for g in DEFS:
            d = 0.5 * ((RR[(f"{kd}{v}", 0.0)] - RR[(f"{kd}base", 0.0)]) + (RR[(f"{kd}{v}_s34", 0.0)] - RR[(f"{kd}base_s34", 0.0)])); m = GR[g]
            lo, hi = np.percentile(boot_mrr(d, m), [2.5, 97.5])
            nf = sum(d[m & (FOLD == k)].mean() > 0 for k in range(5))
            print(f"  {kd} {v} {g:8s} {d[m].mean():+.4f} [{lo:+.4f},{hi:+.4f}] fold>0: {nf}/5")
print("\nI numeri sono riportati per intero; le etichette 'riprodotta' seguono il criterio e non vincolano la scelta di cosa presentare.")
