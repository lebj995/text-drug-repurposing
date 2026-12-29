# Uso (cartella ~/tesi, ambiente tesi):  python ANALISI_EPI.py 2>&1 | tee ~/tesi/analisi_epi.txt
import os, numpy as np, pandas as pd
from scipy.stats import rankdata
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
ROOT = os.path.expanduser("~/tesi/cv")
DOSES = {"25%": "V2p25", "50%": "V2", "75%": "V2p75"}
BASE = [dict(np.load(f"{ROOT}/fold{k}/out_lam2/lam2score_fold{k}.npz")) for k in range(5)]
E2 = [dict(np.load(f"{ROOT}/fold{k}/out_epi2/episcore2_E3_fold{k}.npz")) for k in range(5)]                  # seed 5-6: base e V2 (50%)
E3 = {v: [dict(np.load(f"{ROOT}/fold{k}/out_epi3/episcore3_E3_{v}_fold{k}.npz")) for k in range(5)] for v in ("V2p25", "V2p75")}
GRID = [float(x) for x in BASE[0]["grid"]]
for k in range(5):
    for key in ("drug", "dis", "grp"):
        assert np.array_equal(BASE[k][key], E2[k][key]), f"righe diverse fold {k} {key}"
        for v in E3: assert np.array_equal(BASE[k][key], E3[v][k][key]), f"righe diverse fold {k} {v} {key}"
cat = lambda L, key: np.concatenate([d[key] for d in L])
FOLD, DIS, TOT, GRP, DEG = cat(BASE, "fold"), cat(BASE, "dis"), cat(BASE, "tot"), cat(BASE, "grp"), cat(BASE, "deg")
print("righe:", len(DIS), "| malattie:", len(np.unique(DIS)), "| griglia lambda:", GRID)
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6))
band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side="right"), 0, 4)
GR = {"Low56": GRP == 0, "tot<=10": TOT <= 10, "High56": GRP == 1, "Tutte": np.ones(len(DIS), bool)}
for b in range(5): GR[f"B{b}"] = band == b
LOWD = ["Low56", "B0", "tot<=10"]; HIGHD = ["High56", "B3", "B4"]
# famiglie: nome -> funzione per leggere rr/pos/neg
FAMS = {"base": (E2, "E3base"), "V2": (E2, "E3V2"), "V2p25": (E3["V2p25"], "E3V2p25"), "V2p75": (E3["V2p75"], "E3V2p75")}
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
print("\n=== A. TABELLA sola rete (lambda 0), E3, seed 5-6: base e V2 con 25%, 50%, 75% di archi tolti ===")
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
DEFS = LOWD + HIGHD
ORDER = [("25%", "V2p25"), ("50%", "V2"), ("75%", "V2p75")]
for lam, tit in ((0.0, "sola rete (lambda 0)"), (0.1, "con kNN lambda 0,1"), (0.25, "con kNN lambda 0,25")):
    print(f"\n=== B. E3, {tit}: V2 con diversa percentuale di archi tolti - base (seed 5-6, IC 95%, descrittivo) ===")
    for metric in ("MRR", "AUROC"):
        if metric == "AUROC" and lam != 0.0: continue
        for g in DEFS:
            line = []
            for lab, v in ORDER:
                if metric == "MRR":
                    d = RR[(v, lam)] - RR[("base", lam)]; m = GR[g]; lo, hi = np.percentile(boot_mrr(d, m), [2.5, 97.5]); obs = d[m].mean()
                    nf = sum(d[m & (FOLD == k)].mean() > 0 for k in range(5))
                else:
                    (pa, na), (pb, nb) = (PO[(v, lam)], NE[(v, lam)]), (PO[("base", lam)], NE[("base", lam)]); m = GR[g]
                    obs = auroc(pa[m], na[m]) - auroc(pb[m], nb[m]); bs = []
                    for ix in picks:
                        sx = ix[m[ix]]; bs.append(auroc(pa[sx], na[sx]) - auroc(pb[sx], nb[sx]) if len(sx) > 10 else np.nan)
                    bs = np.array(bs); bs = bs[~np.isnan(bs)]; lo, hi = np.percentile(bs, [2.5, 97.5])
                    nf = sum((auroc(pa[m & (FOLD == k)], na[m & (FOLD == k)]) - auroc(pb[m & (FOLD == k)], nb[m & (FOLD == k)])) > 0 for k in range(5))
                line.append(f"{lab}: {obs:+.4f} [{lo:+.4f},{hi:+.4f}] {nf}/5")
            print(f"  [{metric:5s}] {g:8s} | " + " | ".join(line))
print("\n=== C. Andamento con la dose (MRR differenza da base, media; sola rete e lambda 0,25) ===")
for lam in (0.0, 0.25):
    for g in DEFS:
        vals = [float((RR[(v, lam)] - RR[("base", lam)])[GR[g]].mean()) for _, v in ORDER]
        print(f"  lambda {lam} {g:8s}  25% {vals[0]:+.4f} -> 50% {vals[1]:+.4f} -> 75% {vals[2]:+.4f}")
print("\nDescrittivo: 2 seed, IC per malattia senza il rumore di addestramento, nessuna correzione per confronti multipli.")
