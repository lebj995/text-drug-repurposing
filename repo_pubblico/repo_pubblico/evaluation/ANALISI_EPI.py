# Uso (cartella ~/tesi, ambiente tesi):  python ANALISI_EPI.py 2>&1 | tee ~/tesi/analisi_epi.txt
import os, numpy as np, pandas as pd
from scipy.stats import rankdata
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
ROOT = os.path.expanduser("~/tesi/cv")
VARS = ["V1", "V2", "V3"]; KINDS = ["E3", "E1"]
BASE = [dict(np.load(f"{ROOT}/fold{k}/out_lam2/lam2score_fold{k}.npz")) for k in range(5)]     # episodi uniformi, seed 3-4
EPI = {kd: [dict(np.load(f"{ROOT}/fold{k}/out_epi/episcore_{kd}_fold{k}.npz")) for k in range(5)] for kd in KINDS}
GRID = [float(x) for x in BASE[0]["grid"]]
for kd in KINDS:
    for k in range(5):
        for key in ("drug", "dis", "grp"):
            assert np.array_equal(BASE[k][key], EPI[kd][k][key]), f"righe diverse fold {k} {kd} {key}"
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
    FAMS[f"{kd}base"] = (BASE, kd)                 # chiavi lam2score: "E3_l0.0_rr"
    for v in VARS: FAMS[f"{kd}{v}"] = (EPI[kd], f"{kd}{v}")   # chiavi episcore: "E3V1_l0.0_rr"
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
print("\n=== A. TABELLA sola rete (lambda 0), seed 3-4 ===")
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
print("\n=== B. REGOLA (sola rete, IC 98,33%): variante - episodi uniformi, stesso modello ===")
for kd in KINDS:
    for v in VARS:
        print(f"\n--- {kd}: {v} - uniforme ---")
        for metric in ("MRR", "AUROC"):
            for g in LOWD + HIGHD:
                obs, lo, hi, nf = diff(metric, f"{kd}{v}", f"{kd}base", g)
                RES[(kd, v, metric, g)] = (obs, lo, hi, nf)
                print(f"  [{metric:5s}] {g:8s} (righe {int(GR[g].sum()):5d}) {obs:+.4f} [{lo:+.4f},{hi:+.4f}] fold>0: {nf}/5")
print("\n>>> RIASSUNTO REGOLA (su E3; E1 e' il controllo)")
for kd in KINDS:
    for v in VARS:
        out = []
        for metric in ("MRR", "AUROC"):
            c1 = RES[(kd, v, metric, "Low56")][1] > 0 and RES[(kd, v, metric, "B0")][1] > 0
            c2 = RES[(kd, v, metric, "Low56")][3] >= 4
            hi_cost = RES[(kd, v, metric, "High56")][0] < -0.03 if metric == "MRR" else False
            out.append((c1 and c2, hi_cost))
        mrr_ok, mrr_cost = out[0]; au_ok, au_cost = out[1]
        lab = ("CONFERMATA su entrambe le metriche" if mrr_ok and au_ok else "confermata solo su MRR" if mrr_ok else "confermata solo su AUROC" if au_ok else "NON confermata")
        lab += " | " + ("con costo sulle High (MRR)" if mrr_cost else "High56 MRR non peggiorata oltre -0,03")
        print(f"  {kd} {v}: {lab}")
print("(criterio: IC inferiore > 0 su Low56 E B0, >=4/5 fold su Low56; soglia High56 -0,03 su MRR (come da protocollo; per AUROC nessuna soglia)))")
print("\n=== C. Descrittivo: guadagno E3 - guadagno E1 (la variante aiuta di piu' con il testo?) IC 95% ===")
for v in VARS:
    for g in LOWD + HIGHD:
        d = (RR[(f"E3{v}", 0.0)] - RR[("E3base", 0.0)]) - (RR[(f"E1{v}", 0.0)] - RR[("E1base", 0.0)]); m = GR[g]
        bs = boot_mrr(d, m); lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  {v} {g:8s} MRR {d[m].mean():+.4f} [{lo:+.4f},{hi:+.4f}]")
print("\n=== D. Descrittivo: con kNN (lambda 0,1 e 0,25 fissi), E3 variante - E3 uniforme, IC 95% ===")
for lam in (0.1, 0.25):
    for v in VARS:
        for g in LOWD + HIGHD:
            d = RR[(f"E3{v}", lam)] - RR[("E3base", lam)]; m = GR[g]
            bs = boot_mrr(d, m); lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"  lambda {lam} {v} {g:8s} MRR {d[m].mean():+.4f} [{lo:+.4f},{hi:+.4f}]")
print("\nLettura prefissata: si riportano TUTTE e tre le varianti; la conclusione si scrive solo per cio' che e' confermato su ENTRAMBE le metriche.")
