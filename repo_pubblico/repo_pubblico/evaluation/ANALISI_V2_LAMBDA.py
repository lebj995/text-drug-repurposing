# Uso (cartella ~/tesi, ambiente tesi):  python ANALISI_V2_LAMBDA.py 2>&1 | tee ~/tesi/analisi_v2_lambda.txt
import os, numpy as np, pandas as pd
from scipy.stats import rankdata
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
ROOT = os.path.expanduser("~/tesi/cv")
B34 = [dict(np.load(f"{ROOT}/fold{k}/out_lam2/lam2score_fold{k}.npz")) for k in range(5)]
O34 = [dict(np.load(f"{ROOT}/fold{k}/out_epi/episcore_E3_fold{k}.npz")) for k in range(5)]
E56 = [dict(np.load(f"{ROOT}/fold{k}/out_epi2/episcore2_E3_fold{k}.npz")) for k in range(5)]
GRID = [float(x) for x in B34[0]["grid"]]
cat = lambda L, key: np.concatenate([d[key] for d in L])
FOLD, DIS, TOT, GRP, DEG = cat(B34, "fold"), cat(B34, "dis"), cat(B34, "tot"), cat(B34, "grp"), cat(B34, "deg")
for k in range(5):
    assert np.array_equal(B34[k]["dis"], E56[k]["dis"]) and np.array_equal(B34[k]["dis"], O34[k]["dis"])
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6))
band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side="right"), 0, 4)
GR = {"Low56": GRP == 0, "B0": band == 0, "tot<=10": TOT <= 10, "High56": GRP == 1, "B3": band == 3, "B4": band == 4}
LOWD, HIGHD = ["Low56", "B0", "tot<=10"], ["High56", "B3", "B4"]
# blocchi: nome -> {variante: (lista npz, prefisso chiave)}
BLOCKS = {
    "seed 5-6": {"base": (E56, "E3base"), "V2": (E56, "E3V2"), "V3": (E56, "E3V3"), "V23": (E56, "E3V23")},
    "seed 3-4": {"base": (B34, "E3"), "V2": (O34, "E3V2"), "V3": (O34, "E3V3")},
}
def auroc(p, n_):
    r = rankdata(np.concatenate([p, n_])); n1, n0 = len(p), len(n_)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
rng = np.random.default_rng(3012)
uniq = np.unique(DIS); inv = np.searchsorted(uniq, DIS); ND = len(uniq)
W = rng.multinomial(ND, np.ones(ND) / ND, size=1000).astype(float)
def boot_mrr(d, m):
    Sx = np.bincount(inv[m], weights=d[m], minlength=ND); N = np.bincount(inv[m], minlength=ND).astype(float)
    den = W @ N; ok = den > 0; return (W @ Sx)[ok] / den[ok]
rows_of = [np.where(inv == i)[0] for i in range(ND)]
rngA = np.random.default_rng(3013)
picks = [np.concatenate([rows_of[int(i)] for i in rngA.choice(ND, ND, replace=True)]) for _ in range(300)]
def build(block):
    RR, PO, NE = {}, {}, {}
    for v, (L, p) in BLOCKS[block].items():
        for l in GRID:
            RR[(v, l)] = cat(L, f"{p}_l{l}_rr"); PO[(v, l)] = cat(L, f"{p}_l{l}_pos"); NE[(v, l)] = cat(L, f"{p}_l{l}_neg")
    return RR, PO, NE
def run(block):
    RR, PO, NE = build(block); variants = list(BLOCKS[block])
    def obj(metric, v, l, rows):
        if metric == "MRR": return 0.5 * (RR[(v, l)][rows & GR["Low56"]].mean() + RR[(v, l)][rows & GR["High56"]].mean())
        return 0.5 * sum(auroc(PO[(v, l)][rows & GR[g]], NE[(v, l)][rows & GR[g]]) for g in ("Low56", "High56"))
    CH = {m: {v: [max(GRID, key=lambda l: (round(obj(m, v, l, FOLD != k), 10), -l)) for k in range(5)] for v in variants} for m in ("MRR", "AUROC")}
    print(f"\n######## BLOCCO {block} ########")
    print("lambda scelto per fold (selezione annidata sugli altri 4 fold):")
    for m in ("MRR", "AUROC"):
        for v in variants: print(f"  {m:5s} {v:5s}: {CH[m][v]}")
    def series(metric, v, kind):
        lam = np.empty(len(DIS))
        for k in range(5): lam[FOLD == k] = {"N": 0.0, "F": 0.25}.get(kind, CH[metric][v][k] if kind == "G" else 0.0)
        if metric == "MRR":
            out = np.empty(len(DIS))
            for l in GRID: out[lam == l] = RR[(v, l)][lam == l]
            return out
        p, n_ = np.empty(len(DIS)), np.empty(len(DIS))
        for l in GRID: p[lam == l] = PO[(v, l)][lam == l]; n_[lam == l] = NE[(v, l)][lam == l]
        return p, n_
    S = {(m, v, t): series(m, v, t) for m in ("MRR", "AUROC") for v in variants for t in ("N", "F", "G")}
    def val(metric, v, t, m):
        s = S[(metric, v, t)]; return float(s[m].mean()) if metric == "MRR" else auroc(s[0][m], s[1][m])
    print("\nTABELLA (N = sola rete, F = lambda 0,25, G = lambda annidato)")
    rows = []
    for g in LOWD + HIGHD:
        for metric in ("MRR", "AUROC"):
            r = dict(def_=g, metrica=metric)
            for v in variants:
                for t in ("N", "F", "G"): r[f"{v}_{t}"] = val(metric, v, t, GR[g])
            rows.append(r)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    def diff(metric, A, B, g):
        m = GR[g]
        if metric == "MRR":
            d = S[(metric,) + A] - S[(metric,) + B]; obs = d[m].mean(); bs = boot_mrr(d, m)
            nf = sum(d[m & (FOLD == k)].mean() > 0 for k in range(5))
        else:
            (pa, na), (pb, nb) = S[(metric,) + A], S[(metric,) + B]
            obs = auroc(pa[m], na[m]) - auroc(pb[m], nb[m]); bs = []
            for ix in picks:
                s = ix[m[ix]]; bs.append(auroc(pa[s], na[s]) - auroc(pb[s], nb[s]) if len(s) > 10 else np.nan)
            bs = np.array(bs); bs = bs[~np.isnan(bs)]
            nf = sum((auroc(pa[m & (FOLD == k)], na[m & (FOLD == k)]) - auroc(pb[m & (FOLD == k)], nb[m & (FOLD == k)])) > 0 for k in range(5))
        lo, hi = np.percentile(bs, [2.5, 97.5]); return obs, lo, hi, nf
    for v in variants:
        if v == "base": continue
        print(f"\n--- [{block}] {v} con lambda annidato - base con lambda annidato (IC 95%, descrittivo) ---")
        for metric in ("MRR", "AUROC"):
            for g in LOWD + HIGHD:
                o, lo, hi, nf = diff(metric, (v, "G"), ("base", "G"), g)
                print(f"  [{metric:5s}] {g:8s} {o:+.4f} [{lo:+.4f},{hi:+.4f}] fold>0: {nf}/5")
        print(f"--- [{block}] {v} lambda 0,25 fisso - base lambda annidato (il confronto 'metodo nuovo contro metodo attuale') ---")
        for metric in ("MRR", "AUROC"):
            for g in LOWD + HIGHD:
                o, lo, hi, nf = diff(metric, (v, "F"), ("base", "G"), g)
                print(f"  [{metric:5s}] {g:8s} {o:+.4f} [{lo:+.4f},{hi:+.4f}] fold>0: {nf}/5")
for b in BLOCKS: run(b)
print("\nSelezione di lambda su MRR/AUROC solo sugli altri fold; IC non corretti per confronti multipli; 2 seed per blocco; il bootstrap per malattia non include il rumore di addestramento.")
