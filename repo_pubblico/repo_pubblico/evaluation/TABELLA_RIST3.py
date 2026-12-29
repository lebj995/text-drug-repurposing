# TABELLA_RIST3.py -- tabella di TESTO della lista ristretta, nel formato del capitolo 5. Solo CPU.
# Uso (cartella ~/tesi, ambiente tesi):  python TABELLA_RIST3.py 2>&1 | tee ~/tesi/tabella_rist3.txt
#
# Gruppi invariati (come TABELLE_CAP5.py): Low = grado STRUTTURALE <= 10 archi orientati (<= 5 collegamenti),
# High = il resto. Sensibilita': deg<=4 e la fascia B0. Intervalli: 95% bootstrap PER MALATTIA, 1.000 rip.
# per MRR e H@10, 200 per AUROC; coerenza = numero di fold (su 5) con differenza > 0.
import os, numpy as np, pandas as pd
from scipy.stats import rankdata

ROOT = os.path.expanduser(os.environ.get("TESI_CV", "~/tesi/cv"))
OUT = os.path.expanduser(os.environ.get("TESI_OUT", "~/tesi"))
NB, NBA = 1000, 200
BLOCCHI = ("S01", "S34", "S56")
LAMS = ("0.0", "0.25")


def loadnpz(dirn, pat):
    L = []
    for k in range(5):
        p = f"{ROOT}/fold{k}/{dirn}/" + pat.format(k=k)
        if not os.path.exists(p): return None
        L.append(dict(np.load(p)))
    return L


cat = lambda L, key: np.concatenate([d[key] for d in L])

RIST = {}
for b in BLOCCHI:
    L = loadnpz(f"out_rist3_{b}", f"rist3score_{b}_fold{{k}}.npz")
    if L is not None: RIST[b] = L
if not RIST: raise SystemExit("mancano i file out_rist3_*: eseguire prima lancia_rist3.py")

R0 = RIST[sorted(RIST)[0]]
FOLD, DIS, GRP, DEG = [cat(R0, x) for x in ("fold", "dis", "grp", "deg")]
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6))
band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side="right"), 0, 4)
LOW, HIGH = "Low<=5conn", "High>5conn"
DEFS = {LOW: DEG <= 10, HIGH: DEG > 10, "Tutte": np.ones(len(DIS), bool),
        "deg<=4": DEG <= 4, "B0": band == 0}
PRIN = (LOW, HIGH, "Tutte")
SENS = ("deg<=4", "B0")

uniq = np.unique(DIS); inv = np.searchsorted(uniq, DIS); ND = len(uniq)
rng = np.random.default_rng(5001)
W = rng.multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)
rows_of = [np.where(inv == i)[0] for i in range(ND)]
PICK = [np.concatenate([rows_of[int(i)] for i in rng.integers(0, ND, ND)]) for _ in range(NBA)]


def boot_mean(d, m):
    S = np.bincount(inv[m], weights=d[m], minlength=ND)
    N = np.bincount(inv[m], minlength=ND).astype(float)
    den = W @ N; ok = den > 0
    return (W @ S)[ok] / den[ok]


def auroc(p, n_):
    r = rankdata(np.concatenate([p, n_])); a, b = len(p), len(n_)
    return float((r[:a].sum() - a * (a + 1) / 2) / (a * b))


def paired(d, m):
    obs = d[m].mean()
    lo, hi = np.percentile(boot_mean(d, m), [2.5, 97.5])
    nf = sum(d[m & (FOLD == k)].mean() > 0 for k in range(5) if (m & (FOLD == k)).any())
    return f"{obs:+.3f}[{lo:+.3f},{hi:+.3f}]{nf}/5"


def paired_auroc(pA, pB, m):
    obs = auroc(pA[0][m], pA[1][m]) - auroc(pB[0][m], pB[1][m]); bs = []
    for ix in PICK:
        sx = ix[m[ix]]
        if len(sx) > 10: bs.append(auroc(pA[0][sx], pA[1][sx]) - auroc(pB[0][sx], pB[1][sx]))
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    nf = sum((auroc(pA[0][m & (FOLD == k)], pA[1][m & (FOLD == k)])
              - auroc(pB[0][m & (FOLD == k)], pB[1][m & (FOLD == k)])) > 0
             for k in range(5) if (m & (FOLD == k)).sum() > 10)
    return f"{obs:+.3f}[{lo:+.3f},{hi:+.3f}]{nf}/5"


def get(b, nome, lam, suf="R"):
    L = RIST[b]
    rr = cat(L, f"{nome}{suf}_l{lam}_rr")
    pn = (cat(L, f"{nome}{suf}_l{lam}_pos"), cat(L, f"{nome}{suf}_l{lam}_neg"))
    return rr, pn


print("=" * 118)
print("LISTA RISTRETTA DI CANDIDATI -- tabella del capitolo 5, tre blocchi di seed")
print("=" * 118)
print(f"candidati: lista standard {int(R0[0]['ncand'][0])} | lista ristretta per fold "
      + ", ".join(str(int(RIST[sorted(RIST)[0]][k]['ncand'][1])) for k in range(5)))
print(f"righe {len(DIS)} | malattie {len(np.unique(DIS))}")
print("gruppi:  " + " | ".join(f"{g} {len(np.unique(DIS[m]))} malattie, {int(m.sum())} righe"
                               for g, m in DEFS.items()))
print("intervalli: 95% bootstrap per malattia, 1.000 rip. (MRR, H@10) e 200 (AUROC); n/5 = fold con differenza > 0")

# ---------------- 1. valori assoluti ----------------
print("\n" + "=" * 118)
print("1. VALORI ASSOLUTI, LISTA RISTRETTA -- MRR | H@10 | AUROC")
print("=" * 118)
print(f"{'blocco':<7}{'modello':<9}{'lam':<7}" + "".join(f"{g:>33}" for g in PRIN))
ABS = []
for b in sorted(RIST):
    for nome in ("E1", "E3"):
        for lam in LAMS:
            rr, pn = get(b, nome, lam)
            cells = []
            for g in PRIN:
                m = DEFS[g]
                mrr, h10, au = rr[m].mean(), (rr[m] >= 0.1).mean(), auroc(pn[0][m], pn[1][m])
                cells.append(f"{mrr:.4f} | {h10:.4f} | {au:.4f}")
                ABS.append(dict(blocco=b, modello=nome, lam=lam, gruppo=g, MRR=mrr, H10=h10, AUROC=au))
            print(f"{b:<7}{nome:<9}{lam:<7}" + "".join(f"{c:>33}" for c in cells))
rr, pn = get(sorted(RIST)[0], "KNN", "1.0")
cells = []
for g in PRIN:
    m = DEFS[g]
    mrr, h10, au = rr[m].mean(), (rr[m] >= 0.1).mean(), auroc(pn[0][m], pn[1][m])
    cells.append(f"{mrr:.4f} | {h10:.4f} | {au:.4f}")
    ABS.append(dict(blocco="(tutti)", modello="kNN solo", lam="-", gruppo=g, MRR=mrr, H10=h10, AUROC=au))
print(f"{'(tutti)':<7}{'kNN solo':<9}{'-':<7}" + "".join(f"{c:>33}" for c in cells))
print("   (il kNN non usa alcun modello: e' identico nei tre blocchi)")

print(f"\n{'':<23}" + "".join(f"{g:>33}" for g in SENS) + "   <- sensibilita', MRR | H@10")
for b in sorted(RIST):
    for nome in ("E1", "E3"):
        for lam in LAMS:
            rr, _ = get(b, nome, lam)
            cells = [f"{rr[DEFS[g]].mean():.4f} | {(rr[DEFS[g]] >= 0.1).mean():.4f}" for g in SENS]
            print(f"{b:<7}{nome:<9}{lam:<7}" + "".join(f"{c:>33}" for c in cells))
rr, _ = get(sorted(RIST)[0], "KNN", "1.0")
print(f"{'(tutti)':<7}{'kNN solo':<9}{'-':<7}"
      + "".join(f"{rr[DEFS[g]].mean():.4f} | {(rr[DEFS[g]] >= 0.1).mean():.4f}".rjust(33) for g in SENS))

# ---------------- 2. differenze appaiate ----------------
print("\n" + "=" * 118)
print("2. DIFFERENZE APPAIATE E3 - E1, LISTA RISTRETTA [IC 95% per malattia] n_fold_positivi/5")
print("=" * 118)
CMP = []
for metrica in ("MRR", "H@10", "AUROC"):
    print(f"\n-- {metrica} --")
    print(f"{'blocco':<7}{'lam':<7}" + "".join(f"{g:>26}" for g in PRIN + SENS))
    for b in sorted(RIST):
        for lam in LAMS:
            rrA, pnA = get(b, "E3", lam); rrB, pnB = get(b, "E1", lam)
            cells = []
            for g in PRIN + SENS:
                m = DEFS[g]
                if metrica == "AUROC": s = paired_auroc(pnA, pnB, m)
                else:
                    d = (rrA - rrB) if metrica == "MRR" else ((rrA >= 0.1).astype(float) - (rrB >= 0.1).astype(float))
                    s = paired(d, m)
                cells.append(s); CMP.append(dict(confronto="E3-E1", metrica=metrica, blocco=b, lam=lam, gruppo=g, valore=s))
            print(f"{b:<7}{lam:<7}" + "".join(f"{c:>26}" for c in cells))

# ---------------- 3. modello + kNN contro kNN da solo ----------------
print("\n" + "=" * 118)
print("3. MODELLO A lambda 0,25 MENO kNN DA SOLO, LISTA RISTRETTA [IC 95% per malattia] n_fold_positivi/5")
print("=" * 118)
for metrica in ("MRR", "H@10"):
    print(f"\n-- {metrica} --")
    print(f"{'blocco':<7}{'modello':<9}" + "".join(f"{g:>26}" for g in PRIN + SENS))
    for b in sorted(RIST):
        rrK, pnK = get(b, "KNN", "1.0")
        for nome in ("E3", "E1"):
            rrA, pnA = get(b, nome, "0.25")
            cells = []
            for g in PRIN + SENS:
                d = (rrA - rrK) if metrica == "MRR" else ((rrA >= 0.1).astype(float) - (rrK >= 0.1).astype(float))
                s = paired(d, DEFS[g]); cells.append(s)
                CMP.append(dict(confronto=f"{nome}+kNN - kNN", metrica=metrica, blocco=b, lam="0.25", gruppo=g, valore=s))
            print(f"{b:<7}{nome + '+kNN':<9}" + "".join(f"{c:>26}" for c in cells))

pd.DataFrame(ABS).to_csv(f"{OUT}/tabella_rist3_assoluti.csv", index=False)
pd.DataFrame(CMP).to_csv(f"{OUT}/tabella_rist3_confronti.csv", index=False)
print("\nScritti: tabella_rist3_assoluti.csv, tabella_rist3_confronti.csv")
