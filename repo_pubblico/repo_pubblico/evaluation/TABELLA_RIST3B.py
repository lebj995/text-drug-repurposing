# TABELLA_RIST3B.py -- complementi alla tabella della lista ristretta. Solo CPU, nessun addestramento.
# Uso:  python TABELLA_RIST3B.py 2>&1 | tee ~/tesi/tabella_rist3b.txt
#
# 1. differenza appaiata fra il modello con lambda ANNIDATO (griglia estesa, obiettivo strutturale) e il kNN
#    da solo, lista ristretta, su Low / High / deg<=4 / B0, per S34 e S56 (S01 non ha la selezione annidata);
# 2. varianti episodiche sulla lista ristretta: MRR su Low e High a lambda 0, 0,25 e annidato, piu' la
#    differenza variante+kNN meno kNN da solo. Disponibili solo per S56 (out_ristretti2, griglia fino a 0,5):
#    per S34 la lista ristretta delle varianti non e' mai stata calcolata, per S01 le varianti non esistono
#    (il training episodico parte dal seed 3).
#
# Il lambda annidato e' scelto sugli ALTRI 4 fold con obiettivo (MRR_deg<=10 + MRR_deg>10)/2, cioe' la
# definizione principale della tesi. Intervalli: 95% bootstrap per malattia, 1.000 ripetizioni.
import os, re, numpy as np, pandas as pd

ROOT = os.path.expanduser(os.environ.get("TESI_CV", "~/tesi/cv"))
OUT = os.path.expanduser(os.environ.get("TESI_OUT", "~/tesi"))
NB = 1000
cat = lambda L, key: np.concatenate([d[key] for d in L])


def loadnpz(dirn, pat):
    L = []
    for k in range(5):
        p = f"{ROOT}/fold{k}/{dirn}/" + pat.format(k=k)
        if not os.path.exists(p): return None
        L.append(dict(np.load(p)))
    return L


RIST = {b: loadnpz(f"out_rist3_{b}", f"rist3score_{b}_fold{{k}}.npz") for b in ("S01", "S34", "S56")}
RIST = {b: L for b, L in RIST.items() if L is not None}
R2 = loadnpz("out_ristretti2", "ristscore2_fold{k}.npz")      # varianti episodiche S56, lista ristretta

R0 = RIST["S56"]
FOLD, DIS, DEG = [cat(R0, x) for x in ("fold", "dis", "deg")]
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6))
band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side="right"), 0, 4)
LOW, HIGH = "Low<=5conn", "High>5conn"
DEFS = {LOW: DEG <= 10, HIGH: DEG > 10, "deg<=4": DEG <= 4, "B0": band == 0}
GRUPPI = (LOW, HIGH, "deg<=4", "B0")

uniq = np.unique(DIS); inv = np.searchsorted(uniq, DIS); ND = len(uniq)
rng = np.random.default_rng(5001)
W = rng.multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)


def paired(d, m):
    S = np.bincount(inv[m], weights=d[m], minlength=ND)
    N = np.bincount(inv[m], minlength=ND).astype(float)
    den = W @ N; ok = den > 0
    lo, hi = np.percentile((W @ S)[ok] / den[ok], [2.5, 97.5])
    nf = sum(d[m & (FOLD == k)].mean() > 0 for k in range(5) if (m & (FOLD == k)).any())
    return f"{d[m].mean():+.3f}[{lo:+.3f},{hi:+.3f}]{nf}/5"


def nested(rr_of_lam, lams):
    """lambda scelto per fold sugli ALTRI 4; obiettivo strutturale; pareggio verso il lambda piu' piccolo"""
    def obj(l, rows):
        rr = rr_of_lam[l]
        return 0.5 * (rr[rows & DEFS[LOW]].mean() + rr[rows & DEFS[HIGH]].mean())
    sel = [max(lams, key=lambda l: (round(obj(l, FOLD != k), 10), -float(l))) for k in range(5)]
    rr = np.empty(len(DIS))
    for k in range(5):
        r = FOLD == k; rr[r] = rr_of_lam[sel[k]][r]
    return sel, rr


KNN = cat(RIST["S56"], "KNNR_l1.0_rr")
for b, L in RIST.items():
    assert np.abs(cat(L, "KNNR_l1.0_rr") - KNN).max() == 0, f"kNN diverso nel blocco {b}"

print("=" * 122)
print("1. MODELLO CON LAMBDA ANNIDATO (griglia estesa) MENO kNN DA SOLO -- lista ristretta")
print("   lambda scelto sugli altri 4 fold, obiettivo (MRR_deg<=10 + MRR_deg>10)/2")
print("=" * 122)
GRIDE = [f"{l}" for l in RIST["S56"][0]["grid"]]
print(f"{'blocco':<7}{'modello':<9}{'lambda per fold':<32}" + "".join(f"{g:>26}" for g in GRUPPI))
RIGHE = []
for b in ("S34", "S56"):
    if b not in RIST: continue
    for nome in ("E3", "E1"):
        rr_of_lam = {l: cat(RIST[b], f"{nome}R_l{l}_rr") for l in GRIDE}
        sel, rr = nested(rr_of_lam, GRIDE)
        cells = [paired(rr - KNN, DEFS[g]) for g in GRUPPI]
        bordo = sum(float(x) == max(float(y) for y in GRIDE) for x in sel)
        eti = " ".join(f"{x:>4}" for x in sel) + (f"  [{bordo}/5 al bordo]" if bordo else "")
        print(f"{b:<7}{nome + ' G':<9}{eti:<32}" + "".join(f"{c:>26}" for c in cells))
        for g, c in zip(GRUPPI, cells):
            RIGHE.append(dict(sezione="annidato-kNN", blocco=b, modello=nome, gruppo=g, valore=c,
                              lambda_per_fold=" ".join(sel)))
        print(f"{'':<16}MRR assoluto: " + "  ".join(f"{g} {rr[DEFS[g]].mean():.4f}" for g in GRUPPI))
print(f"\n{'':<16}kNN da solo:  " + "  ".join(f"{g} {KNN[DEFS[g]].mean():.4f}" for g in GRUPPI))

print("\n" + "=" * 122)
print("2. VARIANTI EPISODICHE sulla lista RISTRETTA -- solo S56 (out_ristretti2, griglia salvata fino a 0,5)")
print("   S34: la lista ristretta delle varianti NON e' stata calcolata (serve un passaggio su GPU)")
print("   S01: le varianti episodiche NON esistono (il training episodico parte dal seed 3)")
print("=" * 122)
if R2 is None:
    print("   out_ristretti2 assente")
else:
    nomi = sorted({re.match(r"(.+)R_l[0-9.]+_rr$", k).group(1) for k in R2[0] if re.match(r".+R_l[0-9.]+_rr$", k)})
    lam2 = sorted({re.match(r".+R_l([0-9.]+)_rr$", k).group(1) for k in R2[0] if re.match(r".+R_l[0-9.]+_rr$", k)}, key=float)
    print(f"   griglia disponibile: {lam2}\n")
    print(f"{'modello':<10}{'lam':<22}{'MRR Low':>10}{'MRR High':>10}   differenza (modello+kNN) - (kNN da solo)")
    print(f"{'':<42}" + "".join(f"{g:>26}" for g in (LOW, HIGH)))
    for nome in nomi:
        rr_of_lam = {l: cat(R2, f"{nome}R_l{l}_rr") for l in lam2}
        sel, rrG = nested(rr_of_lam, lam2)
        for eti, rr in (("0.0", rr_of_lam["0.0"]), ("0.25", rr_of_lam["0.25"]),
                        ("G = " + " ".join(sel), rrG)):
            cells = [paired(rr - KNN, DEFS[g]) for g in (LOW, HIGH)]
            print(f"{nome:<10}{eti:<22}{rr[DEFS[LOW]].mean():>10.4f}{rr[DEFS[HIGH]].mean():>10.4f}"
                  + "".join(f"{c:>26}" for c in cells))
            for g, c in zip((LOW, HIGH), cells):
                RIGHE.append(dict(sezione="varianti-S56", blocco="S56", modello=nome, lam=eti, gruppo=g, valore=c))
        print()
    print(f"{'kNN solo':<10}{'-':<22}{KNN[DEFS[LOW]].mean():>10.4f}{KNN[DEFS[HIGH]].mean():>10.4f}")

pd.DataFrame(RIGHE).to_csv(f"{OUT}/tabella_rist3b.csv", index=False)
print("\nScritto: tabella_rist3b.csv")
