# TABELLA_RIST4.py -- VARIANTI EPISODICHE sulla lista RISTRETTA, blocchi S34 e S56, griglia di lambda ESTESA.
# Solo CPU, nessun addestramento: legge i .npz prodotti da GENERA_RIST4.py (varianti) e GENERA_RIST3.py (base).
# Uso:  python TABELLA_RIST4.py 2>&1 | tee ~/tesi/tabella_rist4.txt
#
# Sostituisce la sezione 2 di TABELLA_RIST3B.py, che era limitata a S56 e alla griglia corta (fino a 0,5), dove la
# selezione annidata saturava al bordo in tutti i fold di tutti i modelli. Qui griglia [0; 0,1; 0,25; 0,5; 0,75; 1; 1,5].
# La riga "base" di ciascun blocco viene dai file di GENERA_RIST3.py: stessi checkpoint, stessa griglia, quindi il
# confronto variante-contro-base a lambda annidato e' omogeneo.
#
# Lambda annidato: scelto per fold sugli ALTRI 4 con obiettivo (MRR_deg<=10 + MRR_deg>10)/2 (definizione principale
# della tesi), pareggi verso il lambda piu' piccolo. Intervalli: bootstrap 95% per malattia, 1.000 ripetizioni.
# Gruppi di riporto invariati: Low = deg<=10 (<=5 collegamenti), High = deg>10, piu' deg<=4 e la fascia B0.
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


BASE = {b: loadnpz(f"out_rist3_{b}", f"rist3score_{b}_fold{{k}}.npz") for b in ("S34", "S56")}
VAR = {b: loadnpz(f"out_rist4_{b}", f"rist4score_{b}_fold{{k}}.npz") for b in ("S34", "S56")}
R2 = loadnpz("out_ristretti2", "ristscore2_fold{k}.npz")   # S56 sulla griglia corta, per il confronto di griglia
for b in ("S34", "S56"):
    if VAR[b] is None: raise SystemExit(f"mancano i file out_rist4_{b}: esegui prima GENERA_RIST4.py e lancia_rist4.py")

R0 = BASE["S56"]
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
    def obj(l, rows):
        rr = rr_of_lam[l]
        return 0.5 * (rr[rows & DEFS[LOW]].mean() + rr[rows & DEFS[HIGH]].mean())
    sel = [max(lams, key=lambda l: (round(obj(l, FOLD != k), 10), -float(l))) for k in range(5)]
    rr = np.empty(len(DIS))
    for k in range(5):
        r = FOLD == k; rr[r] = rr_of_lam[sel[k]][r]
    return sel, rr


# allineamento delle righe fra i file: il kNN sulla lista ristretta deve essere identico ovunque
KNN = cat(BASE["S56"], "KNNR_l1.0_rr")
for nome, L in [(f"base {b}", BASE[b]) for b in BASE if BASE[b]] + [(f"varianti {b}", VAR[b]) for b in VAR]:
    d = np.abs(cat(L, "KNNR_l1.0_rr") - KNN).max()
    assert d == 0, f"kNN ristretto diverso in {nome}: max |diff| = {d:.2e}"
    assert np.array_equal(cat(L, "dis"), DIS), f"righe disallineate in {nome}"
print("allineamento: il kNN sulla lista ristretta e' identico (max |diff| = 0) in tutti i file usati\n")

GRIDE = [f"{l}" for l in VAR["S56"][0]["grid"]]
LMAX = max(float(x) for x in GRIDE)
RIGHE = []


def famiglie(b):
    """nome mostrato -> (lista di dizionari, prefisso delle chiavi in quei file).
    La base viene dai file di GENERA_RIST3.py, dove le chiavi sono E1R_.../E3R_... senza il suffisso 'base'."""
    F = {}
    for k in VAR[b][0]:
        m = re.match(r"(.+)R_l0\.0_rr$", k)
        if m and m.group(1) != "KNN": F[m.group(1)] = (VAR[b], m.group(1))
    if BASE[b] is not None:
        for kind in ("E1", "E3"): F[f"{kind}base"] = (BASE[b], kind)
    return F


print("=" * 150)
print("1. VARIANTI EPISODICHE SULLA LISTA RISTRETTA, GRIGLIA ESTESA " + str(GRIDE))
print("   MRR su Low e High a lambda 0 / 0,25 / annidato, e differenza (modello+kNN) meno (kNN da solo) con IC 95% e fold positivi su 5")
print("   S01 non compare: le varianti episodiche non esistono per quel blocco (il training episodico parte dal seed 3)")
print("=" * 150)
for b in ("S34", "S56"):
    F = famiglie(b)
    print(f"\n--- blocco {b} (seed {'3,4' if b == 'S34' else '5,6'}) : {', '.join(sorted(F))}")
    print(f"{'modello':<10}{'lambda':<24}{'MRR Low':>9}{'MRR High':>9}  " + "".join(f"{g:>26}" for g in GRUPPI))
    for nome in sorted(F):
        src, pre = F[nome]
        rr_of_lam = {l: cat(src, f"{pre}R_l{l}_rr") for l in GRIDE}
        sel, rrG = nested(rr_of_lam, GRIDE)
        bordo = sum(float(x) == LMAX for x in sel)
        for eti, rr in (("0", rr_of_lam["0.0"]), ("0.25", rr_of_lam["0.25"]),
                        ("G = " + " ".join(sel) + (" !bordo" if bordo else ""), rrG)):
            cells = [paired(rr - KNN, DEFS[g]) for g in GRUPPI]
            print(f"{nome:<10}{eti:<24}{rr[DEFS[LOW]].mean():>9.4f}{rr[DEFS[HIGH]].mean():>9.4f}  "
                  + "".join(f"{c:>26}" for c in cells))
            for g, c in zip(GRUPPI, cells):
                RIGHE.append(dict(sezione="variante-meno-kNN", blocco=b, modello=nome, lam=eti, gruppo=g,
                                  mrr_low=rr[DEFS[LOW]].mean(), mrr_high=rr[DEFS[HIGH]].mean(), differenza=c))
        print()
    print(f"{'kNN solo':<10}{'-':<24}{KNN[DEFS[LOW]].mean():>9.4f}{KNN[DEFS[HIGH]].mean():>9.4f}  "
          + "".join(f"{'(riferimento)':>26}" for g in GRUPPI))

print("\n" + "=" * 150)
print("2. DIFFERENZA APPAIATA E3 MENO E1, STESSA VARIANTE -- lista ristretta")
print("=" * 150)
print(f"{'blocco':<7}{'variante':<10}{'lambda':<8}" + "".join(f"{g:>26}" for g in GRUPPI))
for b in ("S34", "S56"):
    F = famiglie(b)
    vs = sorted({n[2:] for n in F if n.startswith("E3")} & {n[2:] for n in F if n.startswith("E1")})
    for v in vs:
        for lam in ("0.0", "0.25"):
            s3, p3 = F[f"E3{v}"]; s1, p1 = F[f"E1{v}"]
            d = cat(s3, f"{p3}R_l{lam}_rr") - cat(s1, f"{p1}R_l{lam}_rr")
            cells = [paired(d, DEFS[g]) for g in GRUPPI]
            print(f"{b:<7}{v:<10}{lam:<8}" + "".join(f"{c:>26}" for c in cells))
            for g, c in zip(GRUPPI, cells):
                RIGHE.append(dict(sezione="E3-E1", blocco=b, modello=v, lam=lam, gruppo=g, differenza=c))
    print()

print("=" * 150)
print("3. EFFETTO DELL'ESTENSIONE DELLA GRIGLIA (S56, le varianti erano state calcolate solo fino a 0,5)")
print("   a sinistra il lambda annidato sulla griglia corta, a destra su quella estesa, con l'MRR su Low che ne risulta")
print("=" * 150)
if R2 is None:
    print("   out_ristretti2 assente: confronto non eseguibile")
else:
    lam2 = sorted({re.match(r".+R_l([0-9.]+)_rr$", k).group(1) for k in R2[0] if re.match(r".+R_l[0-9.]+_rr$", k)}, key=float)
    F = famiglie("S56")
    print(f"{'modello':<10}{'G corta':<28}{'Low':>9}{'G estesa':>30}{'Low':>9}{'delta Low':>12}")
    for nome in sorted(set(F) & {re.match(r"(.+)R_l0\.0_rr$", k).group(1) for k in R2[0] if re.match(r"(.+)R_l0\.0_rr$", k)}):
        s_c, rr_c = nested({l: cat(R2, f"{nome}R_l{l}_rr") for l in lam2}, lam2)
        se, pe = F[nome]
        s_e, rr_e = nested({l: cat(se, f"{pe}R_l{l}_rr") for l in GRIDE}, GRIDE)
        a, bb = rr_c[DEFS[LOW]].mean(), rr_e[DEFS[LOW]].mean()
        print(f"{nome:<10}{' '.join(s_c):<28}{a:>9.4f}{' '.join(s_e):>30}{bb:>9.4f}{bb - a:>+12.4f}")
        RIGHE.append(dict(sezione="griglia", blocco="S56", modello=nome, lam="corta->estesa", gruppo=LOW,
                          mrr_low=bb, differenza=f"{bb - a:+.4f}", lambda_per_fold=" ".join(s_c) + " -> " + " ".join(s_e)))

pd.DataFrame(RIGHE).to_csv(f"{OUT}/tabella_rist4.csv", index=False)
print(f"\nScritto: {OUT}/tabella_rist4.csv")
