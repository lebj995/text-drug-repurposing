# TABELLA_RIST4C.py -- due complementi finali. Solo CPU, nessun addestramento.
# Uso:  python TABELLA_RIST4C.py 2>&1 | tee ~/tesi/tabella_rist4c.txt
#
# 1. MRR su Low e su High a lambda ANNIDATO (griglia estesa, obiettivo strutturale), lista ristretta,
#    per tutte le varianti nei due blocchi, nel formato  modello | S34 | S56  (trattino dove la variante non esiste).
# 2. I due numeri del bullet "guadagno di V2 senza il kNN" (lambda 0), per ENTRAMBI i blocchi e su ENTRAMBE le liste:
#       (a) E3V2 meno E3base     -- quanto aggiunge la variante V2 al modello con testo
#       (b) E3V2 meno E1base     -- quanto il modello migliore guadagna sulla baseline E1 senza testo
#    I due numeri citati nel capitolo (+0,056 e +0,078 su S56) individuano esattamente questa coppia sulla lista
#    RISTRETTA a lambda 0; si riporta anche E3V2 meno E1V2 (stessa variante) perche' separa l'effetto del testo
#    da quello della variante.
#    Si stampano sia la lista standard sia quella ristretta perche' il bullet del capitolo va agganciato
#    alla lista giusta: i numeri citati (+0,056 e +0,078 su S56) identificano quale delle due e'.
import os, numpy as np, pandas as pd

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

FOLD, DIS, DEG = [cat(BASE["S56"], x) for x in ("fold", "dis", "deg")]
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6))
band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side="right"), 0, 4)
LOW, HIGH = "Low<=5conn", "High>5conn"
DEFS = {LOW: DEG <= 10, HIGH: DEG > 10, "deg<=4": DEG <= 4, "B0": band == 0}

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


GRIDE = [f"{l}" for l in VAR["S56"][0]["grid"]]
KNN = cat(BASE["S56"], "KNNR_l1.0_rr")

# sorgente e prefisso delle chiavi: la base sta nei file rist3 con prefisso E1/E3 (senza "base")
def src_pre(b, nome):
    if nome.endswith("base"):
        return (BASE[b], nome[:2]) if BASE[b] is not None else None
    key = f"{nome}R_l0.0_rr"
    return (VAR[b], nome) if (VAR[b] is not None and key in VAR[b][0]) else None


MODELLI = ["E3base", "E3V1", "E3V2", "E3V3", "E3V23", "E3V2p25", "E3V2p75"]
RIGHE = []

for gruppo in (LOW, HIGH):
    print("=" * 96)
    print(f"1. MRR su {gruppo} -- LISTA RISTRETTA, lambda ANNIDATO sulla griglia estesa {GRIDE}")
    print("   lambda scelto per fold sugli altri 4, obiettivo (MRR_deg<=10 + MRR_deg>10)/2")
    print("=" * 96)
    print(f"{'modello':<10}{'S34':>10}{'S56':>10}   {'lambda per fold S34':<28}{'lambda per fold S56':<28}")
    for nome in MODELLI:
        val, lam = {}, {}
        for b in ("S34", "S56"):
            sp = src_pre(b, nome)
            if sp is None:
                val[b], lam[b] = None, "-"
                continue
            src, pre = sp
            sel, rr = nested({l: cat(src, f"{pre}R_l{l}_rr") for l in GRIDE}, GRIDE)
            val[b] = rr[DEFS[gruppo]].mean(); lam[b] = " ".join(sel)
        f = lambda v: f"{v:.4f}" if v is not None else "-"
        print(f"{nome:<10}{f(val['S34']):>10}{f(val['S56']):>10}   {lam['S34']:<28}{lam['S56']:<28}")
        RIGHE.append(dict(sezione="MRR-annidato", gruppo=gruppo, modello=nome,
                          S34=val["S34"], S56=val["S56"], lam_S34=lam["S34"], lam_S56=lam["S56"]))
    k = KNN[DEFS[gruppo]].mean()
    print(f"{'kNN solo':<10}{k:>10.4f}{k:>10.4f}   {'(identico nei due blocchi)':<56}")
    RIGHE.append(dict(sezione="MRR-annidato", gruppo=gruppo, modello="kNN solo", S34=k, S56=k))
    print()

print("=" * 96)
print("2. GUADAGNO DI V2 SENZA IL kNN (lambda 0), su Low -- confronti appaiati, IC 95% per malattia, fold su 5")
print("   (a) E3V2 meno E3base   (b) E3V2 meno E1base   (c) E3V2 meno E1V2")
print("=" * 96)
for lista, suf in (("STANDARD", ""), ("RISTRETTA", "R")):
    print(f"\n   lista {lista}")
    print(f"   {'confronto':<22}{'gruppo':<12}{'S34':>26}{'S56':>26}")
    for eti, a_nome, b_nome in (("(a) E3V2 - E3base", "E3V2", "E3base"),
                                ("(b) E3V2 - E1base", "E3V2", "E1base"),
                                ("(c) E3V2 - E1V2", "E3V2", "E1V2")):
        for gruppo in (LOW, HIGH, "deg<=4"):
            cells = {}
            for bl in ("S34", "S56"):
                sa, sb = src_pre(bl, a_nome), src_pre(bl, b_nome)
                if sa is None or sb is None:
                    cells[bl] = "-"; continue
                d = cat(sa[0], f"{sa[1]}{suf}_l0.0_rr") - cat(sb[0], f"{sb[1]}{suf}_l0.0_rr")
                cells[bl] = paired(d, DEFS[gruppo])
            print(f"   {eti:<22}{gruppo:<12}{cells['S34']:>26}{cells['S56']:>26}")
            RIGHE.append(dict(sezione="guadagno-V2-lam0", lista=lista, confronto=eti, gruppo=gruppo,
                              S34=cells["S34"], S56=cells["S56"]))
        print()

pd.DataFrame(RIGHE).to_csv(f"{OUT}/tabella_rist4c.csv", index=False)
print(f"Scritto: {OUT}/tabella_rist4c.csv")
