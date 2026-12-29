# TABELLE_CAP5.py -- tabelle UNIFORMI per il capitolo 5 (risultati sul testo). Solo CPU, nessun addestramento. Descrittivo: non sceglie niente.
# Definizione principale: Low = al massimo 5 collegamenti (deg<=10 come salvato, 425 malattie); High = tutte le altre (deg>10).
# Sensibilita': deg<=4 (<=2 collegamenti), fasce B0-B4, Low56 / High56 / tot<=10 (definizioni delle analisi precedenti), Tutte.
# Tutti gli intervalli: 95% bootstrap PER MALATTIA (1.000 rip. per MRR e H@10, 200 per AUROC), coerenza = n. fold (su 5) con differenza > 0. Nessuna correzione per confronti multipli.
# Uso (cartella ~/tesi, ambiente tesi):
#   python TABELLE_CAP5.py 2>&1 | tee ~/tesi/tabelle_cap5.txt
# Scrive anche: ~/tesi/tabelle_cap5_long.csv (confronti) e ~/tesi/tabelle_cap5_assoluti.csv (valori assoluti). Durata attesa: pochi minuti (AUROC il piu' lento).
import os, re, sys, numpy as np, pandas as pd
from scipy.stats import rankdata

ROOT = os.path.expanduser(os.environ.get("TESI_CV", "~/tesi/cv"))
OUT = os.path.expanduser(os.environ.get("TESI_OUT", "~/tesi"))
NB, NBA = 1000, 200
KEYRE = re.compile(r"^(.+)_l([0-9.]+)_rr$")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)

def loadnpz(dirn, pat):
    L = []
    for k in range(5):
        p = f"{ROOT}/fold{k}/{dirn}/" + pat.format(k=k)
        if not os.path.exists(p): return None
        L.append(dict(np.load(p)))
    return L

def cv_adapt(L):
    """cvscore: chiavi E1_k2_gnn_rr -> E1k2_l0.0_rr ; E1_k2_ens025_rr -> E1k2_l0.25_rr (solo E1, E3)."""
    out = []
    for d in L:
        n = {k: v for k, v in d.items() if k in ("fold", "drug", "dis", "tot", "grp", "deg")}
        for k, v in d.items():
            m = re.match(r"^(E1|E3)_k(\d)_(gnn|ens025)_(rr|pos|neg)$", k)
            if m: n[f"{m.group(1)}k{m.group(2)}_l{'0.0' if m.group(3) == 'gnn' else '0.25'}_{m.group(4)}"] = v
        out.append(n)
    return out

# ---------------- caricamento: ogni sorgente = (nome blocco di seed, lista di 5 dict) ----------------
SOURCES = []   # (blocco, etichetta file, lista npz)
def add(block, tag, L, adapt=None):
    if L is None: print(f"[manca] {tag}"); return
    SOURCES.append((block, tag, adapt(L) if adapt else L))
add("S01", "cvscore (seed 0-1; k3 = seed 0-2)", loadnpz("out", "cvscore_fold{k}.npz"), cv_adapt)
add("S34", "lam2 (E1,E3 base, seed 3-4)", loadnpz("out_lam2", "lam2score_fold{k}.npz"))
for K in ("E1", "E3"):
    add("S34", f"epi {K} (V1,V2,V3, seed 3-4)", loadnpz("out_epi", f"episcore_{K}_fold{{k}}.npz"))
    add("S56", f"epi2 {K} (base,V2,V3,V23, seed 5-6)", loadnpz("out_epi2", f"episcore2_{K}_fold{{k}}.npz"))
for V in ("V2p25", "V2p75"):
    add("S56", f"epi3 E3 {V} (dose, seed 5-6)", loadnpz("out_epi3", f"episcore3_E3_{V}_fold{{k}}.npz"))
for K in ("DISTMULT", "TRANSE", "RGCN"):
    add("S56", f"baseline {K} (seed 5-6)", loadnpz("out_base", f"basescore_{K}_base_fold{{k}}.npz"))
add("S56", "ensemble E3+RGCN (seed 3-6, esplorativo)", loadnpz("out_ensrgcn", "ensscore_fold{k}.npz"))
add("S56", "kNN solo (nessun modello; riferimento)", loadnpz("out_knn", "knnscore_fold{k}.npz"))
add("S56", "candidati ristretti (controllo, seed 5-6)", loadnpz("out_ristretti", "ristscore_fold{k}.npz"))
add("S56", "candidati ristretti, episodi (controllo, seed 5-6)", loadnpz("out_ristretti2", "ristscore2_fold{k}.npz"))
assert any(t.startswith("lam2") for _, t, _ in SOURCES), "manca out_lam2: serve come riferimento delle righe"
R0 = next(L for _, t, L in SOURCES if t.startswith("lam2"))
cat = lambda L, key: np.concatenate([d[key] for d in L])
FOLD, DIS, TOT, GRP, DEG = [cat(R0, x) for x in ("fold", "dis", "tot", "grp", "deg")]
GOOD = []
for block, tag, L in SOURCES:
    ok = all(np.array_equal(R0[k][key], L[k][key]) for k in range(5) for key in ("drug", "dis", "grp"))
    if not ok: print(f"[ATTENZIONE] righe NON allineate, sorgente saltata: {tag}"); continue
    GOOD.append((block, tag, L))
print("Sorgenti usate:"); [print(f"  {b}: {t}") for b, t, _ in GOOD]

# ---------------- definizioni ----------------
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6)); band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side="right"), 0, 4)
LOW, HIGH = "Low<=5conn", "High>5conn"
DEFS = {LOW: DEG <= 10, HIGH: DEG > 10, "deg<=4": DEG <= 4}
for b in range(5): DEFS[f"B{b}"] = band == b
DEFS.update({"Low56": GRP == 0, "High56": GRP == 1, "tot<=10": TOT <= 10, "Tutte": np.ones(len(DIS), bool)})
DEFS = {g: m for g, m in DEFS.items() if m.sum() > 0}
AUDEFS = {LOW, HIGH, "B0", "B4", "Low56", "Tutte"}      # AUROC solo su queste (costo)
uniq = np.unique(DIS); inv = np.searchsorted(uniq, DIS); ND = len(uniq)
print(f"\nRighe: {len(DIS)} | malattie: {ND}")
print("Definizione | malattie | righe"); [print(f"  {g:11s} {len(np.unique(DIS[m])):6d} {int(m.sum()):7d}") for g, m in DEFS.items()]

def auroc(p, n_):
    r = rankdata(np.concatenate([p, n_])); a, b = len(p), len(n_); return float((r[:a].sum() - a * (a + 1) / 2) / (a * b))
rng = np.random.default_rng(5001)
W = rng.multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)
def boot_mean(d, m):
    S = np.bincount(inv[m], weights=d[m], minlength=ND); N = np.bincount(inv[m], minlength=ND).astype(float); den = W @ N; ok = den > 0
    return (W @ S)[ok] / den[ok]
rows_of = [np.where(inv == i)[0] for i in range(ND)]
PICK = [np.concatenate([rows_of[int(i)] for i in rng.integers(0, ND, ND)]) for _ in range(NBA)]

# ---------------- registro dei punteggi: (blocco, prefisso, lambda) -> (rr, pos, neg) ----------------
REG, GRIDS = {}, {}
for block, tag, L in GOOD:
    for key in L[0]:
        m = KEYRE.match(key)
        if not m: continue
        pre, lam = m.group(1), m.group(2)
        if (block, pre, lam) in REG: continue
        rr = cat(L, key); kp, kn = f"{pre}_l{lam}_pos", f"{pre}_l{lam}_neg"
        pn = (cat(L, kp), cat(L, kn)) if kp in L[0] and kn in L[0] else None
        REG[(block, pre, lam)] = (rr, pn); GRIDS.setdefault((block, pre), set()).add(lam)
print(f"Punteggi registrati: {len(REG)}")

# ---------------- lambda annidato (selezione sugli ALTRI 4 fold; obiettivo = (Low + High)/2 con le definizioni di QUESTO capitolo) ----------------
NEST = {}
def nested(block, pre):
    lams = sorted(GRIDS[(block, pre)], key=float)
    if len(lams) < 6 or not all(REG[(block, pre, l)][1] is not None for l in lams): return
    def obj(metric, l, rows):
        rr, pn = REG[(block, pre, l)]
        if metric == "MRR": return 0.5 * (rr[rows & DEFS[LOW]].mean() + rr[rows & DEFS[HIGH]].mean())
        return 0.5 * sum(auroc(pn[0][rows & DEFS[g]], pn[1][rows & DEFS[g]]) for g in (LOW, HIGH))
    chosen = {m: [max(lams, key=lambda l: (round(obj(m, l, FOLD != k), 10), -float(l))) for k in range(5)] for m in ("MRR", "AUROC")}
    rr = np.empty(len(DIS)); p = np.empty(len(DIS)); n_ = np.empty(len(DIS))
    for k in range(5):
        r = FOLD == k; rr[r] = REG[(block, pre, chosen["MRR"][k])][0][r]
        pn = REG[(block, pre, chosen["AUROC"][k])][1]; p[r] = pn[0][r]; n_[r] = pn[1][r]
    REG[(block, pre, "G")] = (rr, (p, n_)); NEST[(block, pre)] = chosen
    print(f"  lambda annidato {block} {pre}: MRR {chosen['MRR']} | AUROC {chosen['AUROC']}")
print("\nLambda scelti per fold (annidato; griglia = quella salvata):")
for (block, pre) in sorted(GRIDS): nested(block, pre)

# ---------------- confronti ----------------
CMP = []
def C(theme, lab, A, B):
    if A in REG and B in REG: CMP.append((theme, lab, A, B))
for blk in ("S01", "S34", "S56"):
    e1, e3 = ("E1k2", "E3k2") if blk == "S01" else (("E1", "E3") if blk == "S34" else ("E1base", "E3base"))
    seeds = {"S01": "seed 0-1", "S34": "seed 3-4", "S56": "seed 5-6"}[blk]
    for lam in ("0.0", "0.25"):
        C("TESTO", f"E3 - E1 ({seeds}, lambda {lam})", (blk, e3, lam), (blk, e1, lam))
    for K, p in (("E1", e1), ("E3", e3)):
        C("kNN", f"{K}: lambda 0,25 - lambda 0 ({seeds})", (blk, p, "0.25"), (blk, p, "0.0"))
    C("TESTO+kNN", f"E3 lambda 0,25 - E1 sola rete ({seeds})", (blk, e3, "0.25"), (blk, e1, "0.0"))
    C("LAMBDA", f"E3: annidato - fisso 0,25 ({seeds})", (blk, e3, "G"), (blk, e3, "0.25"))
    C("LAMBDA", f"E1: annidato - fisso 0,25 ({seeds})", (blk, e1, "G"), (blk, e1, "0.25"))
    C("LAMBDA", f"E3 annidato - E1 annidato ({seeds})", (blk, e3, "G"), (blk, e1, "G"))
C("TESTO", "E3 - E1 (seed 0-2, tre seed, lambda 0)", ("S01", "E3k3", "0.0"), ("S01", "E1k3", "0.0"))
C("TESTO", "E3 - E1 (seed 0-2, tre seed, lambda 0,25)", ("S01", "E3k3", "0.25"), ("S01", "E1k3", "0.25"))
# episodi, seed 3-4: variante contro base (lam2)
for K in ("E1", "E3"):
    for v in ("V1", "V2", "V3"):
        for lam in ("0.0", "0.25"): C("EPISODI", f"{v} su {K} - base (seed 3-4, lambda {lam})", ("S34", f"{K}{v}", lam), ("S34", K, lam))
        C("EPISODI", f"{v} su {K} - base (seed 3-4, lambda annidato)", ("S34", f"{K}{v}", "G"), ("S34", K, "G"))
# episodi, seed 5-6
for K in ("E1", "E3"):
    for v in ("V2", "V3", "V23"):
        for lam in ("0.0", "0.25"): C("EPISODI", f"{v} su {K} - base (seed 5-6, lambda {lam})", ("S56", f"{K}{v}", lam), ("S56", f"{K}base", lam))
        C("EPISODI", f"{v} su {K} - base (seed 5-6, lambda annidato)", ("S56", f"{K}{v}", "G"), ("S56", f"{K}base", "G"))
C("EPISODI", "V2 - V3 su E3 (seed 5-6, lambda 0)", ("S56", "E3V2", "0.0"), ("S56", "E3V3", "0.0"))
for v, nm in (("V2p25", "25%"), ("V2p75", "75%")):
    for lam in ("0.0", "0.25"): C("DOSE V2", f"V2 con {nm} archi tolti - base, E3 (seed 5-6, lambda {lam})", ("S56", f"E3{v}", lam), ("S56", "E3base", lam))
# baseline: E1/E3 contro baseline, sola rete, seed 5-6
for K in ("DISTMULT", "TRANSE", "RGCN"):
    for M in ("E1base", "E3base"): C("BASELINE", f"{M[:2]} - {K} (seed 5-6, sola rete)", ("S56", M, "0.0"), ("S56", f"{K}base", "0.0"))

# ensemble E3 + R-GCN (esplorativo; regola in GENERA_ENS_RGCN.py): il confronto di decisione e' contro EnsE3x4 (stesso numero di modelli)
for lam in ("0.0", "0.25", "G"):
    C("ENSEMBLE", f"E3+RGCN - E3 x4 seed (decisione, lambda {lam})", ("S56", "EnsE3RGCN", lam), ("S56", "EnsE3x4", lam))
    C("ENSEMBLE", f"E3+RGCN - E3 2 seed (lambda {lam})", ("S56", "EnsE3RGCN", lam), ("S56", "EnsE3", lam))
    C("ENSEMBLE", f"E3+RGCN - RGCN 2 seed (lambda {lam})", ("S56", "EnsE3RGCN", lam), ("S56", "EnsRGCN", lam))
    C("ENSEMBLE", f"E3 x4 seed - E3 2 seed (controllo 'piu' modelli', lambda {lam})", ("S56", "EnsE3x4", lam), ("S56", "EnsE3", lam))
# kNN SOLO come riferimento: stesse righe, stesso protocollo; il punteggio non dipende dai seed (prefisso KNN, lambda 1.0)
KN = ("S56", "KNN", "1.0")
for blk in ("S01", "S34", "S56"):
    e1, e3 = ("E1k2", "E3k2") if blk == "S01" else (("E1", "E3") if blk == "S34" else ("E1base", "E3base"))
    seeds = {"S01": "seed 0-1", "S34": "seed 3-4", "S56": "seed 5-6"}[blk]
    for nm, m in (("E1", e1), ("E3", e3)):
        for lam, ll in (("0.0", "sola rete"), ("0.25", "lambda 0,25"), ("G", "lambda annidato")):
            C("KNN SOLO", f"{nm} {ll} - kNN solo ({seeds})", (blk, m, lam), KN)
# CONTROLLO CANDIDATI RISTRETTI (solo le malattie di test del fold come candidati): prefissi senza R = tutti i candidati, con R = ristretti
for lam in ("0.0", "0.25"):
    C("RISTRETTI", f"E3 - E1, candidati ristretti (lambda {lam})", ("S56", "E3R", lam), ("S56", "E1R", lam))
    C("RISTRETTI", f"TransE - E3, candidati ristretti (lambda {lam})", ("S56", "TRANSER", lam), ("S56", "E3R", lam))
    C("RISTRETTI", f"TransE - E3, TUTTI i candidati (lambda {lam}; stessi checkpoint)", ("S56", "TRANSE", lam), ("S56", "E3", lam))
C("RISTRETTI", "E3 + kNN (0,25) - kNN solo, candidati ristretti", ("S56", "E3R", "0.25"), ("S56", "KNNR", "1.0"))
C("RISTRETTI", "E1 + kNN (0,25) - kNN solo, candidati ristretti", ("S56", "E1R", "0.25"), ("S56", "KNNR", "1.0"))
C("RISTRETTI", "TransE + kNN (0,25) - kNN solo, candidati ristretti", ("S56", "TRANSER", "0.25"), ("S56", "KNNR", "1.0"))
C("RISTRETTI", "DistMult + kNN (0,25) - kNN solo, candidati ristretti", ("S56", "DISTMULTR", "0.25"), ("S56", "KNNR", "1.0"))
C("RISTRETTI", "E3 sola rete - kNN solo, candidati ristretti", ("S56", "E3R", "0.0"), ("S56", "KNNR", "1.0"))
for pre in ("E1", "E3", "TRANSE", "DISTMULT"):
    C("RISTRETTI", f"{pre} + kNN (0,25): ristretti - tutti (stessi punteggi)", ("S56", pre + "R", "0.25"), ("S56", pre, "0.25"))
# CONTROLLO CANDIDATI RISTRETTI PER GLI EPISODI (blocco S56): prefisso ...R = lista ristretta
for lam in ("0.0", "0.25", "G"):
    for K in ("E1", "E3"):
        for v in ("V2", "V3", "V23"):
            C("RISTRETTI EPISODI", f"{v} su {K} - base, lista ristretta (lambda {lam})", ("S56", f"{K}{v}R", lam), ("S56", f"{K}baseR", lam))
    for v in ("V2p25", "V2p75"):
        C("RISTRETTI EPISODI", f"V2 dose {v[2:]} su E3 - base, lista ristretta (lambda {lam})", ("S56", f"E3{v}R", lam), ("S56", "E3baseR", lam))
    C("RISTRETTI EPISODI", f"E3 V2 - E1 base, lista ristretta (lambda {lam})", ("S56", "E3V2R", lam), ("S56", "E1baseR", lam))
    C("RISTRETTI EPISODI", f"E3 V2 - E1 V2, lista ristretta (lambda {lam})", ("S56", "E3V2R", lam), ("S56", "E1V2R", lam))
for lam in ("0.25", "G"):
    for v in ("base", "V2", "V3", "V23"):
        C("RISTRETTI EPISODI", f"E3 {v} + kNN - kNN solo, lista ristretta (lambda {lam})", ("S56", f"E3{v}R", lam), ("S56", "KNNR", "1.0"))
TEMI = os.environ.get("TESI_TEMI")      # es. TESI_TEMI=ENSEMBLE per stampare solo quei confronti
if TEMI: CMP = [c for c in CMP if c[0] in TEMI.split(",")]
SUF = ("_" + TEMI.replace(",", "_").replace(" ", "_").lower()) if TEMI else ""
USED = {(a[0], a[1]) for _, _, a, b in CMP} | {(b[0], b[1]) for _, _, a, b in CMP}
# ---------------- valori assoluti ----------------
def stat(rr, pn, m, au):
    v = dict(MRR=rr[m].mean(), H10=(rr[m] >= 0.1).mean())
    v["AUROC"] = auroc(pn[0][m], pn[1][m]) if (au and pn is not None) else np.nan
    return v
ABS = []
print("\n================ VALORI ASSOLUTI (MRR | AUROC), righe impilate dei 5 fold ================")
SHOW = ("0.0", "0.25", "G", "1.0")
for (block, pre, lam), (rr, pn) in sorted(REG.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
    if lam not in SHOW or (TEMI and (block, pre) not in USED): continue
    cells = []
    for g, m in DEFS.items():
        s = stat(rr, pn, m, g in AUDEFS); ABS.append(dict(blocco=block, modello=pre, lam=lam, definizione=g, **s))
        cells.append(f"{g}:{s['MRR']:.3f}" + (f"/{s['AUROC']:.3f}" if not np.isnan(s['AUROC']) else ""))
    print(f"{block} {pre:14s} lam={lam:5s} | " + " ".join(cells))
pd.DataFrame(ABS).to_csv(f"{OUT}/tabelle_cap5_assoluti{SUF}.csv", index=False)

# ---------------- rumore di addestramento (S01: modelli singoli, seed 0,1,2) ----------------
print("\n================ RUMORE TRA SEED (deviazione standard dell'MRR medio, modelli singoli, sola rete e kNN 0,25) ================")
for block, tag, L in GOOD:
    if block != "S01" or TEMI: continue
    for fam in ("E1", "E3"):
        for st in ("gnn", "ens025"):
            ks = [f"{fam}_s{s}_{st}_rr" for s in (0, 1, 2)]
            if not all(k in L[0] for k in ks): continue
            cells = []
            for g in (LOW, HIGH, "Low56", "Tutte"):
                v = [cat(L, k)[DEFS[g]].mean() for k in ks]; cells.append(f"{g}: {np.std(v, ddof=1):.4f} (media {np.mean(v):.3f})")
            print(f"  {fam} {st:6s} | " + " | ".join(cells))

ROWS = []
def metric_cell(name, A, B, m, g):
    (rA, pA), (rB, pB) = REG[A], REG[B]
    if name == "AUROC":
        if pA is None or pB is None or g not in AUDEFS: return "     n.d.     ", None
        obs = auroc(pA[0][m], pA[1][m]) - auroc(pB[0][m], pB[1][m]); bs = []
        for ix in PICK:
            sx = ix[m[ix]]
            if len(sx) > 10: bs.append(auroc(pA[0][sx], pA[1][sx]) - auroc(pB[0][sx], pB[1][sx]))
        lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
        nf = sum((auroc(pA[0][m & (FOLD == k)], pA[1][m & (FOLD == k)]) - auroc(pB[0][m & (FOLD == k)], pB[1][m & (FOLD == k)])) > 0 for k in range(5) if (m & (FOLD == k)).sum() > 10)
    else:
        sA = rA if name == "MRR" else (rA >= 0.1).astype(float); sB = rB if name == "MRR" else (rB >= 0.1).astype(float)
        d = sA - sB; obs = d[m].mean(); lo, hi = np.percentile(boot_mean(d, m), [2.5, 97.5]); nf = sum(d[m & (FOLD == k)].mean() > 0 for k in range(5) if (m & (FOLD == k)).any())
    return f"{obs:+.3f}[{lo:+.3f},{hi:+.3f}]{nf}/5", (obs, lo, hi, nf)
print("\n================ CONFRONTI: A - B [IC 95% per malattia] n_fold_positivi/5 ; metriche MRR | H@10 | AUROC ================")
last = None
for theme, lab, A, B in CMP:
    if theme != last: print(f"\n######## {theme} ########"); last = theme
    print(f"=== {lab} ===")
    for g, m in DEFS.items():
        cells = []
        for met in ("MRR", "H@10", "AUROC"):
            txt, res = metric_cell(met, A, B, m, g); cells.append(txt)
            if res: ROWS.append(dict(tema=theme, confronto=lab, definizione=g, righe=int(m.sum()), malattie=len(np.unique(DIS[m])), metrica=met, diff=res[0], lo=res[1], hi=res[2], fold_pos=res[3]))
        print(f"  {g:11s} n={int(m.sum()):6d} | " + " | ".join(cells))
pd.DataFrame(ROWS).to_csv(f"{OUT}/tabelle_cap5_long{SUF}.csv", index=False)
print(f"\nScritti {OUT}/tabelle_cap5_long{SUF}.csv e {OUT}/tabelle_cap5_assoluti{SUF}.csv")
print("Avvertenze: (1) l'IC per malattia NON include il rumore di addestramento (vedi sezione RUMORE); (2) nessuna correzione per confronti multipli; (3) lambda annidato: obiettivo (MRR o AUROC) mediato su Low<=5conn e High>5conn degli altri 4 fold, a parita' lambda piu' piccolo; (4) le righe sono ~2x le coppie distinte (ogni coppia compare due volte).")
