# ANALISI_RIST3.py -- analisi del controllo "candidati ristretti" esteso ai tre blocchi di seed, griglia di lambda estesa.
# Solo CPU, nessun addestramento: legge i .npz prodotti da GENERA_RIST3.py / lancia_rist3.py.
#
# Uso (cartella ~/tesi, ambiente tesi):
#     python ANALISI_RIST3.py 2>&1 | tee ~/tesi/ristretti3.txt
#
# COSA PRODUCE
#   A. controllo di integrita' riassunto per blocco e fold (lista standard contro i punteggi gia' pubblicati);
#   B. MRR con lista RISTRETTA per E1 ed E3, lambda 0 e 0,25, su Low / High / Tutte;
#   C. differenza appaiata E3 - E1, IC 95% bootstrap per malattia (1.000 ripetizioni), n. fold su 5 con differenza > 0;
#   D. differenza E3+kNN meno kNN da solo, su Low e High, stessi intervalli;
#   E. lambda scelto dalla selezione annidata sulla griglia ESTESA, per fold, con i DUE obiettivi tenuti separati e marcati:
#        [STRUTT] obiettivo (MRR_deg<=10 + MRR_deg>10)/2   <- definizione principale della tesi, quella da usare
#        [LOW56]  obiettivo (MRR_Low56 + MRR_High56)/2     <- definizione delle analisi precedenti, solo per confronto
#      sia sulla lista ristretta sia sulla lista standard.
#   F. le righe "nested" dei blocchi S34 e S56 sulla lista STANDARD rigenerate con l'obiettivo strutturale, dai .npz
#      gia' salvati (out_lam2, out_epi2, out_epi3, out_base): servono a rendere uniforme tutto il capitolo.
#
# GRUPPI: invariati rispetto a TABELLE_CAP5.py. Low = grado STRUTTURALE <= 10 archi orientati (= al massimo 5
# collegamenti); High = il resto. Sensibilita': deg<=4 e la fascia B0. Qui non si ridefinisce niente.
#
# S01 e' stato girato prima che esistesse la selezione annidata: per quel blocco si riportano SOLO lambda 0 e 0,25
# e la selezione annidata viene saltata (vedi SALTA_NESTED).
import os, re, numpy as np, pandas as pd

ROOT = os.path.expanduser(os.environ.get("TESI_CV", "~/tesi/cv"))
OUT = os.path.expanduser(os.environ.get("TESI_OUT", "~/tesi"))
NB = 1000
BLOCCHI = ("S01", "S34", "S56")
SALTA_NESTED = {"S01"}          # griglia non confrontabile: quel blocco precede la selezione annidata
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)


def loadnpz(dirn, pat):
    L = []
    for k in range(5):
        p = f"{ROOT}/fold{k}/{dirn}/" + pat.format(k=k)
        if not os.path.exists(p): return None
        L.append(dict(np.load(p)))
    return L


cat = lambda L, key: np.concatenate([d[key] for d in L])

# ---------------- caricamento dei nuovi punteggi ----------------
RIST = {}
for b in BLOCCHI:
    L = loadnpz(f"out_rist3_{b}", f"rist3score_{b}_fold{{k}}.npz")
    if L is None: print(f"[manca] out_rist3_{b}: blocco saltato"); continue
    RIST[b] = L
if not RIST: raise SystemExit("nessun blocco disponibile: eseguire prima lancia_rist3.py")

R0 = RIST[sorted(RIST)[0]]
FOLD, DIS, TOT, GRP, DEG = [cat(R0, x) for x in ("fold", "dis", "tot", "grp", "deg")]
for b, L in RIST.items():
    for k in range(5):
        for key in ("drug", "dis", "grp"):
            assert np.array_equal(R0[k][key], L[k][key]), f"righe non allineate: blocco {b}, fold {k}, {key}"
GRID = list(R0[0]["grid"])
NCAND = R0[0]["ncand"]

# ---------------- definizioni dei gruppi (identiche a TABELLE_CAP5.py) ----------------
edges = np.quantile(np.log1p(DEG), np.linspace(0, 1, 6))
band = np.clip(np.searchsorted(edges[1:-1], np.log1p(DEG), side="right"), 0, 4)
LOW, HIGH = "Low<=5conn", "High>5conn"
DEFS = {LOW: DEG <= 10, HIGH: DEG > 10, "deg<=4": DEG <= 4, "B0": band == 0,
        "Low56": GRP == 0, "High56": GRP == 1, "Tutte": np.ones(len(DIS), bool)}

print("=" * 110)
print("CANDIDATI RISTRETTI, TRE BLOCCHI DI SEED, GRIGLIA DI LAMBDA ESTESA")
print("=" * 110)
print(f"blocchi disponibili: {', '.join(sorted(RIST))}")
print(f"griglia di lambda  : {GRID}")
print(f"candidati          : lista standard {int(NCAND[0])} | lista ristretta (per fold) " +
      ", ".join(str(int(RIST[sorted(RIST)[0]][k]['ncand'][1])) for k in range(5)))
print(f"righe {len(DIS)} | malattie {len(np.unique(DIS))}")
print("\ngruppi (invariati):")
for g in (LOW, HIGH, "deg<=4", "B0", "Low56", "Tutte"):
    m = DEFS[g]; print(f"  {g:11s} {len(np.unique(DIS[m])):6d} malattie {int(m.sum()):7d} righe")

# ---------------- bootstrap per malattia (stessa procedura di TABELLE_CAP5.py) ----------------
uniq = np.unique(DIS); inv = np.searchsorted(uniq, DIS); ND = len(uniq)
rng = np.random.default_rng(5001)
W = rng.multinomial(ND, np.ones(ND) / ND, size=NB).astype(float)


def boot_mean(d, m):
    S = np.bincount(inv[m], weights=d[m], minlength=ND)
    N = np.bincount(inv[m], minlength=ND).astype(float)
    den = W @ N; ok = den > 0
    return (W @ S)[ok] / den[ok]


def paired(d, m):
    """differenza appaiata: media osservata, IC 95% bootstrap per malattia, n. fold su 5 con differenza > 0"""
    obs = d[m].mean()
    lo, hi = np.percentile(boot_mean(d, m), [2.5, 97.5])
    nf = sum(d[m & (FOLD == k)].mean() > 0 for k in range(5) if (m & (FOLD == k)).any())
    return obs, lo, hi, nf


def fmt(t): return f"{t[0]:+.4f} [{t[1]:+.4f},{t[2]:+.4f}] {t[3]}/5"


# ---------------- A. controllo di integrita' ----------------
print("\n" + "=" * 110)
print("A. CONTROLLO DI INTEGRITA': lista STANDARD contro i punteggi gia' salvati (soglia 0,005 sulla singola query)")
print("=" * 110)
REFS = {
    "S01": ("out", "cvscore_fold{k}.npz", {"0.0": "{K}_k2_gnn_rr", "0.25": "{K}_k2_ens025_rr"}),
    "S34": ("out_lam2", "lam2score_fold{k}.npz", {"0.0": "{K}_l0.0_rr", "0.25": "{K}_l0.25_rr"}),
    "S56": ("out_epi2", "episcore2_{K}_fold{k}.npz", {"0.0": "{K}base_l0.0_rr", "0.25": "{K}base_l0.25_rr"}),
}
# CRITERIO A. Tre condizioni insieme, per ogni coppia (modello, lambda, fold):
#   (i)  max |diff| < 0,005 sulle righe con correzione di parita' INATTIVA;
#   (ii) |differenza dell'MRR aggregato| < 1e-4;
#   (iii) sulle righe in parita', spostamento di rango <= 1 posizione piena.
# L'esclusione al punto (i) e' definita dalla PROPRIETA' della riga, non dall'esito del confronto:
# si determina prima di guardare gli scarti e non dipende da essi.
#
# ATTENZIONE -- la parita' e' una proprieta' della COPPIA di esecuzioni, non di una sola. Un pareggio
# presente nel run di riferimento puo' essersi rotto in quello nuovo: la riga ha par == 0 da un lato e
# rango semi-intero dall'altro. Guardando il solo '_par' del run nuovo quelle righe finirebbero per
# sbaglio tra le "pulite". Si considera quindi in parita' una riga se, in ALMENO UNO dei due run,
# la correzione e' attiva: par > 0 nel run nuovo, oppure rango semi-intero in uno qualsiasi dei due
# (il rango semi-intero e' l'unica traccia osservabile nei file di riferimento, che non salvano '_par').
SOGLIA, SOGLIA_MRR, MAX_SPOST = 0.005, 1e-4, 1.0


def semi_intero(rr):
    """rango non intero: la correzione eq/2 e' attiva con un numero dispari di candidate in parita'.
    rr e' salvato in float32 (errore relativo ~6,6e-08), quindi l'errore assoluto sul rango 1/rr cresce
    col rango: al rango 1908 vale gia' 1,2e-04. Una tolleranza fissa segnalerebbe come semi-interi
    centinaia di ranghi interi. Si usa percio' una tolleranza RELATIVA, 1e-5 * rango (circa 150 volte
    il rumore di rappresentazione), che al rango massimo possibile (15.813) vale 0,16, ben sotto lo 0,5
    che separa un semi-intero dall'intero piu' vicino."""
    rank = 1.0 / rr.astype(np.float64)
    return np.abs(rank - np.round(rank)) > np.maximum(1e-6, 1e-5 * rank)


def in_parita(par_nuovo, rr_nuovo, rr_rif):
    return (par_nuovo > 0) | semi_intero(rr_nuovo) | semi_intero(rr_rif)
integro = {}
for b in sorted(RIST):
    dirn, pat, keys = REFS[b]
    peg_pul, peg_mrr, peg_spo, npar, ntot, nconf = 0.0, 0.0, 0.0, 0, 0, 0
    for K in ("E1", "E3"):
        for k in range(5):
            p = f"{ROOT}/fold{k}/{dirn}/" + pat.format(k=k, K=K)
            if not os.path.exists(p): print(f"  [riferimento assente] {b} {K} fold {k}: {p}"); continue
            r = np.load(p)
            for lam, kt in keys.items():
                key = kt.format(K=K)
                if key not in r: print(f"  [chiave assente] {b} {K} fold {k}: {key}"); continue
                a, bb = RIST[b][k][f"{K}_l{lam}_rr"], r[key]
                par = RIST[b][k][f"{K}_l{lam}_par"]
                pulite = ~in_parita(par, a, bb)
                if pulite.any(): peg_pul = max(peg_pul, float(np.abs(a[pulite] - bb[pulite]).max()))
                peg_mrr = max(peg_mrr, float(abs(a.mean() - bb.mean())))
                if (~pulite).any():
                    peg_spo = max(peg_spo, float(np.abs(1.0 / a[~pulite] - 1.0 / bb[~pulite]).max()))
                npar += int((~pulite).sum()); ntot += len(a); nconf += 1
    integro[b] = nconf > 0 and peg_pul < SOGLIA and peg_mrr < SOGLIA_MRR and peg_spo <= MAX_SPOST + 1e-9
    print(f"  {b}: {nconf} confronti | righe in parita' {npar}/{ntot} ({100*npar/max(ntot,1):.2f}%)")
    print(f"      (i) max |diff| righe pulite = {peg_pul:.2e} (<{SOGLIA}) | (ii) max d(MRR) = {peg_mrr:.2e} "
          f"(<{SOGLIA_MRR}) | (iii) max spostamento di rango in parita' = {peg_spo:.2f} (<={MAX_SPOST})")
    print(f"      -> " + ("SUPERATO" if integro[b] else "FALLITO <<< non usare i risultati di questo blocco"))
if not all(integro.values()):
    raise SystemExit("\nControllo di integrita' fallito: differenza tra blocchi attribuibile al codice, non ai seed. Fermarsi qui.")

# ---------------- B. MRR con lista ristretta ----------------
print("\n" + "=" * 110)
print("B. MRR con lista RISTRETTA (e, tra parentesi, lista standard) -- E1 ed E3, lambda 0 e 0,25")
print("=" * 110)
print(f"{'blocco':<7}{'modello':<6}{'lam':<7}" + "".join(f"{g:>26}" for g in (LOW, HIGH, "Tutte")))
ABS = []
for b in sorted(RIST):
    L = RIST[b]
    for K in ("E1", "E3"):
        for lam in ("0.0", "0.25"):
            cells = []
            for g in (LOW, HIGH, "Tutte"):
                m = DEFS[g]
                r_rist = cat(L, f"{K}R_l{lam}_rr")[m].mean()
                r_std = cat(L, f"{K}_l{lam}_rr")[m].mean()
                cells.append(f"{r_rist:.4f} ({r_std:.4f})")
                ABS.append(dict(blocco=b, modello=K, lam=lam, gruppo=g, MRR_ristretta=r_rist, MRR_standard=r_std))
            print(f"{b:<7}{K:<6}{lam:<7}" + "".join(f"{c:>26}" for c in cells))
    cells = []
    for g in (LOW, HIGH, "Tutte"):
        m = DEFS[g]
        r_rist = cat(L, "KNNR_l1.0_rr")[m].mean(); r_std = cat(L, "KNN_l1.0_rr")[m].mean()
        cells.append(f"{r_rist:.4f} ({r_std:.4f})")
        ABS.append(dict(blocco=b, modello="kNN", lam="solo", gruppo=g, MRR_ristretta=r_rist, MRR_standard=r_std))
    print(f"{b:<7}{'kNN':<6}{'solo':<7}" + "".join(f"{c:>26}" for c in cells))
pd.DataFrame(ABS).to_csv(f"{OUT}/rist3_assoluti.csv", index=False)

# ---------------- C. E3 - E1 appaiata ----------------
print("\n" + "=" * 110)
print("C. DIFFERENZA APPAIATA E3 - E1 [IC 95% bootstrap per malattia, 1.000 rip.] n_fold_positivi/5")
print("=" * 110)
CMP = []
for lista, suf in (("ristretta", "R"), ("standard", "")):
    print(f"\n-- lista {lista} --")
    print(f"{'blocco':<7}{'lam':<7}" + "".join(f"{g:>30}" for g in (LOW, HIGH, "Tutte")))
    for b in sorted(RIST):
        L = RIST[b]
        for lam in ("0.0", "0.25"):
            d = cat(L, f"E3{suf}_l{lam}_rr") - cat(L, f"E1{suf}_l{lam}_rr")
            cells = []
            for g in (LOW, HIGH, "Tutte"):
                t = paired(d, DEFS[g]); cells.append(fmt(t))
                CMP.append(dict(confronto="E3-E1", lista=lista, blocco=b, lam=lam, gruppo=g,
                                diff=t[0], lo=t[1], hi=t[2], fold_pos=t[3]))
            print(f"{b:<7}{lam:<7}" + "".join(f"{c:>30}" for c in cells))

# ---------------- D. E3+kNN meno kNN da solo ----------------
print("\n" + "=" * 110)
print("D. DIFFERENZA E3+kNN (lambda 0,25) MENO kNN DA SOLO [IC 95% bootstrap per malattia]")
print("=" * 110)
for lista, suf in (("ristretta", "R"), ("standard", "")):
    print(f"\n-- lista {lista} --")
    print(f"{'blocco':<7}{'modello':<10}" + "".join(f"{g:>30}" for g in (LOW, HIGH)))
    for b in sorted(RIST):
        L = RIST[b]
        knn = cat(L, f"KNN{suf}_l1.0_rr")
        for K in ("E3", "E1"):
            d = cat(L, f"{K}{suf}_l0.25_rr") - knn
            cells = []
            for g in (LOW, HIGH):
                t = paired(d, DEFS[g]); cells.append(fmt(t))
                CMP.append(dict(confronto=f"{K}+kNN - kNN", lista=lista, blocco=b, lam="0.25", gruppo=g,
                                diff=t[0], lo=t[1], hi=t[2], fold_pos=t[3]))
            print(f"{b:<7}{K + '+kNN':<10}" + "".join(f"{c:>30}" for c in cells))
pd.DataFrame(CMP).to_csv(f"{OUT}/rist3_confronti.csv", index=False)

# ---------------- E. selezione annidata, griglia estesa, due obiettivi marcati ----------------
OBIETTIVI = {"STRUTT": (LOW, HIGH), "LOW56": ("Low56", "High56")}


def nested_lambda(rr_of_lam, lams, glow, ghigh):
    """lambda scelto per ciascun fold sugli ALTRI 4 fold; pareggio risolto verso il lambda piu' piccolo"""
    def obj(l, rows):
        rr = rr_of_lam[l]
        return 0.5 * (rr[rows & DEFS[glow]].mean() + rr[rows & DEFS[ghigh]].mean())
    return [max(lams, key=lambda l: (round(obj(l, FOLD != k), 10), -float(l))) for k in range(5)]


def assemble(rr_of_lam, scelti):
    rr = np.empty(len(DIS))
    for k in range(5):
        r = FOLD == k; rr[r] = rr_of_lam[scelti[k]][r]
    return rr


print("\n" + "=" * 110)
print("E. SELEZIONE ANNIDATA DI LAMBDA SULLA GRIGLIA ESTESA (lambda scelto sugli altri 4 fold)")
print(f"   griglia = {GRID} | bordo superiore = {max(GRID)}")
print("   [STRUTT] = obiettivo (MRR_deg<=10 + MRR_deg>10)/2, definizione principale della tesi")
print("   [LOW56]  = obiettivo (MRR_Low56 + MRR_High56)/2, definizione delle analisi precedenti, solo per confronto")
print("=" * 110)
lams = [f"{l}" for l in GRID]
NESTED = []
for lista, suf in (("ristretta", "R"), ("standard", "")):
    print(f"\n-- lista {lista} --")
    print(f"{'blocco':<7}{'modello':<8}{'obiettivo':<10}{'lambda per fold':<40}{'al bordo?':<12}{'MRR Low':>10}{'MRR Tutte':>11}")
    for b in sorted(RIST):
        if b in SALTA_NESTED:
            print(f"{b:<7}{'--':<8}{'--':<10}{'(saltato: blocco precedente alla selezione annidata, solo lambda 0 e 0,25)':<40}")
            continue
        L = RIST[b]
        for K in ("E1", "E3"):
            rr_of_lam = {l: cat(L, f"{K}{suf}_l{l}_rr") for l in lams}
            for nome, (glow, ghigh) in OBIETTIVI.items():
                sel = nested_lambda(rr_of_lam, lams, glow, ghigh)
                rr = assemble(rr_of_lam, sel)
                bordo = sum(float(x) == max(GRID) for x in sel)
                NESTED.append(dict(lista=lista, blocco=b, modello=K, obiettivo=nome, lambda_per_fold=" ".join(sel),
                                   n_al_bordo=bordo, MRR_Low=rr[DEFS[LOW]].mean(), MRR_Tutte=rr.mean()))
                print(f"{b:<7}{K:<8}[{nome:<6}]  {' '.join(f'{x:>5}' for x in sel):<40}"
                      f"{str(bordo) + '/5 al bordo':<12}{rr[DEFS[LOW]].mean():>10.4f}{rr.mean():>11.4f}")

# ---------------- F. righe nested gia' pubblicate (lista standard), rigenerate con obiettivo strutturale ----------------
print("\n" + "=" * 110)
print("F. RIGHE 'NESTED' DEI BLOCCHI S34 e S56 SULLA LISTA STANDARD, dai .npz gia' salvati (griglia salvata, fino a 0,5)")
print("   rigenerate con i DUE obiettivi tenuti separati; i file vecchi non vengono toccati")
print("=" * 110)
VECCHIE = []
def add_src(block, tag, L):
    if L is not None: VECCHIE.append((block, tag, L))
add_src("S34", "lam2", loadnpz("out_lam2", "lam2score_fold{k}.npz"))
for K in ("E1", "E3"):
    add_src("S34", f"epi {K}", loadnpz("out_epi", f"episcore_{K}_fold{{k}}.npz"))
    add_src("S56", f"epi2 {K}", loadnpz("out_epi2", f"episcore2_{K}_fold{{k}}.npz"))
for V in ("V2p25", "V2p75"):
    add_src("S56", f"epi3 {V}", loadnpz("out_epi3", f"episcore3_E3_{V}_fold{{k}}.npz"))
for K in ("DISTMULT", "TRANSE", "RGCN"):
    add_src("S56", f"baseline {K}", loadnpz("out_base", f"basescore_{K}_base_fold{{k}}.npz"))

KEYRE = re.compile(r"^(.+)_l([0-9.]+)_rr$")
REGV, GRIDSV = {}, {}
for block, tag, L in VECCHIE:
    ok = all(np.array_equal(R0[k][key], L[k][key]) for k in range(5) for key in ("drug", "dis", "grp"))
    if not ok: print(f"  [righe non allineate, sorgente saltata] {block} {tag}"); continue
    for key in L[0]:
        m = KEYRE.match(key)
        if not m: continue
        pre, lam = m.group(1), m.group(2)
        if (block, pre, lam) in REGV: continue
        REGV[(block, pre, lam)] = cat(L, key); GRIDSV.setdefault((block, pre), set()).add(lam)

print(f"{'blocco':<7}{'modello':<14}{'obiettivo':<10}{'lambda per fold':<32}{'MRR Low':>10}{'MRR High':>10}{'MRR Tutte':>11}  uguali ai due obiettivi?")
for (block, pre) in sorted(GRIDSV):
    lv = sorted(GRIDSV[(block, pre)], key=float)
    if len(lv) < 6: continue
    rr_of_lam = {l: REGV[(block, pre, l)] for l in lv}
    sel = {}
    for nome, (glow, ghigh) in OBIETTIVI.items():
        sel[nome] = nested_lambda(rr_of_lam, lv, glow, ghigh)
    uguali = sel["STRUTT"] == sel["LOW56"]
    for nome in ("STRUTT", "LOW56"):
        rr = assemble(rr_of_lam, sel[nome])
        NESTED.append(dict(lista="standard (file gia' salvati)", blocco=block, modello=pre, obiettivo=nome,
                           lambda_per_fold=" ".join(sel[nome]), n_al_bordo=sum(float(x) == float(lv[-1]) for x in sel[nome]),
                           MRR_Low=rr[DEFS[LOW]].mean(), MRR_Tutte=rr.mean()))
        print(f"{block:<7}{pre:<14}[{nome:<6}]  {' '.join(f'{x:>5}' for x in sel[nome]):<32}"
              f"{rr[DEFS[LOW]].mean():>10.4f}{rr[DEFS[HIGH]].mean():>10.4f}{rr.mean():>11.4f}"
              + ("" if nome == "LOW56" else ("  si" if uguali else "  NO")))

pd.DataFrame(NESTED).to_csv(f"{OUT}/rist3_nested.csv", index=False)
print("\nScritti: rist3_assoluti.csv, rist3_confronti.csv, rist3_nested.csv")
