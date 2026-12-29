# VERIFICA_RIST4.py -- controllo di integrita' CRITERIO A (versione a due lati) su tutti i file di GENERA_RIST4.py.
# Solo CPU. Uso:  python VERIFICA_RIST4.py 2>&1 | tee ~/tesi/verifica_rist4.txt
#
# PERCHE' SERVE OLTRE AL CONTROLLO STAMPATO NEL NOTEBOOK. Dentro il notebook le righe da escludere sono individuate
# con il solo `par` della run NUOVA (quante candidate sono in pareggio esatto col bersaglio). Ma il pareggio e' una
# proprieta' della COPPIA di run: se il pareggio c'era nel RIFERIMENTO e si e' rotto nella run nuova, la riga ha
# par == 0 nella nuova e il test a un lato non la riconosce. Si vede dal rango: un rango semi-intero (x,5) nasce
# sempre dalla correzione 1/(1+gt+eq/2) con eq dispari. Qui l'esclusione guarda ENTRAMBE le run:
#     in_parita(riga) = (par_nuovo > 0) oppure rango_nuovo semi-intero oppure rango_riferimento semi-intero
# La tolleranza del test semi-intero e' RELATIVA perche' rr e' salvato in float32: l'errore assoluto su 1/rr cresce
# col rango (1,2e-04 a rango 1900), quindi una soglia fissa classificherebbe come semi-interi dei ranghi interi.
#
# CRITERIO A, tre condizioni insieme, per ogni coppia (modello, lambda) e per ogni fold:
#   (i)   scarto massimo su una singola query < 0,005 sulle righe NON in parita' (esclusione per proprieta', non per esito);
#   (ii)  |differenza dell'MRR aggregato| < 1e-4;
#   (iii) sulle righe in parita' il rango non si sposta di piu' di una posizione piena.
import os, numpy as np

ROOT = os.path.expanduser("~/tesi/cv")
SOGLIA, SOGLIA_MRR, MAX_SPOST = 0.005, 1e-4, 1.0

REF = {  # blocco -> famiglia -> file di riferimento (con {k})
    "S34": {f"{K}{v}": "out_epi/episcore_%s_fold{k}.npz" % K for K in ("E1", "E3") for v in ("V1", "V2", "V3")},
    "S56": dict({f"{K}{v}": "out_epi2/episcore2_%s_fold{k}.npz" % K
                 for K in ("E1", "E3") for v in ("V2", "V3", "V23")},
                **{f"E3{v}": "out_epi3/episcore3_E3_%s_fold{k}.npz" % v for v in ("V2p25", "V2p75")}),
}


def semi_intero(rr):
    """rango semi-intero = la correzione di parita' era attiva in quella run"""
    rank = 1.0 / rr.astype(np.float64)
    return np.abs(rank - np.round(rank)) > np.maximum(1e-6, 1e-5 * rank)


def in_parita(par_nuovo, rr_nuovo, rr_rif):
    return (par_nuovo > 0) | semi_intero(rr_nuovo) | semi_intero(rr_rif)


print("CONTROLLO DI INTEGRITA' -- criterio A a due lati, lista STANDARD, lambda 0 e 0,25")
print(f"soglie: |diff| singola query < {SOGLIA} sulle righe pulite | |d(MRR)| < {SOGLIA_MRR} | spostamento di rango <= {MAX_SPOST}\n")
tot = righe = inpar_tot = diff_tot = 0
peggio_pul = peggio_mrr = peggio_sp = 0.0
sporche_che_differiscono = []
esiti = {}
for blocco, fams in REF.items():
    print("=" * 118)
    print(f"blocco {blocco}")
    print("=" * 118)
    for fam in sorted(fams):
        for lam in ("0.0", "0.25"):
            dp = dm = ds = 0.0; np_ = nd = nr = 0
            for k in range(5):
                nf = f"{ROOT}/fold{k}/out_rist4_{blocco}/rist4score_{blocco}_fold{k}.npz"
                rf = f"{ROOT}/fold{k}/" + fams[fam].format(k=k)
                n = np.load(nf); r = np.load(rf)
                a, b, par = n[f"{fam}_l{lam}_rr"], r[f"{fam}_l{lam}_rr"], n[f"{fam}_l{lam}_par"]
                ip = in_parita(par, a, b); pul = ~ip
                dp = max(dp, float(np.abs(a[pul] - b[pul]).max()) if pul.any() else 0.0)
                dm = max(dm, float(abs(a.mean() - b.mean())))
                if ip.any():
                    ds = max(ds, float(np.abs(1.0 / a[ip].astype(np.float64) - 1.0 / b[ip].astype(np.float64)).max()))
                d = a != b
                # le righe che differiscono SENZA parita' su nessuno dei due lati devono passare da sole
                s = d & pul
                if s.any():
                    sporche_che_differiscono.append((blocco, fam, lam, k, int(s.sum()), float(np.abs(a[s] - b[s]).max())))
                np_ += int(ip.sum()); nd += int(d.sum()); nr += len(a)
            ok = (dp < SOGLIA) and (dm < SOGLIA_MRR) and (ds <= MAX_SPOST + 1e-9)
            esiti[(blocco, fam, lam)] = ok
            tot += 1; righe += nr; inpar_tot += np_; diff_tot += nd
            peggio_pul = max(peggio_pul, dp); peggio_mrr = max(peggio_mrr, dm); peggio_sp = max(peggio_sp, ds)
            print(f"  {fam:9s} lambda {lam:5s} | in parita' {np_:4d}/{nr} | differenti {nd:4d}"
                  f" | max |diff| pulite {dp:.2e} | d(MRR) {dm:.2e} | spostamento {ds:.2f} | {'OK' if ok else 'FUORI SOGLIA'}")
    print()

print("=" * 118)
print(f"{tot} confronti (modello x lambda, 5 fold ciascuno) su {righe} righe")
print(f"righe in parita' su uno dei due lati: {inpar_tot} ({100*inpar_tot/righe:.3f}%) | righe che differiscono: {diff_tot} ({100*diff_tot/righe:.3f}%)")
print(f"peggior caso: max |diff| righe pulite {peggio_pul:.2e} | max |d(MRR)| {peggio_mrr:.2e} | max spostamento di rango {peggio_sp:.2f}")
if sporche_che_differiscono:
    print(f"\nrighe che differiscono SENZA parita' su nessuno dei due lati (devono passare da sole sotto {SOGLIA}):")
    for blocco, fam, lam, k, m, d in sporche_che_differiscono:
        print(f"  {blocco} {fam:9s} lambda {lam:5s} fold {k}: {m:3d} righe, max |diff| {d:.2e} -> {'OK' if d < SOGLIA else 'FUORI SOGLIA'}")
else:
    print("\nnessuna riga differisce al di fuori delle righe in parita'")
print()
if all(esiti.values()):
    print("CONTROLLO DI INTEGRITA' RIST4: SUPERATO su tutti i confronti")
else:
    bad = [f"{b} {f} lambda {l}" for (b, f, l), v in esiti.items() if not v]
    raise SystemExit("CONTROLLO DI INTEGRITA' RIST4: FALLITO su " + "; ".join(bad))
