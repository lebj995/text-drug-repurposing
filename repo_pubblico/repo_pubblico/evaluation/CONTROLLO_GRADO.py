# Controllo: da cosa sono fatte le definizioni di Low? (grado totale vs grado strutturale, archi farmaco-malattia). Solo CPU, nessun training.
# Uso (cartella ~/tesi, ambiente tesi):  python CONTROLLO_GRADO.py 2>&1 | tee ~/tesi/controllo_grado.txt
import os, glob, numpy as np, pandas as pd
ROOT = os.path.expanduser(os.environ.get("TESI_CV", "~/tesi/cv"))
D = [dict(np.load(f"{ROOT}/fold{k}/out_lam2/lam2score_fold{k}.npz")) for k in range(5)]
cat = lambda key: np.concatenate([d[key] for d in D])
DIS, TOT, DEG, GRP = cat("dis"), cat("tot"), cat("deg"), cat("grp")
df = pd.DataFrame(dict(dis=DIS, tot=TOT, deg=DEG, grp=GRP)).groupby("dis").agg(tot=("tot", "first"), deg=("deg", "first"), grp=("grp", "first"), righe=("tot", "size")).reset_index()
assert (pd.DataFrame(dict(dis=DIS, tot=TOT, deg=DEG)).groupby("dis").nunique() <= 1).all().all(), "tot/deg non costanti per malattia"
print(f"malattie valutate: {len(df)} | righe: {len(DIS)}")
print("\n=== 1. 'deg' (grado strutturale usato dal modello) contro 'tot' (grado totale del CSV), per malattia ===")
print("tot: mediana", df.tot.median(), "| deg: mediana", df.deg.median(), "| tot-deg: mediana", (df.tot - df.deg).median(), "min", (df.tot - df.deg).min(), "max", (df.tot - df.deg).max())
print("quota di malattie con deg == tot (nessuna differenza):", round(float((df.deg == df.tot).mean()), 3), "| con deg > tot (anomalo):", int((df.deg > df.tot).sum()))
print("Nota: 'deg' e' contato su edge_index (entrambe le direzioni): se la mediana di deg e' circa il doppio di quella di tot, vanno confrontati con attenzione.")
print("\n=== 2. Su quale grado e' definito il flag Low56 (grp == 0)? ===")
for nome, col in (("tot", df.tot), ("deg", df.deg)):
    lo, hi = col[df.grp == 0], col[df.grp == 1]
    print(f"  {nome}: Low (grp 0) min {lo.min()} mediana {lo.median()} max {lo.max()} | High (grp 1) min {hi.min()} mediana {hi.median()} max {hi.max()}")
    best = max(sorted(set(col)), key=lambda t: ((col <= t) == (df.grp == 0)).mean())
    print(f"     soglia che meglio separa il flag: {nome} <= {best}  -> accordo {((col <= best) == (df.grp == 0)).mean():.3f}")
print("  (se un grado separa il flag al 100%, il flag e' definito su quel grado)")
print("\n=== 3. Gruppo tot<=10: da cosa e' fatto? ===")
g = df[df.tot <= 10]
print(f"  malattie: {len(g)} | righe: {int(g.righe.sum())} | tot mediana {g.tot.median()} | deg mediana {g.deg.median()} | tot-deg mediana {(g.tot - g.deg).median()}")
print("  correlazione (Spearman) tra n. righe di test della malattia (cioe' n. farmaci noti) e tot, in tutte le malattie:", round(float(df[["righe", "tot"]].corr(method="spearman").iloc[0, 1]), 3), "| e con deg:", round(float(df[["righe", "deg"]].corr(method="spearman").iloc[0, 1]), 3))
print("  righe per malattia (n. coppie di test) -> mediana: tot<=10:", g.righe.median(), "| tutte:", df.righe.median(), "| B0 per deg (20% piu' basso):", df[df.deg <= df.deg.quantile(0.2)].righe.median())
print("\n=== 4. Sovrapposizione tra definizioni (malattie) ===")
b0 = df.deg <= df.deg.quantile(0.2)
print(f"  tot<=10 e Low56: {int(((df.tot <= 10) & (df.grp == 0)).sum())}/{int((df.tot <= 10).sum())} | tot<=10 e B0(approssimato su deg): {int(((df.tot <= 10) & b0).sum())}/{int((df.tot <= 10).sum())} | B0 e Low56: {int((b0 & (df.grp == 0)).sum())}/{int(b0.sum())}")
if os.path.exists(os.path.expanduser("~/tesi")):
    for p in glob.glob(os.path.expanduser("~/tesi/**/primekg_mondo_disease_dataset.csv"), recursive=True)[:1]:
        c = pd.read_csv(p); print("\n=== 5. CSV originale:", p, "===")
        cols = [x for x in ("total_degree", "degree_to_drug", "degree_to_gene_protein", "degree_to_effect_phenotype", "has_positive_drug", "low_degree") if x in c]
        print("  colonne trovate:", cols)
        if {"total_degree", "has_positive_drug"} <= set(c):
            h = c[c.has_positive_drug.astype(bool)]
            print("  malattie con farmaco positivo:", len(h), "| mediana total_degree:", h.total_degree.median())
            if "low_degree" in c:
                print("  low_degree == (total_degree <= mediana tra le malattie con farmaco)? accordo:", round(float(((h.total_degree <= h.total_degree.median()) == h.low_degree.astype(bool)).mean()), 3))
            if "degree_to_drug" in c:
                s = h.total_degree - h.degree_to_drug
                print("  tra le malattie con farmaco: degree_to_drug mediano", h.degree_to_drug.median(), "| quota di total_degree che sono archi verso farmaci: mediana", round(float((h.degree_to_drug / h.total_degree).median()), 3))
                print("  tot<=10: malattie", int((h.total_degree <= 10).sum()), "| di cui senza archi farmaco-malattia:", int(((h.total_degree <= 10) & (h.degree_to_drug == 0)).sum()), "| struttura (tot - farmaci) mediana:", float(s[h.total_degree <= 10].median()))
