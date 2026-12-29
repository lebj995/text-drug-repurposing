# Uso (cartella ~/tesi, ambiente tesi):  python CONTROLLO_DOPPIO.py 2>&1 | tee ~/tesi/controllo_doppio.txt
import os, json, numpy as np, pandas as pd, torch
D = os.path.expanduser("~/tesi/checkpoint_v4")
g = torch.load(f"{D}/graph_data.pt", map_location="cpu", weights_only=False)
ei, et = g["edge_index_train"].numpy(), g["edge_type_train"].numpy()
N = int(g["num_nodes"])
rel = json.load(open(f"{D}/relation_id_map.json")); nmap = {int(k): v for k, v in json.load(open(f"{D}/node_id_map.json")).items()}
dd = [rel[r] for r in ("indication", "off-label use", "contraindication") if r in rel]
keep = ~np.isin(et, dd); u, v, t = ei[0, keep], ei[1, keep], et[keep]
print(f"archi non farmaco-malattia nel grafo di training (fold 0): {len(u)} | relazioni: {len(np.unique(t))}")
# 1) com'e' memorizzato ogni arco: c'e' anche quello inverso?
key = u.astype(np.int64) * N + v
revkey = v.astype(np.int64) * N + u
has_rev = np.isin(revkey, key)
print(f"quota di archi (u,v) che hanno anche (v,u): {has_rev.mean():.3f}   <- vicino a 1 = ogni arco e' memorizzato in DUE direzioni")
# 2) gradi di ogni malattia, in tre modi
df = pd.read_csv(f"{D}/primekg_mondo_disease_dataset.csv")
loc = np.array([nmap[i] for i in df["node_index"] if i in nmap]); df = df[df["node_index"].isin(nmap.keys())].reset_index(drop=True)
stored = np.bincount(u, minlength=N) + np.bincount(v, minlength=N)          # come NODE_DEG: uscenti + entranti
outd = np.bincount(u, minlength=N)
a, b = np.minimum(u, v).astype(np.int64), np.maximum(u, v).astype(np.int64)
pairs = np.unique(a * N + b)                                                # archi non orientati, unici (ignora il tipo)
uniq = np.bincount(pairs // N, minlength=N) + np.bincount(pairs % N, minlength=N)
S, O, U = stored[loc], outd[loc], uniq[loc]
print("\nMediana per malattia: grado salvato (usc.+entr.) =", np.median(S), "| solo uscenti =", np.median(O), "| vicini distinti (non orientato) =", np.median(U))
print("Rapporto mediano salvato / vicini distinti =", np.median(S[U > 0] / U[U > 0]), " (2,0 = ogni arco contato due volte)")
for thr in (4, 10):
    print(f"\nSoglia 'deg <= {thr}' sul grado SALVATO: {int((S <= thr).sum())} malattie. "
          f"Sui vicini distinti: <= {thr}: {int((U <= thr).sum())}, <= {thr // 2}: {int((U <= thr // 2).sum())}")
# 3) confronto con il grado del CSV (senza farmaci)
if {"total_degree", "degree_to_drug"} <= set(df.columns):
    csv_struct = (df["total_degree"] - df["degree_to_drug"]).values
    ok = U > 0
    print(f"\nCSV (total_degree - degree_to_drug), mediana {np.median(csv_struct)} | rapporto mediano grado salvato / CSV-strutturale = {np.median(S[ok] / np.maximum(csv_struct[ok], 1)):.2f}"
          f" | rapporto vicini distinti / CSV-strutturale = {np.median(U[ok] / np.maximum(csv_struct[ok], 1)):.2f}")
print("\nLETTURA: se il rapporto salvato/vicini distinti e' 2,0, il grado salvato e' il DOPPIO del numero di collegamenti reali:\n"
      "'deg <= 10' salvato = al massimo 5 collegamenti veri, 'deg <= 4' = al massimo 2.")
