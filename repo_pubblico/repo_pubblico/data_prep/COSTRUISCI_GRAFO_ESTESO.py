# =====================================================================
# COSTRUISCE IL GRAFO "ESTESO": il grafo attuale + nuovi tipi di nodo di PrimeKG (solo CPU, nessun training)
#
# Idea: NON si toccano gli id dei nodi che ci sono gia'. I nuovi nodi ricevono id nuovi in fondo
# (num_nodes, num_nodes+1, ...) e le nuove relazioni ricevono id nuovi (13, 14, ...). Cosi' pos_train_local,
# pos_test_local, le embedding del testo (sulle malattie) e i gruppi Low/High restano validi cosi' come sono.
# Gli archi aggiunti NON sono archi farmaco-malattia: nessuna etichetta di test entra nel grafo.
#
# Uso (da terminale SSH):
#   conda activate tesi ; export TMPDIR=~/tesi/tmp
#   python ~/tesi/COSTRUISCI_GRAFO_ESTESO.py 2>&1 | tee ~/tesi/costruisci_grafo.txt                 # passo 1: senza anatomia
#   python ~/tesi/COSTRUISCI_GRAFO_ESTESO.py --tipi anatomy --tag anatomia 2>&1 | tee ~/tesi/costruisci_anatomia.txt   # passo 2 (dopo)
# Legge:  ~/tesi/data/kg.csv, ~/tesi/checkpoint_v4/graph_data.pt, ~/tesi/checkpoint_v4/node_id_map.json
# Scrive: ~/tesi/checkpoint_fullgraph/graph_data_<tag>.pt  (stesse chiavi di graph_data.pt, piu' alcune di servizio)
# =====================================================================
import os, json, argparse, collections
import numpy as np
import pandas as pd
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--tipi", default="biological_process,cellular_component,molecular_function,pathway,exposure",
                help="tipi di nodo da aggiungere, separati da virgola")
ap.add_argument("--tag", default="senza_anatomia")
ap.add_argument("--con-precedenti", default="", help="(facoltativo) percorso di un grafo esteso gia' costruito a cui aggiungere altri tipi")
args = ap.parse_args()

CUR = {"drug", "disease", "gene/protein", "effect/phenotype"}
NEW = [t.strip() for t in args.tipi.split(",") if t.strip()]
KG = os.path.expanduser("~/tesi/data/kg.csv")
D = os.path.expanduser("~/tesi/checkpoint_v4")
OUTD = os.path.expanduser("~/tesi/checkpoint_fullgraph")
os.makedirs(OUTD, exist_ok=True)
OUT = f"{OUTD}/graph_data_{args.tag}.pt"
print("Tipi da aggiungere:", NEW, "| file di uscita:", OUT)

# ---------- grafo attuale e mappa degli id ----------
gd = torch.load(args.con_precedenti or f"{D}/graph_data.pt", map_location="cpu", weights_only=False)
n0, r0 = int(gd["num_nodes"]), int(gd["num_relations"])
ei0, et0 = gd["edge_index_train"], gd["edge_type_train"]
print(f"Grafo di partenza: {n0} nodi, {r0} relazioni, {ei0.shape[1]} archi")
raw = json.load(open(f"{D}/node_id_map.json"))
fwd = {int(k): int(v) for k, v in raw.items()}                     # presunto: id originale -> id locale

# ---------- PrimeKG ----------
kg = pd.read_csv(KG, usecols=["relation", "x_index", "x_type", "y_index", "y_type"], low_memory=False)
kg = kg.astype({"x_index": "int64", "y_index": "int64"})
tipi_kg = sorted(set(kg.x_type) | set(kg.y_type))
bad = [t for t in NEW if t not in tipi_kg]
if bad:
    raise SystemExit(f"Tipi non presenti in kg.csv: {bad}. Disponibili: {tipi_kg}")

cur_orig = set(kg.loc[kg.x_type.isin(CUR), "x_index"]) | set(kg.loc[kg.y_type.isin(CUR), "y_index"])
# Il grafo attuale contiene solo una parte dei nodi dei 4 tipi di PrimeKG, quindi la mappa NON copre tutti: il
# controllo giusto e' che i valori siano esattamente gli id locali 0..num_nodes-1 e che le chiavi siano id di PrimeKG.
def mappa_valida(m):
    return len(m) == n0 and sorted(m.values()) == list(range(n0))

if mappa_valida(fwd):
    print("node_id_map.json: mappa id originale -> id locale, valida (valori = 0..%d)." % (n0 - 1))
else:
    inv = {v: k for k, v in fwd.items()}
    if mappa_valida(inv):
        fwd = inv
        print("node_id_map.json era id locale -> id originale: invertita.")
    else:
        raise SystemExit("node_id_map.json non e' una mappa 1-a-1 con gli id locali 0..num_nodes-1")
nel_grafo = sum(o in fwd for o in cur_orig)
print(f"Nodi dei 4 tipi attuali in PrimeKG: {len(cur_orig)} | presenti nel grafo attuale: {nel_grafo} ({nel_grafo / len(cur_orig):.3f})"
      " -> gli archi dei nuovi tipi verso i nodi mancanti vengono scartati")

# ---------- archi da aggiungere: almeno un estremo di tipo nuovo, l'altro attuale o nuovo ----------
ALLOWED = CUR | set(NEW)
sel = kg[(kg.x_type.isin(NEW) | kg.y_type.isin(NEW)) & kg.x_type.isin(ALLOWED) & kg.y_type.isin(ALLOWED)].copy()
print("Righe di kg.csv selezionate:", len(sel))
assert not (sel.relation.isin(["indication", "contraindication", "off-label use"])).any(), "ci sono archi farmaco-malattia: errore"

# nuovi nodi: id nuovi in fondo, ordinati per (tipo, id originale)
nodi_nuovi = pd.concat([sel[sel.x_type.isin(NEW)][["x_index", "x_type"]].rename(columns={"x_index": "o", "x_type": "t"}),
                        sel[sel.y_type.isin(NEW)][["y_index", "y_type"]].rename(columns={"y_index": "o", "y_type": "t"})]
                       ).drop_duplicates().sort_values(["t", "o"]).reset_index(drop=True)
nodi_nuovi["local"] = n0 + np.arange(len(nodi_nuovi))
new_loc = dict(zip(nodi_nuovi.o.values, nodi_nuovi.local.values))
print("Nodi aggiunti per tipo:\n", nodi_nuovi.groupby("t").size().to_string())

def locale(o, t):
    if t in NEW:
        return new_loc.get(o, -1)
    return fwd.get(o, -1)

xs = np.array([locale(o, t) for o, t in zip(sel.x_index.values, sel.x_type.values)], dtype=np.int64)
ys = np.array([locale(o, t) for o, t in zip(sel.y_index.values, sel.y_type.values)], dtype=np.int64)
ok = (xs >= 0) & (ys >= 0)
print(f"Archi senza corrispondenza in id locali (scartati): {int((~ok).sum())} su {len(ok)}")
sel, xs, ys = sel[ok], xs[ok], ys[ok]

# nuove relazioni: id nuovi in fondo, ordinati per nome
rel_nomi = sorted(sel.relation.unique())
rel_id = {r: r0 + i for i, r in enumerate(rel_nomi)}
rt = np.array([rel_id[r] for r in sel.relation.values], dtype=np.int64)
agg = pd.DataFrame({"x": xs, "y": ys, "r": rt}).drop_duplicates()
print("Relazioni aggiunte:", rel_id)
print("Archi aggiunti per relazione:\n", agg.groupby("r").size().rename(index={v: k for k, v in rel_id.items()}).to_string())

ei1 = torch.cat([ei0.long(), torch.tensor(np.stack([agg.x.values, agg.y.values]), dtype=torch.long)], dim=1)
et1 = torch.cat([et0.long(), torch.tensor(agg.r.values, dtype=torch.long)])
n1, r1 = n0 + len(nodi_nuovi), r0 + len(rel_nomi)
print(f"\nGrafo esteso: {n1} nodi (+{n1 - n0}), {r1} relazioni (+{r1 - r0}), {ei1.shape[1]} archi (+{ei1.shape[1] - ei0.shape[1]}, "
      f"{100 * (ei1.shape[1] / ei0.shape[1] - 1):.1f}%)")
assert int(ei1.max()) < n1 and int(et1.max()) < r1

out = dict(gd)
out.update({"edge_index_train": ei1, "edge_type_train": et1, "num_nodes": n1, "num_relations": r1,
            "added_types": NEW, "added_relations": rel_id,
            "new_nodes": nodi_nuovi.rename(columns={"o": "orig_index", "t": "type"}).to_dict("list")})
torch.save(out, OUT)
print("Salvato:", OUT, f"({os.path.getsize(OUT) / 1e6:.0f} MB)")
print("Controllo: pos_train_local e pos_test_local invariati:", out["pos_train_local"].shape, out["pos_test_local"].shape)
print("\nPROSSIMO PASSO: nel notebook caricare questo file al posto di graph_data.pt (num_nodes e num_relations vengono da qui).")
