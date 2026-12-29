# =====================================================================
# COSTRUISCE IL GRAFO CON ARCHI MALATTIA-MALATTIA DAL TESTO (solo CPU, nessun training)
#
# Idea: per ogni malattia si cercano le k malattie piu' simili per TESTO (coseno sugli embedding SapBERT-PCA128 gia' calcolati,
# stessi usati dal kNN e da E3) e si aggiunge un arco tra le due, in entrambe le direzioni, con UNA relazione nuova
# ("text_similar", id = 13). Cosi' una malattia rara con pochi collegamenti riceve messaggi dalle malattie simili, che
# hanno farmaci collegati. Gli id dei nodi e delle relazioni esistenti NON cambiano (pos_train_local, pos_test_local,
# gruppi Low/High restano validi). Nessuna etichetta (arco farmaco-malattia) entra negli archi nuovi: solo testo.
#
# Uso (da terminale SSH):  conda activate tesi ; export TMPDIR=~/tesi/tmp
#   python ~/tesi/COSTRUISCI_ARCHI_TESTO.py --k 5 10 --annot 5 10 2>&1 | tee ~/tesi/costruisci_archi_testo2.txt
#   (variante A: vicini tra tutte le malattie, archi nei due sensi -> graph_data_k<K>.pt;
#    variante B: vicini solo tra le malattie di training CON farmaci noti, arco dal vicino alla malattia -> graph_data_a<K>.pt;
#    variante C (--annot-low K): come B ma solo verso le malattie a basso grado -> graph_data_c<K>.pt)
# Legge:  ~/tesi/checkpoint_v4/{graph_data.pt, sapbert_embeddings.pt, primekg_mondo_disease_dataset.csv, node_id_map.json, train_test_sets.json}
# Scrive: ~/tesi/checkpoint_txtedges/graph_data_k<K>.pt  (stesse chiavi di graph_data.pt)
# =====================================================================
import os, json, argparse
import numpy as np, pandas as pd, torch, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, nargs="*", default=[], help="variante A: k vicini piu' simili tra TUTTE le malattie, archi nei due sensi")
ap.add_argument("--annot", type=int, nargs="*", default=[], help="variante B: k vicini piu' simili tra le sole malattie di TRAINING con farmaci noti, arco dal vicino alla malattia")
ap.add_argument("--annot-low", type=int, nargs="*", default=[], help="variante C: come B, ma gli archi arrivano SOLO alle malattie a basso grado (flag low_degree, osservabile al momento della predizione)")
args = ap.parse_args()
D = os.path.expanduser("~/tesi/checkpoint_v4")
OUTD = os.path.expanduser("~/tesi/checkpoint_txtedges"); os.makedirs(OUTD, exist_ok=True)

gd = torch.load(f"{D}/graph_data.pt", map_location="cpu", weights_only=False)
n0, r0 = int(gd["num_nodes"]), int(gd["num_relations"])
ei0, et0 = gd["edge_index_train"].long(), gd["edge_type_train"].long()
print(f"Grafo di partenza: {n0} nodi, {r0} relazioni, {ei0.shape[1]} archi")
ds = pd.read_csv(f"{D}/primekg_mondo_disease_dataset.csv")
node_id_map = {int(k): int(v) for k, v in json.load(open(f"{D}/node_id_map.json")).items()}
sp = torch.load(f"{D}/sapbert_embeddings.pt", map_location="cpu", weights_only=False)
assert (np.asarray(sp["node_index"]) == ds["node_index"].values).all(), "ordine delle malattie diverso"
SAP = torch.as_tensor(sp["sapbert_128"], dtype=torch.float32)
tts = json.load(open(f"{D}/train_test_sets.json"))
train_set, test_set = set(tts["train_set"]), set(tts["test_set"])

# malattie con testo (stessa condizione di build_text_table nel notebook)
rows, loc, vec = [], [], []
txt = ds["text"].fillna("").values
for i, orig in enumerate(ds["node_index"].values):
    if int(orig) in node_id_map and txt[i].strip() != "":
        rows.append(i); loc.append(node_id_map[int(orig)]); vec.append(SAP[i])
loc = np.array(loc); V = F.normalize(torch.stack(vec), dim=1)
N = len(loc)
print(f"Malattie con testo e presenti nel grafo: {N}")
names = ds["node_name"].values if "node_name" in ds.columns else None

pos_tr = gd["pos_train_local"]; pos_tr = pos_tr.numpy() if hasattr(pos_tr, "numpy") else np.asarray(pos_tr)
dis_with_drugs = set(int(x) for x in pos_tr[1])                        # malattie di training con almeno un farmaco noto
local_of_orig = lambda s: set(node_id_map[o] for o in s if o in node_id_map)
test_loc, train_loc = local_of_orig(test_set), local_of_orig(train_set)
low_loc = set(node_id_map[int(o)] for o in ds.loc[ds["low_degree"], "node_index"].values if int(o) in node_id_map)

Kmax = max(args.k) if args.k else 1
top_idx = torch.empty(N, Kmax, dtype=torch.long); top_sim = torch.empty(N, Kmax)
with torch.no_grad():
    for s0 in range(0, N, 2048):
        sl = slice(s0, min(N, s0 + 2048))
        S = V[sl] @ V.T
        S[torch.arange(S.shape[0]), torch.arange(sl.start, sl.stop)] = -2.0       # niente archi verso se stessi
        v, ix = S.topk(Kmax, dim=1)
        top_idx[sl], top_sim[sl] = ix, v
print("similarita' media del vicino 1 / 5 / 10:", [float(top_sim[:, j].mean()) for j in (0, min(4, Kmax - 1), Kmax - 1)])

for K in (args.k if args.k else []):
    a = np.repeat(np.arange(N), K); b = top_idx[:, :K].reshape(-1).numpy()
    src, dst = loc[a], loc[b]
    und = np.unique(np.stack([np.minimum(src, dst), np.maximum(src, dst)], 1), axis=0)     # coppie non orientate, senza doppioni
    new = np.concatenate([und, und[:, ::-1]], 0).T                                          # entrambe le direzioni
    ei1 = torch.cat([ei0, torch.tensor(new, dtype=torch.long)], dim=1)
    et1 = torch.cat([et0, torch.full((new.shape[1],), r0, dtype=torch.long)])
    r1 = r0 + 1
    assert int(ei1.max()) < n0 and int(et1.max()) < r1
    # statistiche
    deg_txt = np.bincount(new[1], minlength=n0)
    mutual = (len(a) - len(und)) / len(a)
    print("\n" + "=" * 90 + f"\nk = {K}: coppie non orientate {len(und)} | archi aggiunti {new.shape[1]} (+{100 * new.shape[1] / ei0.shape[1]:.1f}% sugli archi) "
          f"| quota di vicini reciproci {mutual:.2f}\nvicini di testo per malattia: min/mediana/max = {deg_txt[loc].min()}/{int(np.median(deg_txt[loc]))}/{deg_txt[loc].max()}")
    def quota_utili(group):
        tot = utili = 0
        for j, l in enumerate(loc):
            if l in group:
                nb = loc[top_idx[j, :K].numpy()]
                tot += len(nb); utili += sum(int(x) in dis_with_drugs for x in nb)
        return utili / max(tot, 1), tot
    for nome, grp in (("malattie di TEST", test_loc), ("malattie di test Low (rare)", test_loc & low_loc), ("malattie di training", train_loc)):
        q, tot = quota_utili(grp)
        print(f"  {nome:<30}: quota di vicini che sono malattie di TRAINING con farmaci noti = {q:.2f} (su {tot} vicini)")
    if names is not None:
        for j in np.random.default_rng(0).choice([j for j, l in enumerate(loc) if l in (test_loc & low_loc)], 3, replace=False):
            print(f"  esempio (test, rara): {names[rows[j]]}  ->  " + "; ".join(f"{names[rows[x]]} ({float(top_sim[j, t]):.2f})" for t, x in enumerate(top_idx[j, :min(K, 5)].tolist())))
    out = dict(gd); out.update({"edge_index_train": ei1, "edge_type_train": et1, "num_relations": r1,
                                "added_relations": {"text_similar": r0}, "text_edges_k": K})
    path = f"{OUTD}/graph_data_k{K}.pt"; torch.save(out, path)
    print(f"Salvato: {path} ({os.path.getsize(path) / 1e6:.0f} MB) | nodi {n0}, relazioni {r1}, archi {ei1.shape[1]}")
# ---------- VARIANTE B: vicini scelti solo tra le malattie di training con farmaci noti ----------
ann_loc = np.array(sorted(int(l) for l in loc if int(l) in dis_with_drugs))
pos_in = {int(l): i for i, l in enumerate(loc)}
ann_rows = np.array([pos_in[int(l)] for l in ann_loc])
col_of = {int(l): c for c, l in enumerate(ann_loc)}
self_col = np.array([col_of.get(int(l), -1) for l in loc])
VA = V[ann_rows]
for K, only_low, pref in [(k, False, "a") for k in args.annot] + [(k, True, "c") for k in args.annot_low]:
    srcs, dsts, simsK = [], [], []
    with torch.no_grad():
        for s0 in range(0, N, 2048):
            S = V[s0:s0 + 2048] @ VA.T
            sc = self_col[s0:s0 + 2048]; r = np.where(sc >= 0)[0]
            S[torch.tensor(r), torch.tensor(sc[r])] = -2.0                      # niente arco verso se stessi
            v, ix = S.topk(K, dim=1)
            srcs.append(ann_loc[ix.numpy()].reshape(-1)); dsts.append(np.repeat(loc[s0:s0 + 2048], K)); simsK.append(v)
    simsK = torch.cat(simsK)
    e = np.unique(np.stack([np.concatenate(srcs), np.concatenate(dsts)], 1), axis=0).T     # arco: vicino con farmaci -> malattia
    if only_low:
        e = e[:, np.isin(e[1], np.array(sorted(low_loc)))]                                  # solo verso le malattie a basso grado
        print(f"  [variante C] archi solo verso le {len(low_loc)} malattie a basso grado")
    ei1 = torch.cat([ei0, torch.tensor(e, dtype=torch.long)], dim=1)
    et1 = torch.cat([et0, torch.full((e.shape[1],), r0, dtype=torch.long)])
    r1 = r0 + 1
    assert int(ei1.max()) < n0 and int(et1.max()) < r1
    print("\n" + "=" * 90 + f"\nVARIANTE {'C (solo basso grado)' if only_low else 'B'} (vicini solo tra le {len(ann_loc)} malattie di training con farmaci), k = {K}: archi aggiunti {e.shape[1]} (+{100 * e.shape[1] / ei0.shape[1]:.1f}% sugli archi)")
    print(f"  similarita' media del vicino 1 / ultimo: {float(simsK[:, 0].mean()):.3f} / {float(simsK[:, -1].mean()):.3f}  (variante A, vicino 1: {float(top_sim[:, 0].mean()) if args.k else float('nan'):.3f})")
    for nome, grp in (("malattie di TEST", test_loc), ("malattie di test Low (rare)", test_loc & low_loc)):
        js = [j for j, l in enumerate(loc) if l in grp]
        print(f"  {nome:<30}: similarita' media del vicino 1 = {float(simsK[js, 0].mean()):.3f} | del vicino {K} = {float(simsK[js, -1].mean()):.3f} (n={len(js)})")
    if names is not None:
        # esempi: ricalcolo dei vicini per 3 malattie rare di test
        for j in np.random.default_rng(0).choice([j for j, l in enumerate(loc) if l in (test_loc & low_loc)], 3, replace=False):
            sj = (V[j] @ VA.T); 
            if self_col[j] >= 0: sj[self_col[j]] = -2.0
            vv, ii = sj.topk(min(K, 5))
            print(f"  esempio (test, rara): {names[rows[j]]}  ->  " + "; ".join(f"{names[rows[ann_rows[c]]]} ({float(x):.2f})" for x, c in zip(vv.tolist(), ii.tolist())))
    out = dict(gd); out.update({"edge_index_train": ei1, "edge_type_train": et1, "num_relations": r1,
                                "added_relations": {"text_similar_annot": r0}, "text_edges_annot_k": K, "text_edges_only_low": only_low})
    path = f"{OUTD}/graph_data_{pref}{K}.pt"; torch.save(out, path)
    print(f"Salvato: {path} ({os.path.getsize(path) / 1e6:.0f} MB) | nodi {n0}, relazioni {r1}, archi {ei1.shape[1]}")
print("\nControllo: pos_train_local e pos_test_local invariati:", gd["pos_train_local"].shape, gd["pos_test_local"].shape)
