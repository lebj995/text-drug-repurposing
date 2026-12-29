# COSTRUISCI_TESTO_FARMACI.py -- embedding SapBERT del testo dei FARMACI (nome + descrizione DrugBank di PrimeKG)
# Uso (ambiente tesi, GPU libera):
#   conda activate tesi ; export TMPDIR=~/tesi/tmp
#   CUDA_VISIBLE_DEVICES=1 python ~/tesi/COSTRUISCI_TESTO_FARMACI.py 2>&1 | tee ~/tesi/testo_farmaci.txt
# Ricetta IDENTICA a quella delle malattie: SapBERT (stesso modello di sapbert_embeddings.pt), pooling CLS,
# max_length 64, PCA a 128 (random_state=42, niente whitening, niente L2 prima). La PCA e' calcolata sui FARMACI.
# Testo: "nome. nome. descrizione" se c'e' la descrizione, altrimenti "nome. nome" (come le malattie senza definizione).
# Scrive ~/tesi/data/drug_text_128.pt (node_index, sapbert_768, sapbert_128, model, max_length, has_description). Non tocca nient'altro.
import os, time, numpy as np, pandas as pd, torch
D = os.path.expanduser("~/tesi/checkpoint_v4"); KG = os.path.expanduser("~/tesi/data/kg.csv")
DF = os.path.expanduser("~/tesi/data/drug_features.tab"); OUT = os.path.expanduser("~/tesi/data/drug_text_128.pt")
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
MODEL = torch.load(f"{D}/sapbert_embeddings.pt", map_location="cpu", weights_only=False)["model"]
log("modello:", MODEL)
# nomi dei farmaci (kg.csv)
kg = pd.read_csv(KG, usecols=["x_index", "x_type", "x_name", "y_index", "y_type", "y_name"], low_memory=False)
a = kg[kg.x_type == "drug"][["x_index", "x_name"]].rename(columns={"x_index": "node_index", "x_name": "name"})
b = kg[kg.y_type == "drug"][["y_index", "y_name"]].rename(columns={"y_index": "node_index", "y_name": "name"})
names = pd.concat([a, b]).drop_duplicates("node_index").astype({"node_index": "int64"}).sort_values("node_index").reset_index(drop=True)
del kg
log("farmaci in kg.csv:", len(names))
# descrizioni
f = pd.read_csv(DF, sep="\t", low_memory=False)
log("colonne drug_features:", list(f.columns)[:12])
key = "node_index" if "node_index" in f.columns else f.columns[0]
f = f.rename(columns={key: "node_index"})
assert "description" in f.columns, "manca la colonna description"
f["node_index"] = pd.to_numeric(f["node_index"], errors="coerce")
f = f.dropna(subset=["node_index"]).astype({"node_index": "int64"}).drop_duplicates("node_index")
names = names.merge(f[["node_index", "description"]], on="node_index", how="left")
names["description"] = names["description"].fillna("").astype(str).str.strip()
names["name"] = names["name"].fillna("").astype(str).str.strip()
has = (names.description != "").values
log(f"con descrizione: {has.sum()} / {len(names)} ({has.mean():.3f})")
assert has.mean() > 0.4, "troppo poche descrizioni agganciate: il node_index di drug_features non corrisponde?"
texts = [f"{n}. {n}. {d}" if d else f"{n}. {n}" for n, d in zip(names.name, names.description)]
log("esempio:", texts[int(np.where(has)[0][0])][:200])
from transformers import AutoTokenizer, AutoModel
try:
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True); mdl = AutoModel.from_pretrained(MODEL, local_files_only=True); log("modello in cache")
except Exception as e:
    log("non in cache, provo a scaricarlo:", type(e).__name__); tok = AutoTokenizer.from_pretrained(MODEL); mdl = AutoModel.from_pretrained(MODEL)
dev = "cuda" if torch.cuda.is_available() else "cpu"; mdl = mdl.to(dev).eval()
order = np.argsort([len(t) for t in texts]); E = np.zeros((len(texts), mdl.config.hidden_size), np.float32)
with torch.no_grad():
    for i in range(0, len(texts), 128):
        idx = order[i:i+128]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
        E[idx] = mdl(**enc).last_hidden_state[:, 0].float().cpu().numpy()
log("embedding 768 fatte")
from sklearn.decomposition import PCA
Z = PCA(n_components=128, random_state=42).fit_transform(E).astype(np.float32)
torch.save(dict(node_index=names.node_index.values, sapbert_768=torch.tensor(E), sapbert_128=torch.tensor(Z),
                model=MODEL, max_length=64, has_description=torch.tensor(has)), OUT)
# controllo: due farmaci simili devono avere coseno alto
Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
for q in ("aspirin", "ibuprofen", "metformin"):
    i = names.index[names.name.str.lower() == q]
    if len(i):
        s = Zn @ Zn[i[0]]; top = np.argsort(-s)[1:6]
        log(q, "-> vicini:", [names.name[j] for j in top])
log("SALVATO", OUT, tuple(Z.shape))
