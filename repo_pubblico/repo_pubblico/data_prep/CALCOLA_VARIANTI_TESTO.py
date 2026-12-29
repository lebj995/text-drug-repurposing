# =====================================================================
# CALCOLA LE VARIANTI DEL TESTO PER SAPBERT (esperimento 1d) + controllo veloce con il solo kNN
#
# Cosa fa:
#  0) CONTROLLO: ricalcola con lo stesso testo e max_length=64 le embedding gia' salvate e verifica che coincidano
#     (stesso pooling, stesso testo). Verifica anche come e' stata fatta la PCA a 128 dimensioni.
#  1) Ricalcola le embedding per queste varianti, sempre per tutte le 15.813 malattie:
#       testo_128      il testo attuale (nome. nome. definizione. sinonimi) ma con max_length 128
#       testo_256      lo stesso con max_length 256
#       nome_sin_64    nome + sinonimi senza ripetizioni, max_length 64
#       nome_def_128   nome UNA volta + definizione, max_length 128 (senza sinonimi)
#       solo_def_128   solo definizione (se manca, il nome), max_length 128
#  2) Per ogni variante calcola la PCA a 128 come l'originale e salva un file nello STESSO formato di
#     sapbert_embeddings.pt in ~/tesi/embeddings_varianti/
#  3) Misura subito l'MRR del solo kNN sul test (Low/High) per ogni variante: un segnale veloce, senza
#     allenare nessuna GNN. NON sostituisce l'esperimento E3: dice solo se il testo "dice di piu'".
#
# Uso (da terminale SSH, scegli una GPU libera, per esempio la 1):
#   conda activate tesi ; export TMPDIR=~/tesi/tmp
#   CUDA_VISIBLE_DEVICES=1 python ~/tesi/CALCOLA_VARIANTI_TESTO.py 2>&1 | tee ~/tesi/varianti_testo.txt
# =====================================================================
import os, json, pickle, collections, time
import numpy as np
import pandas as pd
import torch

D = os.path.expanduser("~/tesi/checkpoint_v4")
CSV = f"{D}/primekg_mondo_disease_dataset.csv"
PT = f"{D}/sapbert_embeddings.pt"
TT = f"{D}/train_test_sets.json"
GR = os.path.expanduser("~/tesi/gruppi_originali.pkl")
KG = os.path.expanduser("~/tesi/data/kg.csv")
OUT = os.path.expanduser("~/tesi/embeddings_varianti")
os.makedirs(OUT, exist_ok=True)
BS = 128
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


# ---------- dati ----------
pt = torch.load(PT, map_location="cpu", weights_only=False)
MODEL = pt["model"]
NODE = np.asarray(pt["node_index"]).astype(int)
E768_old = pt["sapbert_768"].float().numpy()
E128_old = pt["sapbert_128"].float().numpy()
ROW = {int(n): i for i, n in enumerate(NODE)}
log("modello:", MODEL, "| malattie:", len(NODE), "| norma media delle 768 salvate:", float(np.linalg.norm(E768_old, axis=1).mean()))
OLD_NORMALIZED = abs(float(np.linalg.norm(E768_old, axis=1).mean()) - 1.0) < 1e-3

df = pd.read_csv(CSV)
for c in ("node_name", "definition", "synonyms", "text"):
    df[c] = df[c].fillna("").astype(str)
df = df.set_index("node_index", drop=False)
rows = df.loc[NODE]
NAME, DEF, SYN, TEXT = rows.node_name.tolist(), rows.definition.tolist(), rows.synonyms.tolist(), rows.text.tolist()


def nome_sin(n, syn):
    seen, out = set(), []
    for p in [n] + [x.strip() for x in syn.split(" | ")]:
        if p and p.lower() not in seen:
            seen.add(p.lower())
            out.append(p)
    return " | ".join(out)


VARIANTI = {
    "controllo_64": ([t for t in TEXT], 64),
    "testo_128": ([t for t in TEXT], 128),
    "testo_256": ([t for t in TEXT], 256),
    "nome_sin_64": ([nome_sin(n, s) for n, s in zip(NAME, SYN)], 64),
    "nome_def_128": ([f"{n}. {d}" if d else n for n, d in zip(NAME, DEF)], 128),
    "solo_def_128": ([d if d else n for n, d in zip(NAME, DEF)], 128),
}

# ---------- modello SapBERT ----------
from transformers import AutoTokenizer, AutoModel
try:
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    mdl = AutoModel.from_pretrained(MODEL, local_files_only=True)
    log("tokenizer e modello trovati in cache")
except Exception as e:
    log("non in cache (", type(e).__name__, "), provo a scaricarli...")
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModel.from_pretrained(MODEL)
dev = "cuda" if torch.cuda.is_available() else "cpu"
mdl = mdl.to(dev).eval()
log("dispositivo:", dev)


def embed(texts, max_len, pool):
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), mdl.config.hidden_size), np.float32)
    with torch.no_grad():
        for i in range(0, len(texts), BS):
            idx = order[i:i + BS]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
            h = mdl(**enc).last_hidden_state
            if pool == "cls":
                e = h[:, 0]
            else:
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                e = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out[idx] = e.float().cpu().numpy()
    return out


def l2(X):
    return X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)


def mean_cos(A, B):
    return float((l2(A) * l2(B)).sum(1).mean())


# ---------- 0. CONTROLLO: riprodurre le embedding salvate ----------
log("=== 0. CONTROLLO sulle embedding salvate (testo attuale, max_length 64) ===")
texts, ml = VARIANTI["controllo_64"]
cands = {p: embed(texts, ml, p) for p in ("cls", "mean")}
cos = {p: mean_cos(E, E768_old) for p, E in cands.items()}
log("coseno medio con le embedding salvate:", {p: round(c, 5) for p, c in cos.items()})
POOL = max(cos, key=cos.get)
log("pooling scelto:", POOL)
if cos[POOL] < 0.99:
    log("ATTENZIONE: le embedding salvate NON sono riprodotte (coseno < 0,99). Le varianti restano confrontabili "
        "tra loro e con 'controllo_64', ma non e' detto che 'controllo_64' coincida con le vecchie.")


def pca128(X, l2_in, whiten):
    X = X.astype(np.float64)
    if l2_in:
        X = l2(X)
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt[:128].T
    if whiten:
        Z = Z / (S[:128] / np.sqrt(len(X) - 1))
    return l2(Z).astype(np.float32)


rng = np.random.default_rng(0)
sub = rng.choice(len(NODE), 1500, replace=False)
G_old = l2(E128_old)[sub] @ l2(E128_old)[sub].T
best_cfg, best_diff = None, 1e9
for l2_in in (False, True):
    for wh in (False, True):
        Z = pca128(cands[POOL], l2_in, wh)
        diff = float(np.abs(Z[sub] @ Z[sub].T - G_old).mean())
        log(f"PCA l2_prima={l2_in} whiten={wh}: differenza media dei coseni con le 128 salvate = {diff:.5f}")
        if diff < best_diff:
            best_cfg, best_diff = (l2_in, wh), diff
log("configurazione PCA scelta:", best_cfg, "| differenza", round(best_diff, 5))
if best_diff > 0.01:
    log("ATTENZIONE: la PCA originale non e' riprodotta bene (differenza > 0,01).")

# ---------- dati per il controllo kNN ----------
g = pickle.load(open(GR, "rb"))
LOW, HIGH = set(g["low"]), set(g["high"])
PAIRS = [(int(a), int(b)) for a, b in g["test_pairs_orig"]]
TRAIN = set(int(i) for i in json.load(open(TT))["train_set"])
kg = pd.read_csv(KG, usecols=["relation", "x_index", "x_type", "y_index", "y_type"], low_memory=False)
kg = kg[kg.relation == "indication"].astype({"x_index": "int64", "y_index": "int64"})
drug_dis = collections.defaultdict(set)
for xi, xt, yi, yt in zip(kg.x_index.values, kg.x_type.values, kg.y_index.values, kg.y_type.values):
    if xt == "drug" and yt == "disease":
        drug_dis[xi].add(yi)
    elif yt == "drug" and xt == "disease":
        drug_dis[yi].add(xi)
del kg
by_drug = collections.defaultdict(list)
for d, v in PAIRS:
    by_drug[d].append(v)


def grp(n):
    return "Low" if n in LOW else "High"


def knn_mrr(E):
    """MRR del solo kNN: punteggio = massimo coseno con le malattie di training del farmaco; ranking filtrato
    (le altre indicazioni note del farmaco sono escluse); i pareggi contano la posizione media."""
    E = l2(E).astype(np.float32)
    res = {"Low": [], "High": []}
    for d, vs in by_drug.items():
        known = drug_dis.get(d, set())
        tr = [ROW[u] for u in known if u in TRAIN and u in ROW]
        s = (E @ E[tr].T).max(axis=1) if tr else np.zeros(len(E), np.float32)
        pos = np.array(sorted({ROW[u] for u in known if u in ROW}), dtype=int)
        for v in vs:
            if v not in ROW:
                continue
            iv = ROW[v]
            mask = np.ones(len(E), bool)
            mask[pos] = False
            mask[iv] = True
            sm, st = s[mask], s[iv]
            rank = 1 + int((sm > st).sum()) + (int((sm == st).sum()) - 1) / 2
            res[grp(v)].append(1.0 / rank)
    return {k: float(np.mean(x)) for k, x in res.items() if x}


# ---------- 1-3. VARIANTI ----------
log("=== VARIANTI ===")
summary = []
r = knn_mrr(E128_old)
summary.append(("(128 salvate originali)", 64, float("nan"), float("nan"), r["Low"], r["High"]))
log("kNN sulle 128 salvate: Low %.4f High %.4f (attesi circa 0,1116 e 0,1323)" % (r["Low"], r["High"]))
for name, (texts, ml) in VARIANTI.items():
    ids = tok(texts, add_special_tokens=True, truncation=False)["input_ids"]
    lens = np.array([len(x) for x in ids])
    cut = float((lens > ml).mean())
    E = cands[POOL] if name == "controllo_64" else embed(texts, ml, POOL)
    if OLD_NORMALIZED:
        E = l2(E)
    Z = pca128(E, *best_cfg)
    r = knn_mrr(Z)
    cos_old = mean_cos(E, E768_old)
    summary.append((name, ml, cut, cos_old, r["Low"], r["High"]))
    torch.save({"sapbert_768": torch.tensor(E), "sapbert_128": torch.tensor(Z), "node_index": NODE, "model": MODEL,
                "max_length": ml, "variant": name, "pooling": POOL, "pca_config": best_cfg},
               f"{OUT}/sapbert_{name}.pt")
    log(f"{name}: max_length {ml}, testi tagliati {cut:.3f}, coseno con le vecchie 768 {cos_old:.3f}, kNN Low {r['Low']:.4f} High {r['High']:.4f}")

log("=== RIEPILOGO ===")
print(pd.DataFrame(summary, columns=["variante", "max_len", "quota_tagliata", "cos_con_vecchie_768", "kNN_Low", "kNN_High"])
      .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\nFile salvati in {OUT}: sapbert_<variante>.pt (stesso formato di sapbert_embeddings.pt).")
print("LETTURA: 'controllo_64' deve avvicinarsi alle 128 salvate originali (kNN circa 0,1116 / 0,1323). "
      "Una variante con kNN piu' alto di 'controllo_64' contiene piu' informazione utile nel testo; "
      "e' un segnale veloce, non il risultato: serve poi E3 con 5 seed.")
