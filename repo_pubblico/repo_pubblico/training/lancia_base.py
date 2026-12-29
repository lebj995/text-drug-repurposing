# lancia_base.py -- esegue i 15 notebook tesi_base_{DISTMULT,TRANSE,RGCN}_fold{0..4}.ipynb (seed 5-6) su 4 GPU (uno per volta per GPU).
# Uso (cartella ~/tesi, ambiente tesi):  nohup python lancia_base.py > lancia_base.log 2>&1 &
# NON lanciarlo se un altro lanciatore e' in esecuzione sulle stesse GPU (OOM). Se un notebook fallisce viene riprovato, fino a 4 tentativi.
# I lavori gia' completati dentro un notebook vengono saltati: si puo' rilanciare lo script senza perdere nulla.
import os, subprocess, time, threading, queue
os.chdir(os.path.expanduser("~/tesi"))
env0 = dict(os.environ, TMPDIR=os.path.expanduser("~/tesi/tmp"))
os.makedirs(env0["TMPDIR"], exist_ok=True)
GPUS = [0, 1, 2, 3]
MAX_TRY = 4
JOBS = [(k, K) for K in ("RGCN", "TRANSE", "DISTMULT") for k in range(5)]     # i piu' pesanti (RGCN) per primi
def out_file(k, K): return os.path.expanduser(f"~/tesi/cv/fold{k}/out_base/basescore_{K}_base_fold{k}.npz")
q = queue.Queue()
for j in JOBS:
    if not os.path.exists(out_file(*j)): q.put((j, 1))
lock = threading.Lock()
def log(m):
    with lock: print(time.strftime("%d/%m %H:%M:%S ") + m, flush=True)
def worker(gpu):
    while True:
        try: (k, K), n = q.get_nowait()
        except queue.Empty: return
        nb = f"tesi_base_{K}_fold{k}.ipynb"
        log(f"GPU {gpu}: START {nb} (tentativo {n})")
        env = dict(env0, TESI_GPU=str(gpu))
        r = subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3",
                            nb, "--output", nb.replace(".ipynb", f"_eseguito_gpu{gpu}.ipynb")],
                           env=env, stdout=subprocess.DEVNULL, stderr=open(f"lancia_base_err_{K}_fold{k}.txt", "a"))
        ok = os.path.exists(out_file(k, K))
        log(f"GPU {gpu}: FINE {nb} | codice {r.returncode} | risultato {'OK' if ok else 'MANCA'}")
        if not ok:
            if n < MAX_TRY:
                time.sleep(120); q.put(((k, K), n + 1))
            else:
                log(f"ABBANDONATO {nb} dopo {MAX_TRY} tentativi: guarda lancia_base_err_{K}_fold{k}.txt")
ths = [threading.Thread(target=worker, args=(g,)) for g in GPUS]
for t in ths: t.start(); time.sleep(30)
for t in ths: t.join()
log("TUTTO FINITO" if all(os.path.exists(out_file(*j)) for j in JOBS) else "FINITO CON LAVORI MANCANTI (vedi sopra)")
