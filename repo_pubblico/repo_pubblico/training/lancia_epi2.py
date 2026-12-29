# lancia_epi2.py -- esegue i 10 notebook tesi_epi2_{E1,E3}_fold{0..4}.ipynb su 4 GPU (una per volta per GPU).
# Uso (cartella ~/tesi, ambiente tesi):  nohup python lancia_epi2.py > lancia_epi2.log 2>&1 &
# Se un notebook fallisce (es. OOM perche' un altro utente occupa la GPU) viene riprovato, fino a 4 tentativi.
# I lavori gia' completati dentro un notebook vengono saltati: si puo' rilanciare lo script senza perdere nulla.
import os, subprocess, time, threading, queue, sys
os.chdir(os.path.expanduser("~/tesi"))
env0 = dict(os.environ, TMPDIR=os.path.expanduser("~/tesi/tmp"))
os.makedirs(env0["TMPDIR"], exist_ok=True)
GPUS = [0, 1, 2, 3]
MAX_TRY = 4
JOBS = [(k, m) for k in range(5) for m in ("E3", "E1")]          # prima E3, poi E1 per ogni fold
def out_file(k, m): return os.path.expanduser(f"~/tesi/cv/fold{k}/out_epi2/episcore2_{m}_fold{k}.npz")
q = queue.Queue()
for j in JOBS:
    if not os.path.exists(out_file(*j)): q.put((j, 1))
lock = threading.Lock()
def log(m):
    with lock: print(time.strftime("%d/%m %H:%M:%S ") + m, flush=True)
def worker(gpu):
    while True:
        try: (k, m), n = q.get_nowait()
        except queue.Empty: return
        nb = f"tesi_epi2_{m}_fold{k}.ipynb"
        log(f"GPU {gpu}: START {nb} (tentativo {n})")
        env = dict(env0, TESI_GPU=str(gpu))
        r = subprocess.run(["jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3",
                            nb, "--output", nb.replace(".ipynb", f"_eseguito_gpu{gpu}.ipynb")],
                           env=env, stdout=subprocess.DEVNULL, stderr=open(f"lancia_epi2_err_{m}_fold{k}.txt", "a"))
        ok = os.path.exists(out_file(k, m))
        log(f"GPU {gpu}: FINE {nb} | codice {r.returncode} | risultato {'OK' if ok else 'MANCA'}")
        if not ok:
            if n < MAX_TRY:
                time.sleep(120); q.put(((k, m), n + 1))
            else:
                log(f"ABBANDONATO {nb} dopo {MAX_TRY} tentativi: guarda lancia_epi2_err_{m}_fold{k}.txt")
ths = [threading.Thread(target=worker, args=(g,)) for g in GPUS]
for t in ths: t.start(); time.sleep(30)
for t in ths: t.join()
log("TUTTO FINITO" if all(os.path.exists(out_file(*j)) for j in JOBS) else "FINITO CON LAVORI MANCANTI (vedi sopra)")
