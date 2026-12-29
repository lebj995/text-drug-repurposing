#!/bin/bash
# Aspetta che il fold 2 finisca la coda C2, calcola i suoi punteggi (se non sono gia' stati calcolati) e poi lancia il fold 4 sulla GPU 3.
# Uso (nella cartella ~/tesi, con l'ambiente tesi attivo):  nohup bash lancia_fold4.sh > lancia_fold4.log 2>&1 &
cd ~/tesi
export TMPDIR=~/tesi/tmp; mkdir -p "$TMPDIR"
echo "$(date) in attesa che il fold 2 completi la coda C2..."
while ! grep -q "CODA RESIDUO COMPLETATA" cv/fold2/out_res/coda_log_RES_fold2.txt 2>/dev/null; do sleep 60; done
echo "$(date) fold 2: coda completata. Attendo fino a 20 minuti che il notebook interattivo salvi i punteggi..."
for i in $(seq 1 20); do [ -f cv/fold2/out_res/resscore_fold2.npz ] && break; sleep 60; done
if [ ! -f cv/fold2/out_res/resscore_fold2.npz ]; then
  echo "$(date) punteggi del fold 2 non trovati: li calcolo qui (GPU 3)"
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 tesi_res_score_fold2.ipynb --output tesi_res_score_fold2_eseguito.ipynb
fi
echo "$(date) lancio il fold 4 sulla GPU 3"
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 tesi_res_fold4_gpu3.ipynb --output tesi_res_fold4_gpu3_eseguito.ipynb
echo "$(date) fold 4 finito (o interrotto: guarda cv/fold4/out_res/coda_log_RES_fold4.txt)"
