#!/bin/bash
# Aspetta che lancia_epi4.py finisca (se sta girando), poi lancia lancia_epi5.py (replica seed 7-8). Uso: nohup bash catena_epi45.sh > catena_epi45.log 2>&1 &
cd ~/tesi
while pgrep -f "lancia_epi4.py" > /dev/null; do sleep 60; done
echo "$(date) lancia_epi4 finito, parte lancia_epi5"
python lancia_epi5.py > lancia_epi5.log 2>&1
echo "$(date) lancia_epi5 finito"
