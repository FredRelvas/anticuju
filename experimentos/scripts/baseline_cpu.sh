#!/usr/bin/env bash
# Os dois baselines de CPU (M4), UM DE CADA VEZ — o tempo de relógio só vale isolado.
#   bash experimentos/scripts/baseline_cpu.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
# O Mac entra em "Idle Sleep" após 15 min sem uso de teclado/mouse e o treino CONGELA (verificado em
# `pmset -g log`: 18:33-18:53 e 19:16-19:31 de 31/10). caffeinate -is mantém a máquina acordada
# enquanto este script existir.
caffeinate -is -w $$ &
source .venv/bin/activate
mkdir -p runs/logs
for c in ppo_base ppo_bc; do
  echo "== $c  início $(date '+%F %T')"
  /usr/bin/time -p python -m treino.ppo --config configs/cuju/$c.yml > runs/logs/cpu_$c.log 2>&1
  echo "== $c  fim    $(date '+%F %T')"
done
