#!/usr/bin/env bash
# Roda a b2b com a versão da imitação (v1 = obs_v1, v2 = obs_v2) escolhida pela regra combinada em
# 03/11, antes de ver o resultado: vence a versão com maior saldo contra o template na última
# avaliação do PPO da b2; diferença menor que 0,5 gol (a largura do IC de 64 partidas) desempata pelo
# saldo contra a IA (det). Sem os dois PPO da b2 terminados, não roda nada. Linha da fila do LAB150:
#   bash remoto/lab150/b2b_pela_regra.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
escolha=$(python3 - <<'PY'
import csv, os
def ult(r):
    d = f"runs/b2_imitacao/{r}"
    if not os.path.exists(f"{d}/resumo.json"):
        return None
    a = list(csv.DictReader(open(f"{d}/avaliacao.csv")))[-1]
    return round(float(a["tpl_saldo"]), 2), round(float(a["det_saldo"]), 2)
v1, v2 = ult("b2_tpl_ppo1_s1"), ult("b2_tpl_ppo1_v2_s1")
if v1 is None or v2 is None:
    print("nenhuma", "v1", v1, "v2", v2)
elif abs(v1[0] - v2[0]) >= 0.5:
    print("v1" if v1[0] > v2[0] else "v2", "v1(tpl,det)", v1, "v2(tpl,det)", v2)
else:
    print("v1" if v1[1] > v2[1] else "v2", "empate no template; v1(tpl,det)", v1, "v2(tpl,det)", v2)
PY
)
echo "== regra v1 x v2: $escolha"
case "${escolha%% *}" in
    v2) RUNS="b2b_ppo_v2_s2 b2b_ppo_v2_s3 b2b_zero_v2_s1 b2b_v2_fase2_s1" ;;
    v1) RUNS="b2b_ppo_v1_s2 b2b_ppo_v1_s3 b2b_zero_v2_s1 b2b_v1_fase2_s1" ;;
    *) echo "== os dois PPO da b2 não terminaram: a b2b fica para depois"; exit 1 ;;
esac
# shellcheck disable=SC2086
exec python -m baterias.lancar baterias/b2b_imitacao.yml --gpus 0 --por-gpu 1 --somente $RUNS
