#!/usr/bin/env bash
# Roda a liga da b3 com o número de jogadores escolhido pela regra combinada em 04/11, antes do
# resultado: confronto direto no cuju (128 partidas, anticongelamento v2) entre o +100M da receita v2
# controlando 4 jogadores (b2b_v2_1para4_s1) e controlando 1 (b2b_v2_fase2_s1). A liga usa 4
# jogadores só se o 1->4 vencer com o IC 95% acima de zero; senão, 1. Ela parte do campeão
# (runs/campeao.pt, a receita v2 seed 1) com o mesmo orçamento desses dois runs (100M), que fazem o
# papel de controle (mesmo ponto de partida, só contra a IA). Linha da fila do LAB150:
#   bash remoto/lab150/b3_pela_regra.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
A=runs/b2b_imitacao/b2b_v2_1para4_s1/final.pt
B=runs/b2b_imitacao/b2b_v2_fase2_s1/final.pt
for f in "$A" "$B" runs/campeao.pt; do
    [ -f "$f" ] || { echo "== falta $f: a b3 fica para depois"; exit 1; }
done
J=runs/b2b_imitacao/confronto_1para4_x_fase2.json
[ -f "$J" ] || python -m treino.avaliacao "$A" --adversario "$B" --confronto --parado-max 30 --parado-modo template --json "$J"
ag=$(python3 -c "import json; d = json.load(open('$J')); print(4 if d['ic_lo'] > 0 else 1)")
echo "== regra 1 x 4: $(python3 -c "import json; d = json.load(open('$J')); print(f\"1->4 x 1->1: {d['saldo']:+.2f} (IC {d['ic_lo']:+.2f} a {d['ic_hi']:+.2f})\")"); a liga usa $ag jogador(es)"
exec python -m baterias.lancar baterias/b3_selfplay.yml --gpus 0 --por-gpu 1 --somente b3_liga \
    --set passos_totais=100000000 "agentes=$ag"
