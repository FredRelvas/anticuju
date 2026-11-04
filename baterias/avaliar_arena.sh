#!/usr/bin/env bash
# No MAC (onde está a imagem com o GRF real): exporta checkpoints para pastas de submissão, passa
# cada uma no portão da entrega e joga contra a IA e entre si.
#
#   bash baterias/avaliar_arena.sh <rotulo> <ckpt1.pt> [<ckpt2.pt> ...]
#   ex.: bash baterias/avaliar_arena.sh b1 runs/b1_ppo/b1_ref_s1/melhor.pt runs/b1_ppo/b1_gamma997_s1/melhor.pt
#
# Saídas: teams/<rotulo>_<run>/ (submissões), relatorio/arena/<rotulo>/ (check, partidas, torneio; o check fica fora do git).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
rotulo=$1; shift
out=relatorio/arena/$rotulo
mkdir -p "$out" teams/torneio_$rotulo
for ck in "$@"; do
  run=$(basename "$(dirname "$ck")")
  nome=${rotulo}_${run}
  python -m treino.exportar "$ck" --saida "teams/$nome" --time "$nome"
  docker compose run --rm arena python -m arena.check "teams/$nome" --matches 3 --json "$out/check_$nome.json" \
    | grep -E '^\[|PASS|FAIL' | tee "$out/check_$nome.txt"
  docker compose run --rm arena python -m arena.match "teams/$nome" builtin -n 10 \
    | tail -5 | tee "$out/vs_builtin_$nome.txt"
  rm -rf "teams/torneio_$rotulo/$nome"; cp -r "teams/$nome" "teams/torneio_$rotulo/$nome"
done
# o template scripted e as versões anteriores entram no torneio como referência fixa
[ -d teams/torneio_$rotulo/template ] || cp -r experimentos/adversarios/template "teams/torneio_$rotulo/template"
# 20 partidas por par (com 6, o b1_agentes1 parecia perder do template e empatava em 46; DIARIO, 03/11),
# 4 em paralelo. Para os finalistas, jogue 40+ contra o template à parte:
#   docker compose run --rm arena python -m arena.match teams/<nome> experimentos/adversarios/template -n 40
docker compose run --rm arena python -m arena.tournament "teams/torneio_$rotulo" --out "$out/torneio" -n 20 --workers 4
echo "Ratings (Bradley-Terry, IC 95%): $out/torneio/ratings.csv"
