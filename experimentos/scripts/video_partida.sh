#!/usr/bin/env bash
# Grava partidas da arena (GRF original, o motor do torneio) em mp4 — uma por partida.
#
#   bash experimentos/scripts/video_partida.sh <A> <B> <pasta_saida> [n_partidas] [max_passos]
#   ex.: bash experimentos/scripts/video_partida.sh teams/v0 builtin relatorio/video/v0_x_ia
#        bash experimentos/scripts/video_partida.sh teams/v0 experimentos/adversarios/template relatorio/video/v0_x_template 2
#
# A e B são pastas de submissão ou as âncoras `builtin` (IA do jogo) / `random`. Com mais de uma
# partida, os lados se alternam (A joga à esquerda nas partidas pares). Renderizar é lento (~10–20
# passos/s): uma partida inteira (3000 passos) leva alguns minutos. Use para ILUSTRAR, não para medir.
#
# O vídeo renderiza com OpenGL; dentro do contêiner não há tela, então subimos um display virtual
# (Xvfb) à mão — o `xvfb-run` trava dentro do contêiner esperando um sinal que nunca chega.
set -euo pipefail
cd "$(dirname "$0")/../.."
a=$1; b=$2; out=$3; n=${4:-1}; max=${5:-}
extra=""
[ -n "$max" ] && extra="--max-steps $max"
docker compose run --rm arena sh -c \
  "Xvfb :99 -screen 0 1280x1024x24 -nolisten tcp >/dev/null 2>&1 & sleep 2; \
   DISPLAY=:99 python -m arena.match $a $b -n $n --video $out $extra"
