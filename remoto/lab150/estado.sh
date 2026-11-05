#!/usr/bin/env bash
# Estado do LAB150 numa tela: o nosso job, a GPU, o run em andamento (e quanto falta) e o reenvio.
# Roda do Mac sem copiar nada para o lab (o script vai pela entrada padrão do ssh):
#   ssh lab150 bash -s < remoto/lab150/estado.sh
# O relógio do lab é UTC: os horários que este script imprime saem em Brasília, mas as linhas
# copiadas dos logs (.out e reenvia.log) continuam em UTC (3 h a mais).
export TZ=America/Sao_Paulo
echo "== agora: $(date '+%d/%m %H:%M') (Brasília)"

echo "== nossos jobs (R = rodando, PD = esperando)"
squeue -u "$USER" -o "%.6i %.15j %.3t %.11M %.20R"
echo "== máquinas no ar: $(sinfo -h -N -o '%N %T' | grep -vc down) (em uso: $(sinfo -h -N -o '%N %T' | grep -cE 'mixed|alloc'))"

out=$(ls -t ~/runs/anticuju-*.out 2>/dev/null | head -1)
if [ -n "$out" ]; then
    echo "== último job: $(basename "$out")"
    grep -m1 "GPU visível" "$out" | sed 's/^/   /'
    grep "^== " "$out" | tail -1 | sed 's/^/   /'
fi

p=$(ls -t ~/anticuju/runs/*/*/progresso.csv 2>/dev/null | head -1)
if [ -n "$p" ]; then
    d=$(dirname "$p")
    tot=$(awk '/^passos_totais:/ {print $2}' "$d/config.yml" 2>/dev/null)
    tail -1 "$p" | awk -F, -v run="${d#"$HOME"/anticuju/runs/}" -v tot="${tot:-0}" -v hora="$(date -r "$p" +%H:%M)" '{
        printf "== run mais recente: %s\n   %.1fM", run, $2 / 1e6
        if (tot > 0) printf " de %.0fM passos (%.0f%%), faltam ~%.0f min de treino", tot / 1e6, 100 * $2 / tot, (tot - $2) / $4 / 60
        printf "; %.1f mil passos/s; última linha às %s\n", $4 / 1e3, hora }'
    [ -f "$d/resumo.json" ] && echo "   terminou (resumo.json gravado)"
fi

if [ -f ~/runs/anticuju-reenvia.log ]; then
    echo "== reenvio automático: $(pgrep -f reenvia.sh >/dev/null && echo vivo || echo parado)"
    tail -2 ~/runs/anticuju-reenvia.log | sed 's/^/   /'
fi

echo "== jobs das últimas 24 h"
sacct -X -n -S now-1days -o JobID,JobName%15,State%10,Elapsed,Start | sed 's/^/   /'
