#!/bin/bash
# Uma bateria inteira num job do LAB150 (1 RTX 4090 por job, 1 job por pessoa, até 2 dias). Na raiz
# do clone, na máquina de acesso; os argumentos vão direto para o baterias.lancar:
#   sbatch remoto/lab150/bateria.sbatch baterias/b2_imitacao.yml --gpus 0 --por-gpu 2 --cpu-paralelos 2
#   sbatch -t 04:00:00 remoto/lab150/bateria.sbatch ...    # outro limite de tempo (o padrão é 8 h)
#   sbatch remoto/lab150/bateria.sbatch --checar baterias/...  # roda antes os testes (checar.sh, ~15 min)
#                                                              # no mesmo job; se um falhar, a bateria não começa
# Na fila do SLURM, --gpus 0 é a placa do job. Se o PC da sala cair, o job recomeça do zero e o
# lançador retoma: runs com resumo.json são pulados, e o PPO continua do último retomada.pt (~5M passos).
# Acompanhar da máquina de acesso:
#   squeue -u $USER
#   tail -f ~/runs/anticuju-bateria-<JOBID>.out           # o que o lançador diz
#   cat runs/<bateria>/status.json; tail -3 runs/<bateria>/logs/<run>.log
# 12 núcleos é o máximo por job no LAB150 (a avaliação e a imitação rodam na CPU).
#SBATCH --job-name=anticuju-bateria
#SBATCH --partition=lab150
#SBATCH --account=lab150-alunos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/runs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
echo "== job $SLURM_JOB_ID: $(nproc) núcleos, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}, commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
if [[ "${1:-}" == "--checar" ]]; then
    shift
    bash remoto/lab150/checar.sh
fi
exec python -m baterias.lancar "$@"
