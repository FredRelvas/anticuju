#!/bin/bash
# Teste de ~15 min numa RTX 4090 do LAB150, antes da primeira bateria. Na raiz do clone, na máquina de acesso:
#   sbatch remoto/lab150/checar.sbatch
#   cat ~/runs/anticuju-checar-<JOBID>.out
# Só os testes (remoto/lab150/checar.sh). Para não enfileirar dois jobs, a bateria pode rodá-los antes,
# no mesmo job: sbatch remoto/lab150/bateria.sbatch --checar baterias/<bateria>.yml ...
# 12 núcleos é o máximo por job no LAB150 (a avaliação e a imitação rodam na CPU).
#SBATCH --job-name=anticuju-checar
#SBATCH --partition=lab150
#SBATCH --account=lab150-alunos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=/home/%u/runs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
bash remoto/lab150/checar.sh
echo "== fim: mande este arquivo para o grupo antes da primeira bateria"
