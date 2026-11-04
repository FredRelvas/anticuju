#!/bin/bash
# Job longo com FILA DINÂMICA no LAB150. No laboratório, o gargalo é conseguir a placa (1 job por
# pessoa, poucos PCs ligados); então, quando o job pega a 4090, ele fica com ela enquanto houver
# trabalho e libera assim que a fila esvazia. Na máquina de acesso:
#   sbatch remoto/lab150/fila.sbatch                     # fila em ~/fila/fila.txt
#   FILA=~/outra_fila.txt sbatch remoto/lab150/fila.sbatch
# A fila é um arquivo de texto, uma linha por comando, rodados em ordem na raiz do clone com o venv
# ativo (ex.: python -m baterias.lancar baterias/b3_selfplay.yml --gpus 0 --por-gpu 1). Linhas vazias e
# com # são ignoradas; uma linha PARAR encerra o job antes da próxima. Para acrescentar trabalho com o
# job rodando, basta editar o arquivo: no fim de cada passada o job faz git pull e, se a fila mudou,
# passa por ela de novo. Repetir uma linha é seguro: o lançador pula os runs com resumo.json e retoma o
# PPO do último retomada.pt (é também o que acontece se o PC cair e o SLURM recomeçar o job).
# Se a fila não mudou numa passada inteira, o job termina e a placa volta para a fila do laboratório.
#SBATCH --job-name=anticuju-fila
#SBATCH --partition=lab150
#SBATCH --account=lab150-alunos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/%u/runs/%x-%j.out
set -uo pipefail
cd ~/anticuju
source .venv/bin/activate
FILA=${FILA:-$HOME/fila/fila.txt}
echo "== job $SLURM_JOB_ID: $(nproc) núcleos, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}, fila $FILA"
bash remoto/lab150/checar.sh || { echo "== os testes da placa falharam: fim do job"; exit 1; }
passada=0
while true; do
    git pull -q || echo "== git pull falhou; sigo com o código que está aqui"
    antes=$(md5sum < "$FILA")
    passada=$((passada + 1))
    echo "== $(date -u +%F' '%T) passada $passada pela fila (commit $(git rev-parse --short HEAD))"
    while IFS= read -r linha <&3; do
        [[ -z "${linha// }" || "$linha" == \#* ]] && continue
        [[ "$linha" == PARAR* ]] && { echo "== PARAR na fila: fim do job"; exit 0; }
        echo "== $(date -u +%T) $linha"
        bash -c "$linha" || echo "== a linha terminou com erro ($?); sigo para a próxima"
    done 3< "$FILA"
    git pull -q || true
    if [ "$(md5sum < "$FILA")" = "$antes" ]; then
        echo "== $(date -u +%F' '%T) nada novo na fila: fim do job, a placa volta para o laboratório"
        exit 0
    fi
done
