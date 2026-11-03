#!/usr/bin/env bash
# LAB150 (as RTX 4090 do professor, atrás de uma fila SLURM). Rodar UMA vez na MÁQUINA DE ACESSO, que
# não tem GPU, na raiz do clone:
#   git clone https://github.com/FredRelvas/anticuju.git ~/anticuju && cd ~/anticuju
#   bash remoto/lab150/instalar.sh
# Instala o uv, o Python 3.12 e o venv com as versões fixas (requirements-treino.txt) na pasta pessoal,
# que os jobs enxergam. Não usa Docker (o LAB150 não tem) nem o container de PyTorch do laboratório: o
# venv tem as mesmas versões do Mac e do PC do colaborador. Próximo passo: o job (mensagem no fim).
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[[ -d .venv ]] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-treino.txt
.venv/bin/python -c "import torch, cuju; print('torch', torch.__version__, '| CUDA do build', torch.version.cuda, '| cuju', cuju.__version__)"
mkdir -p "$HOME/runs"
echo
echo "ok. Agora um job com os testes da placa (~15 min) e a bateria, por exemplo:"
echo "  sbatch remoto/lab150/bateria.sbatch --checar baterias/b2_imitacao.yml --gpus 0 --por-gpu 2 --cpu-paralelos 2"
echo "  squeue -u \$USER                                # PD = esperando, R = rodando"
echo "  tail -f ~/runs/anticuju-bateria-<JOBID>.out"
