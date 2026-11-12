#!/usr/bin/env bash
# LAB150 (as RTX 4090 do professor, atrás de uma fila SLURM). Rodar UMA vez na MÁQUINA DE ACESSO, que
# não tem GPU, na raiz do clone:
#   git clone https://github.com/FredRelvas/anticuju.git ~/anticuju && cd ~/anticuju
#   bash remoto/lab150/instalar.sh
# Instala o uv, o Python 3.12 e o venv com as versões fixas (requirements-treino.txt) na pasta pessoal,
# que os jobs enxergam. Não usa Docker (o LAB150 não tem) nem o container de PyTorch do laboratório: o
# venv tem as mesmas versões do Mac e do PC do colaborador. Próximo passo: o job (mensagem no fim).
#
# Única diferença para o requirements-treino.txt: o torch. O 2.15.0 do PyPI é a build CUDA 13 (driver
# NVIDIA >= 580), e não há build CUDA 12.6 dele. O driver das máquinas da sala não aparece na máquina de
# acesso, e o container de PyTorch do laboratório é CUDA 12.6. Para um job não gastar a vez na fila com
# um torch que não enxerga a placa, o venv daqui usa o torch 2.14.1 com CUDA 12.6 (o do container). O
# cuju não depende disso: o kernel dele fala direto com o driver. A versão fica no meta.json de cada run.
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
export UV_HTTP_TIMEOUT=300          # a rede do laboratório estoura os 30 s padrão nas rodas grandes da NVIDIA
# Python do uv, não o do sistema: a máquina de acesso tem um 3.12 que os PCs da sala não têm, e o venv feito com
# ele não abre nos jobs (job 251 do Daniel, 11/11). O Python do uv fica no home, que os PCs enxergam.
[[ -d .venv ]] || uv venv --managed-python --python 3.12 .venv
uv pip install --python .venv/bin/python "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
grep -v '^torch==' requirements-treino.txt > "$HOME/.cache/requisitos_sem_torch.txt"
uv pip install --python .venv/bin/python -r "$HOME/.cache/requisitos_sem_torch.txt"
.venv/bin/python -c "import torch, cuju; print('torch', torch.__version__, '| CUDA do build', torch.version.cuda, '| cuju', cuju.__version__)"
mkdir -p "$HOME/runs"
echo
echo "ok. Agora um job com os testes da placa (~15 min) e a bateria, por exemplo:"
echo "  sbatch remoto/lab150/bateria.sbatch --checar baterias/b2_imitacao.yml --gpus 0 --por-gpu 1 --cpu-paralelos 2"
echo "  squeue -u \$USER                                # PD = esperando, R = rodando"
echo "  tail -f ~/runs/anticuju-bateria-<JOBID>.out"
