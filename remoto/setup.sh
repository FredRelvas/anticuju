#!/usr/bin/env bash
# Prepara uma máquina Linux com GPU NVIDIA (as RTX 4090 do professor, ou o WSL2 de um colaborador)
# para as baterias. Rodar na raiz do clone:
#   git clone https://github.com/FredRelvas/anticuju.git && cd anticuju && bash remoto/setup.sh
# O repositório é PRIVADO: precisa ser colaborador ou ter credencial (remoto/README.md).
# Não precisa de Docker nem do GRF: o treino roda só no cuju. A arena (GRF real) fica no Mac.
#
# O wheel do cuju 0.1.0 traz kernels só para sm_75/80/86/89 (RTX 20/30/40, T4, A100, L4). Em outra
# placa (RTX 50 = sm_120, H100 = sm_90) este script compila o cuju do código-fonte para ela e roda o
# autoteste longo, que tem de passar antes de qualquer treino.
set -euo pipefail
cd "$(dirname "$0")/.."
CUJU_VERSAO=v0.1.0

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv

echo "== uv + venv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements-treino.txt      # versões fixas, as mesmas do Mac

ARCH=$(python -c "import torch; c = torch.cuda.get_device_capability(0); print(f'{c[0]}{c[1]}')")
echo "== capacidade da GPU: sm_$ARCH"

if [[ " 75 80 86 89 " == *" $ARCH "* ]]; then
    echo "== o wheel do cuju serve para esta placa"
    python -m cuju.check
else
    echo "== sm_$ARCH não está no wheel do cuju: compilando do código-fonte ($CUJU_VERSAO)"
    export PATH="/usr/local/cuda/bin:$PATH"
    for prog in nvcc cmake g++ git; do
        command -v "$prog" >/dev/null || {
            echo "falta '$prog'. No Ubuntu/WSL2: sudo apt install -y build-essential cmake git, e o CUDA"
            echo "toolkit da NVIDIA (no WSL2, o pacote 'WSL-Ubuntu'; NÃO instale driver dentro do WSL)."
            exit 1; }
    done
    NVCC=$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' | cut -d' ' -f2)
    if [[ "$ARCH" -ge 120 && "$(printf '%s\n' 12.8 "$NVCC" | sort -V | head -1)" != "12.8" ]]; then
        echo "nvcc $NVCC: a RTX 50 (sm_120) exige CUDA 12.8 ou mais novo"; exit 1
    fi
    # o torch também precisa ter kernels para a placa (o do PyPI para Linux já traz sm_120)
    if ! python -c "import sys, torch; sys.exit(f'sm_$ARCH' not in torch.cuda.get_arch_list())"; then
        echo "== o torch instalado não tem sm_$ARCH: trocando pela build CUDA 12.8 do pytorch.org"
        uv pip install --reinstall-package torch "torch==$(python -c 'import torch; print(torch.__version__.split("+")[0])')" \
            --index-url https://download.pytorch.org/whl/cu128
    fi
    SRC="${CUJU_SRC:-$HOME/.cache/anticuju/cuju}"
    [[ -d "$SRC/.git" ]] || git clone https://github.com/AndreKoraleski/cuju.git "$SRC"
    git -C "$SRC" fetch --tags -q && git -C "$SRC" checkout -q "$CUJU_VERSAO"
    CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=$ARCH" uv pip install --reinstall-package cuju "$SRC"   # alguns minutos
    echo "== autoteste LONGO do cuju (placa que o autor não verificou: tem de passar)"
    python -m cuju.check --long
    uv pip install pytest
    (cd "$SRC" && python -m pytest tests/ -q) || {
        echo "os testes do cuju falharam nesta placa: mande esta saída para o grupo ANTES de treinar"; exit 1; }
fi
python -c "import torch, cuju; print('torch', torch.__version__, '| cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0), '| cuju', cuju.__version__)"

echo "== testes do projeto (features numpy == torch; reconstrução da obs no modelo de mundo)"
python -m treino.testes

echo "== vazão crua e memória na GPU (1.024, 2.048 e 4.096 partidas)"
python -m experimentos.scripts.sonda_velocidade --device cuda --envs 1024 2048 4096 --cenarios 5_vs_5_l4_r0
nvidia-smi --query-gpu=memory.total,memory.used --format=csv

if [[ -f .env ]] && grep -q '^WANDB_API_KEY=.\{20,\}' .env; then
    W="o W&B grava online no projeto do grupo (chave no .env)."
else
    W="sem chave do W&B aqui: as curvas ficam offline dentro de cada run e sobem quando o pacote for recebido."
fi
cat <<EOF

Pronto. $W
Próximos passos (dentro de um tmux, para sobreviver à queda do SSH ou fechar o terminal):
  tmux new -s b0
  source .venv/bin/activate
  python -m baterias.lancar baterias/b0_infra.yml --gpus 0 --por-gpu 1
Máquina sem rsync com o Mac (ex.: PC de um colaborador), ao terminar uma bateria:
  python -m baterias.empacotar runs/b0_infra      # gera resultados/<bateria>__<máquina>__<data>.tar.gz
e mande o arquivo para o grupo. Ordem das baterias: baterias/README.md. Roteiro: remoto/README.md.
EOF
