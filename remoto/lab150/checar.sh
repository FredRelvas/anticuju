#!/usr/bin/env bash
# Os testes da primeira hora numa RTX 4090 do LAB150 (a parte da b0 que importa lá), ~5 min. Roda
# DENTRO de um job, na raiz do clone e com o venv ativo: via checar.sbatch (sozinho) ou
# bateria.sbatch --checar (antes da bateria, no mesmo job). Mostra o que o job recebe (núcleos, GPU),
# roda os autotestes do cuju e do projeto e mede a vazão crua do cuju (cada job pode cair num PC diferente).
# Qualquer teste que falhar interrompe o job (set -e) antes de gastar a placa com uma bateria.
set -euo pipefail
echo "== job ${SLURM_JOB_ID:-?}: $(nproc) núcleos, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
python - <<'PY'
import sys, torch, cuju
print("torch", torch.__version__, "| CUDA do build", torch.version.cuda, "| GPU visível:", torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit("o torch não enxerga a GPU: mande esta saída para o grupo (driver x versão do CUDA do torch)")
p = torch.cuda.get_device_properties(0)
print(f"{p.name} | sm_{p.major}{p.minor} | {p.total_memory / 2**30:.1f} GiB | cuju {cuju.__version__}")
PY

echo "== autoteste do cuju e testes do projeto"
python -m cuju.check
python -m treino.testes

echo "== vazão crua, 1 processo (1.024 e 4.096 partidas)"
python -m experimentos.scripts.sonda_velocidade --device cuda --envs 1024 4096 --cenarios 5_vs_5_l4_r0

# 2 processos na mesma placa: medido no job 154 (03/11), rendem 7% menos que 1 e quase lotam os 24 GB.
# A pergunta está respondida (--por-gpu 1, DIARIO), então o teste saiu daqui para o job começar antes.
echo "== testes ok"
