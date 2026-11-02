"""`meta.json` de cada run: de que código, em que máquina e com que versões ele saiu.

O enunciado exige resultados com "os runs identificados", e com quatro pessoas lançando baterias em
várias máquinas o que liga um número do relatório ao código que o produziu é o commit. Se o código
tinha mudanças não commitadas (`git_sujo`), o run fica marcado e a lista de arquivos alterados vai
junto — dá para reproduzir só se essas mudanças forem recuperadas.
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import socket
import subprocess
import sys


def _git(*args) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or None
    except Exception:
        return None


def carrega_env(caminho: str | None = None) -> list[str]:
    """Lê o `.env` da raiz do repositório para os.environ. As variáveis do arquivo VALEM SOBRE as já
    exportadas no shell — assim um WANDB_PROJECT esquecido no terminal não manda o run para o projeto
    errado em silêncio. Devolve só os NOMES carregados (nunca os valores: a chave do W&B está lá)."""
    caminho = caminho or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    nomes = []
    if os.path.exists(caminho):
        for linha in open(caminho, encoding="utf-8"):
            linha = linha.strip()
            if linha and not linha.startswith("#") and "=" in linha:
                k, v = linha.split("=", 1)
                os.environ[k.strip()] = v.strip().strip('"').strip("'")
                nomes.append(k.strip())
    return nomes


def coleta(device: str | None = None) -> dict:
    import numpy
    import torch
    try:
        import cuju
        v_cuju = cuju.__version__
    except Exception:
        v_cuju = None
    alterados = _git("status", "--porcelain", "--untracked-files=no")
    commit = _git("rev-parse", "HEAD")
    if not commit or len(commit) != 40:        # repositório sem nenhum commit ainda
        commit = None
    gpu = None
    if torch.cuda.is_available():
        gpu = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {
        "inicio": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "comando": " ".join([os.path.basename(sys.executable), "-m", *sys.argv]) if sys.argv else None,
        "git_commit": commit,
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_sujo": bool(alterados),
        "git_alterados": alterados.splitlines()[:50] if alterados else [],
        "maquina": socket.gethostname(),
        "plataforma": platform.platform(),
        "cpus": os.cpu_count(),
        "device": device,
        "gpus": gpu,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "python": platform.python_version(),
        "versoes": {"torch": torch.__version__, "cuju": v_cuju, "numpy": numpy.__version__},
    }


def grava(pasta: str, device: str | None = None, **extra) -> dict:
    """Grava `pasta/meta.json`. Numa retomada, guarda o meta anterior em `retomadas`."""
    os.makedirs(pasta, exist_ok=True)
    caminho = os.path.join(pasta, "meta.json")
    meta = coleta(device)
    meta.update(extra)
    if os.path.exists(caminho):
        try:
            antigo = json.load(open(caminho, encoding="utf-8"))
            meta["retomadas"] = antigo.get("retomadas", []) + [{k: v for k, v in antigo.items() if k != "retomadas"}]
        except Exception:
            pass
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    return meta
