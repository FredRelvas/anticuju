"""Mede a vazão do cuju (passos de ambiente por segundo), na CPU ou na GPU.

    python experimentos/scripts/sonda_velocidade.py --threads 1 10 --envs-por-thread 1 16          # CPU
    python -m experimentos.scripts.sonda_velocidade --device cuda --envs 1024 4096 8192 16384      # GPU

Método igual ao do autor do cuju: descarta 100 passos, cronometra os 1.000 seguintes com ações
aleatórias de gerador fixo. Um "passo" é um passo de ambiente (com 4 agentes conta uma vez).
Atenção: os primeiros passos depois do reset são mais rápidos que a média de uma partida.
"""
import argparse
import json
import os
import time

import torch
import cuju


def medir(cenario: str, envs: int, threads: int = 0, device: str = "cpu", passos: int = 1000,
          aquecimento: int = 100) -> float:
    with cuju.BatchEnvironment(cenario, environment_count=envs, device=device, threads=threads, seed=1) as b:
        dev = b.torch_device
        g = torch.Generator(device=dev).manual_seed(0)
        b.reset()
        acoes = [torch.randint(0, 19, (envs, b.agents), dtype=torch.int32, generator=g, device=dev)
                 for _ in range(aquecimento + passos)]
        for a in acoes[:aquecimento]:
            b.step(a)
        if device != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for a in acoes[aquecimento:]:
            b.step(a)
        if device != "cpu":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return envs * passos / dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cenarios", nargs="+", default=["5_vs_5_l4_r0", "5_vs_5_l1_r0", "5_vs_5_l4_r4"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", nargs="+", type=int, default=[1, 4, 10], help="só CPU")
    p.add_argument("--envs-por-thread", nargs="+", type=int, default=[1, 16], help="só CPU")
    p.add_argument("--envs", nargs="+", type=int, default=[1024, 4096, 8192, 16384], help="só GPU")
    p.add_argument("--saida", default=None, help="pasta para resumo.json (uso pelo baterias.lancar)")
    a = p.parse_args()
    linhas = []
    print("cenario,device,threads,envs,passos_por_s")
    for c in a.cenarios:
        if a.device == "cpu":
            combos = [(t, t * e) for t in a.threads for e in a.envs_por_thread]
        else:
            combos = [(0, e) for e in a.envs]
        for t, e in combos:
            sps = medir(c, e, t, a.device)
            linhas.append(dict(cenario=c, device=a.device, threads=t, envs=e, passos_por_s=round(sps)))
            print(f"{c},{a.device},{t},{e},{sps:.0f}", flush=True)
    if a.saida:
        os.makedirs(a.saida, exist_ok=True)
        json.dump(linhas, open(os.path.join(a.saida, "resumo.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
