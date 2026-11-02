"""Vazão do GRF ORIGINAL (o motor da arena) nesta máquina, para comparar com o cuju.

    docker compose run --rm arena python experimentos/scripts/sonda_grf.py --agentes 4 --passos 3000

Um processo, sem render, `simple115v2`, ações aleatórias, como o benchmark do autor do cuju.
"""
import argparse
import time

import numpy as np
from gfootball.env import create_environment


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agentes", type=int, default=4)
    p.add_argument("--passos", type=int, default=3000)
    a = p.parse_args()
    env = create_environment("5_vs_5", representation="simple115v2", rewards="scoring,checkpoints",
                             number_of_left_players_agent_controls=a.agentes, render=False)
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(100):
        env.step(rng.integers(0, 19, a.agentes).tolist())
    t0 = time.perf_counter()
    n = 0
    for _ in range(a.passos):
        _, _, done, _ = env.step(rng.integers(0, 19, a.agentes).tolist())
        n += 1
        if done:
            env.reset()
    dt = time.perf_counter() - t0
    print(f"GRF 5_vs_5 com {a.agentes} agentes: {n / dt:.0f} passos/s (1 processo, {n} passos em {dt:.1f}s)")


if __name__ == "__main__":
    main()
