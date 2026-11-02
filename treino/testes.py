"""Testes de consistência que protegem contra "funciona no treino, lixo no torneio".

    python -m treino.testes

1. obs_np (submissão, numpy, dict do GRF) == obs_torch (treino, cuju em lote), bit a bit,
   inclusive para agentes da direita (visão espelhada) e com ações aleatórias por ~600 passos.
2. obs_de_estado (o que o planejador do modelo de mundo reconstrói) == obs real.
"""
import numpy as np
import torch
import cuju

from treino.features import obs_np, obs_torch, raw_para_dicts, DIM_POR_VERSAO


def testa_features(passos: int = 600, E: int = 4, versao: int = 1):
    with cuju.BatchEnvironment("5_vs_5_l4_r4", environment_count=E, device="cpu", with_raw=True, seed=7) as b:
        b.reset()
        g = torch.Generator().manual_seed(0)
        piores = 0.0
        for t in range(passos):
            obs, _, _, _ = b.step(torch.randint(0, 19, (E, b.agents), dtype=torch.int32, generator=g))
            raw = b.raw()
            ft = obs_torch(obs, raw, versao)
            assert ft.shape[-1] == DIM_POR_VERSAO[versao]
            if t % 37 == 0:
                for e in range(E):
                    for a in range(b.agents):
                        fn = obs_np(raw_para_dicts(raw, e, a), versao)
                        dif = float(np.abs(fn - ft[e, a].numpy()).max())
                        piores = max(piores, dif)
        assert piores == 0.0, f"obs_np difere de obs_torch: {piores}"
    print(f"features v{versao} ok: obs_np == obs_torch bit a bit em {passos} passos, {E} envs x 8 agentes")


def testa_obs_de_estado(passos: int = 200, E: int = 4):
    """A obs que o planejador monta a partir do estado global (treino/mundo.py) tem de ser a mesma
    que o simulador entrega — senão a política "imagina" num espaço diferente do que treinou."""
    from treino.mundo import estado, obs_de_estado
    with cuju.BatchEnvironment("5_vs_5_l4_r0", environment_count=E, device="cpu", with_raw=True, seed=11,
                               threads=1) as b:
        simple = b.reset()
        g = torch.Generator().manual_seed(1)
        pior = 0.0
        for _ in range(passos):
            simple, _, _, _ = b.step(torch.randint(0, 19, (E, 4), dtype=torch.int32, generator=g))
            raw = b.raw()
            real = obs_torch(simple, raw)
            c, d, m = estado(raw)
            placar = raw["score"][:, 0].float()
            rec = obs_de_estado(c, d, m, raw["active"].long(), real[..., 115:125], raw["steps_left"][:, 0],
                                placar[:, 0] - placar[:, 1])
            pior = max(pior, float((rec - real).abs().max()))
        assert pior == 0.0, f"obs_de_estado difere da obs real: {pior}"
    print(f"obs_de_estado ok: reconstrução == obs real em {passos} passos")


if __name__ == "__main__":
    testa_features(versao=1)
    testa_features(versao=2)
    testa_obs_de_estado()
