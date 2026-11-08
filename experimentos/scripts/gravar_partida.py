"""Grava uma partida do cuju para o renderizador 3D (cuju 0.2.0, `cuju.render`).

    python experimentos/scripts/gravar_partida.py runs/<run>/final.pt                       # contra a IA 0,05
    python experimentos/scripts/gravar_partida.py runs/<run>/final.pt --adversario teams/grf_GKBug_v0
    python experimentos/scripts/gravar_partida.py runs/<run>/final.pt --espelho --titulo "s3 espelhada"
    cuju render serve --open                                                                # e assistir

O nosso agente joga à esquerda com o anticongelamento do agente exportado (template com a bola parada
há 3 s). O adversário é a IA do jogo (`--dificuldade`) ou uma pasta de submissão da arena (o `agent.py`
dela, chamado com os dicts brutos, como na arena). O renderizador lê o estado sem mudá-lo: a partida
gravada é a mesma que o treino veria. A gravação vai para a biblioteca do renderizador (~/.cuju/render).
"""
import argparse
import importlib.util
import os
import sys

import torch
import cuju
import cuju.render

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from treino.features import obs_torch, raw_para_dicts          # noqa: E402
from treino.imitacao import acao_template                       # noqa: E402
from treino.rede import carrega, agentes_do_treino              # noqa: E402


def carrega_pasta(pasta):
    spec = importlib.util.spec_from_file_location("agente_" + os.path.basename(pasta).replace("-", "_"),
                                                  os.path.join(pasta, "agent.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.Agent(pasta)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modelo")
    p.add_argument("--adversario", default=None, help="pasta de submissão (padrão: a IA do jogo)")
    p.add_argument("--dificuldade", type=float, default=None, help="dificuldade da IA adversária")
    p.add_argument("--espelho", action="store_true", help="o nosso agente joga com o campo espelhado")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--titulo", default=None)
    p.add_argument("--nome", default="anticuju")
    a = p.parse_args()

    m = carrega(a.modelo)
    m.eval()
    if a.espelho:
        from treino.espelho import Espelhado
        m = Espelhado(m)
    A = agentes_do_treino(a.modelo)
    adv = carrega_pasta(a.adversario) if a.adversario else None
    R = 4 if adv else 0
    dif = None if a.dificuldade is None else [(None, a.dificuldade)]
    b = cuju.BatchEnvironment(f"5_vs_5_l{A}_r{R}", environment_count=1, device="cpu", auto_reset=False,
                              with_raw=True, seed=a.seed, difficulty=dif)
    nome_adv = os.path.basename(a.adversario.rstrip("/")) if adv else f"IA {a.dificuldade or 0.05}"
    titulo = a.titulo or f"{a.nome} x {nome_adv}"
    rec = cuju.render.Recorder(b, environment=0, title=titulo,
                               teams=[{"name": a.nome, "color": [52, 152, 219]}, {"name": nome_adv}])
    simple = b.reset()
    rec.capture()
    if adv is not None:
        adv.reset()
    acoes = torch.zeros((1, b.agents), dtype=torch.int32)
    bola_ant, parado = None, 0
    for _ in range(3001):
        raw = b.raw()
        bola = raw["ball"][0, 0, :2].clone()
        parado = parado + 1 if (bola_ant is not None and float((bola - bola_ant).norm()) < 1e-4) else 0
        bola_ant = bola
        with torch.no_grad():
            nosso = m.age(obs_torch(simple, raw, 2 if m.config["dim_obs"] == 141 else 1)[:, :A], True)
        if parado >= 30:            # anticongelamento do agente exportado (modo template)
            nosso = acao_template({k: v[:, :A] for k, v in raw.items()})
        acoes[0, :A] = nosso[0].to(torch.int32)
        if adv is not None:
            obs_adv = [raw_para_dicts(raw, 0, A + j) for j in range(4)]
            acoes[0, A:A + 4] = torch.tensor(adv.act(obs_adv), dtype=torch.int32)
        simple, _, done, _ = b.step(acoes)
        caminho = rec.capture(done)
        if bool(done[0]):
            break
    placar = b.raw()["score"][0, 0].tolist()
    print(f"{titulo}: {placar[0]}-{placar[1]} | gravado em {caminho or rec.saved}")


if __name__ == "__main__":
    main()
