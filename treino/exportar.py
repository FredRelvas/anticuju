"""Exporta um checkpoint (.pt) para uma pasta de submissão da arena.

    python -m treino.exportar runs/<exp>/melhor.pt --saida teams/<nome> [--agentes N] [--estocastico]

Sem --agentes, usa o número de jogadores do treino (o `cfg` gravado no checkpoint).
O agente determinístico tem anticongelamento (`--parado-max`, padrão 30 passos): com a bola imóvel há
3 s, sorteia da própria política em vez da ação mais provável (`--parado-modo sorteio`), o que desfaz o
ponto fixo em que a IA segura a bola parada e a argmax repete "pare"; ou joga como o template, que vai
na bola (`--parado-modo template`, o v2: contra um time de estátuas o sorteio não destrava, porque a
rede também "fica parada" ali; padrão desde 04/11). Fora disso, joga a ação mais provável (DIARIO, 03/11).

A pasta gerada é autocontida (a arena só deixa importar a própria pasta e os pacotes da imagem):
  agent.py            numpy puro: obs_np (copiada de treino/features.py) + forward da MLP
  weights/politica.npz  pesos + estatísticas de normalização
  manifest.yml
  probe.pkl           (obs, ação) gravados com a rede TORCH em partidas do cuju — o arena.check
                      reproduz pela submissão e reprova se < 90 % bater. É a defesa contra
                      "funciona no treino, lixo no torneio".
"""
from __future__ import annotations

import argparse
import inspect
import os
import pickle

import numpy as np
import torch
import cuju

from treino import features
from treino.features import obs_torch, raw_para_dicts, VERSAO_POR_DIM
from treino.rede import carrega

AGENTE = '''"""Agente exportado de {origem}. Gerado por treino/exportar.py — não editar à mão."""
import os

import numpy as np

{features}

VERSAO = {versao}

# o template do professor (experimentos/adversarios/template/agent.py): corre para a bola; com a bola, conduz para o gol e chuta perto
_DIRECOES = [5, 4, 3, 2, 1, 8, 7, 6]   # right, top_right, top, top_left, left, bottom_left, bottom, bottom_right


def _template(obs):
    me = obs["active"]
    pos = np.asarray(obs["left_team"][me], dtype=np.float64)
    bola = np.asarray(obs["ball"][:2], dtype=np.float64)
    gol = np.array([1.0, 0.0])
    tem = obs["ball_owned_team"] == 0 and obs["ball_owned_player"] == me
    if tem and np.linalg.norm(gol - pos) < 0.3:
        return 12
    dx, dy = (gol if tem else bola) - pos
    return _DIRECOES[int(np.round(np.arctan2(-dy, dx) / (np.pi / 4))) % 8]


class Agent:
    def __init__(self, path):
        w = np.load(os.path.join(path, "weights", "politica.npz"))
        self.normalizar = bool(w["normalizar"])
        self.media = w["media"].astype(np.float32)
        self.desvio = np.sqrt(w["var"].astype(np.float32) + np.float32(1e-8))
        self.clip = np.float32(w["clip"])
        n = int(w["n_camadas"])
        self.camadas = [(w[f"W{{i}}"].astype(np.float32), w[f"b{{i}}"].astype(np.float32)) for i in range(n)]
        self.ativacao = str(w["ativacao"])
        self.deterministico = {deterministico}
        # Anticongelamento: com a bola imóvel há PARADO_MAX passos seguidos, sorteia da própria política
        # em vez da ação mais provável (DIARIO, 03/11: a IA segura a bola parada e a argmax repete
        # "pare" até o fim). 0 = desligado. O sorteio recomeça igual a cada partida (seed fixa no reset).
        self.parado_max = {parado_max}
        self.parado_modo = {parado_modo!r}   # "sorteio" (sorteia da rede) ou "template" (vai na bola)
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(0)
        self.bola_ant = None
        self.parado = 0

    def act(self, observations):
        bola = np.asarray(observations[0]["ball"][:2], dtype=np.float64)
        imovel = self.bola_ant is not None and float(np.hypot(*(bola - self.bola_ant))) < 1e-4
        self.parado = self.parado + 1 if imovel else 0
        self.bola_ant = bola
        x = np.stack([obs_np(o, VERSAO) for o in observations]).astype(np.float32)
        if self.normalizar:
            x = np.clip((x - self.media) / self.desvio, -self.clip, self.clip)
        h = x
        for i, (W, b) in enumerate(self.camadas):
            h = h @ W.T + b
            if i < len(self.camadas) - 1:
                h = np.tanh(h) if self.ativacao == "tanh" else np.maximum(h, 0.0)
        travado = bool(self.parado_max) and self.parado >= self.parado_max
        if self.deterministico and not travado:
            return [int(a) for a in h.argmax(-1)]
        if self.deterministico and self.parado_modo == "template":
            return [int(_template(o)) for o in observations]
        p = np.exp(h - h.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        return [int(self.rng.choice(len(pi), p=pi)) for pi in p]
'''


def _features_src() -> str:
    partes = ["PASSOS_PARTIDA = 3001.0", "",
              inspect.getsource(features.simple115v2_np), inspect.getsource(features.ego_np),
              inspect.getsource(features.obs_np)]
    return "\n".join(partes)


def exporta(ckpt: str, saida: str, agentes: int = 4, deterministico: bool = True, time_nome: str | None = None,
            descricao: str = "", probe_passos: int = 400, probe_envs: int = 2, parado_max: int = 30,
            parado_modo: str = "template"):
    modelo = carrega(ckpt).eval()
    os.makedirs(os.path.join(saida, "weights"), exist_ok=True)
    lineares = [m for m in modelo.ator if isinstance(m, torch.nn.Linear)]
    pesos = {f"W{i}": l.weight.detach().numpy() for i, l in enumerate(lineares)}
    pesos.update({f"b{i}": l.bias.detach().numpy() for i, l in enumerate(lineares)})
    np.savez(os.path.join(saida, "weights", "politica.npz"), n_camadas=len(lineares),
             normalizar=modelo.normalizar, media=modelo.norm.media.numpy(), var=modelo.norm.var.numpy(),
             clip=modelo.norm.clip, ativacao=modelo.config["ativacao"], **pesos)
    with open(os.path.join(saida, "agent.py"), "w", encoding="utf-8") as f:
        f.write(AGENTE.format(origem=ckpt, features=_features_src(), deterministico=deterministico,
                              versao=VERSAO_POR_DIM[modelo.config["dim_obs"]], parado_max=int(parado_max),
                              parado_modo=parado_modo))
    nome = time_nome or os.path.basename(os.path.normpath(saida))
    with open(os.path.join(saida, "manifest.yml"), "w", encoding="utf-8") as f:
        f.write(f"team: {nome}\nmembers: []\ncontrolled_players: {agentes}\n"
                f"deterministic: {'true' if deterministico else 'false'}\n"
                f"description: >\n  {descricao or 'PPO/BC sobre o cuju, exportado de ' + ckpt}\n")
    if deterministico:
        _grava_probe(modelo, saida, agentes, probe_passos, probe_envs)
    _confere(saida, modelo, agentes)
    return saida


@torch.no_grad()
def _grava_probe(modelo, saida, agentes, passos, envs):
    """Probe no formato 1 do arena/probe.py, com obs no formato do dict bruto do GRF."""
    b = cuju.BatchEnvironment(f"5_vs_5_l{agentes}_r0", environment_count=envs, device="cpu", with_raw=True,
                              seed=99, auto_reset=False)
    simple = b.reset()
    episodios = [[] for _ in range(envs)]
    versao = VERSAO_POR_DIM[modelo.config["dim_obs"]]
    for t in range(passos):
        raw = b.raw()
        f = obs_torch(simple, raw, versao)
        a = modelo.logits(f).argmax(-1)
        if t % 4 == 0:   # um a cada 4 passos: probe pequeno e espalhado pela partida
            for e in range(envs):
                obs = [raw_para_dicts(raw, e, i) for i in range(agentes)]
                episodios[e].append({"obs": obs, "actions": [int(x) for x in a[e]]})
        simple, _, _, _ = b.step(a.to(torch.int32))
    b.close()
    with open(os.path.join(saida, "probe.pkl"), "wb") as fp:
        pickle.dump({"format": 1, "controlled_players": agentes, "episodes": episodios}, fp,
                    protocol=pickle.HIGHEST_PROTOCOL)


def _confere(saida, modelo, agentes):
    """Carrega o agent.py gerado e compara com a rede torch no próprio probe."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("agente_exportado", os.path.join(saida, "agent.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ag = mod.Agent(saida)
    caminho = os.path.join(saida, "probe.pkl")
    if not os.path.exists(caminho):
        return
    with open(caminho, "rb") as fp:
        probe = pickle.load(fp)
    certo = total = 0
    for ep in probe["episodes"]:
        ag.reset()
        for passo in ep:
            certo += sum(int(x == y) for x, y in zip(ag.act(passo["obs"]), passo["actions"]))
            total += len(passo["actions"])
    print(f"exportado em {saida}: agent.py reproduz {certo}/{total} = {certo / total:.1%} das ações do probe")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--saida", required=True)
    p.add_argument("--agentes", type=int, default=None,
                   help="jogadores controlados; padrão: o do treino (cfg do checkpoint), ou 4")
    p.add_argument("--estocastico", action="store_true")
    p.add_argument("--time", default=None)
    p.add_argument("--descricao", default="")
    p.add_argument("--parado-max", type=int, default=30,
                   help="anticongelamento: com a bola imóvel há N passos (padrão 30 = 3 s), sorteia da "
                        "política em vez da ação mais provável; 0 desliga (DIARIO, 03/11)")
    p.add_argument("--parado-modo", choices=["sorteio", "template"], default="template",
                   help="com a bola parada: jogar como o template, que vai na bola (v2, padrão desde 04/11: na "
                        "arena, 10V contra estátuas, onde o sorteio fazia 9 empates) ou sortear da rede (v1)")
    a = p.parse_args()
    if a.agentes is None:
        from treino.rede import agentes_do_treino
        a.agentes = agentes_do_treino(a.ckpt)
        print(f"controlled_players: {a.agentes} (do treino)")
    exporta(a.ckpt, a.saida, a.agentes, not a.estocastico, a.time, a.descricao, parado_max=a.parado_max,
            parado_modo=a.parado_modo)


if __name__ == "__main__":
    main()
