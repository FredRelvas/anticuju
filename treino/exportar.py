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
import json
import os
import pickle

import numpy as np
import torch
import cuju

from treino import features, memoria
from treino.features import obs_torch, raw_para_dicts, VERSAO_POR_DIM
from treino.memoria import MemoriaLote, junta
from treino.rede import carrega

AGENTE = '''"""Agente exportado de {origem}. Gerado por treino/exportar.py — não editar à mão."""
import os

import numpy as np

{features}

VERSAO = {versao}
MEMORIA = {memoria}   # memória da partida (treino/memoria.py): médias dos sinais do adversário em várias escalas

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
        # uma rede (politica.npz) ou várias (politica_0.npz, politica_1.npz...), que jogam pela média das probabilidades
        pasta = os.path.join(path, "weights")
        self.redes = [self._carrega(os.path.join(pasta, a))
                      for a in sorted(os.listdir(pasta)) if a.startswith("politica") and a.endswith(".npz")]
        self.deterministico = {deterministico}
        # > 0: em vez da ação mais provável, sorteia de softmax(logits / T), com o gerador semeado a cada partida
        # (o agente continua reproduzível); o anticongelamento continua igual
        self.temperatura = {temperatura}
        # Anticongelamento: com a bola imóvel há PARADO_MAX passos seguidos, sorteia da própria política
        # em vez da ação mais provável (DIARIO, 03/11: a IA segura a bola parada e a argmax repete
        # "pare" até o fim). 0 = desligado. O sorteio recomeça igual a cada partida (seed fixa no reset).
        self.parado_max = {parado_max}
        self.parado_modo = {parado_modo!r}   # "sorteio" (sorteia da rede) ou "template" (vai na bola)
        self.alfas = alfas_np()
        self.reset()

    @staticmethod
    def _carrega(arquivo):
        w = np.load(arquivo)
        n = int(w["n_camadas"])
        return dict(normalizar=bool(w["normalizar"]), media=w["media"].astype(np.float32),
                    desvio=np.sqrt(w["var"].astype(np.float32) + np.float32(1e-8)), clip=np.float32(w["clip"]),
                    camadas=[(w[f"W{{i}}"].astype(np.float32), w[f"b{{i}}"].astype(np.float32)) for i in range(n)],
                    ativacao=str(w["ativacao"]))

    @staticmethod
    def _logits(r, x):
        if r["normalizar"]:
            x = np.clip((x - r["media"]) / r["desvio"], -r["clip"], r["clip"])
        h = x
        for i, (W, b) in enumerate(r["camadas"]):
            h = h @ W.T + b
            if i < len(r["camadas"]) - 1:
                h = np.tanh(h) if r["ativacao"] == "tanh" else np.maximum(h, 0.0)
        return h

    def reset(self):
        self.rng = np.random.default_rng(0)
        self.bola_ant = None
        self.parado = 0
        self.mem = np.zeros((len(MEIAS_VIDAS), N_SINAIS), dtype=np.float32)
        self.mem_n = 0
        self.relogio_ant = None

    def _memoria(self, o):
        """Um passo da memória com os sinais do time (o dict de qualquer jogador nosso). A arena chama reset() a
        cada partida; o relógio que volta a subir também recomeça a memória, por garantia."""
        relogio = int(o["steps_left"])
        if self.relogio_ant is not None and relogio > self.relogio_ant:
            self.mem[:] = 0.0
            self.mem_n = 0
        self.relogio_ant = relogio
        self.mem_n += 1
        a = np.maximum(self.alfas, np.float32(1.0) / np.float32(self.mem_n))
        self.mem = self.mem + a[:, None] * (sinais_np(o)[None, :] - self.mem)
        return self.mem.reshape(-1)

    def act(self, observations):
        bola = np.asarray(observations[0]["ball"][:2], dtype=np.float64)
        imovel = self.bola_ant is not None and float(np.hypot(*(bola - self.bola_ant))) < 1e-4
        self.parado = self.parado + 1 if imovel else 0
        self.bola_ant = bola
        x = np.stack([obs_np(o, VERSAO) for o in observations]).astype(np.float32)
        if MEMORIA:
            m = self._memoria(observations[0])
            x = np.concatenate([x, np.broadcast_to(m, (x.shape[0], m.shape[0]))], axis=1)
        if len(self.redes) == 1:
            h = self._logits(self.redes[0], x)
        else:
            p = 0.0
            for r in self.redes:
                hr = self._logits(r, x)
                e = np.exp(hr - hr.max(-1, keepdims=True))
                p = p + e / e.sum(-1, keepdims=True)
            h = np.log(p / len(self.redes) + 1e-12)
        travado = bool(self.parado_max) and self.parado >= self.parado_max
        if self.deterministico and not travado:
            if self.temperatura > 0:
                q = np.exp((h - h.max(-1, keepdims=True)) / self.temperatura)
                q /= q.sum(-1, keepdims=True)
                return [int(self.rng.choice(len(qi), p=qi)) for qi in q]
            return [int(a) for a in h.argmax(-1)]
        if self.deterministico and self.parado_modo == "template":
            return [int(_template(o)) for o in observations]
        p = np.exp(h - h.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        return [int(self.rng.choice(len(pi), p=pi)) for pi in p]
'''


def _features_src() -> str:
    partes = ["PASSOS_PARTIDA = 3001.0", f"MEIAS_VIDAS = {memoria.MEIAS_VIDAS!r}", f"N_SINAIS = {memoria.N_SINAIS}", "",
              inspect.getsource(features.simple115v2_np), inspect.getsource(features.ego_np),
              inspect.getsource(features.rel_np),
              inspect.getsource(features.obs_np), inspect.getsource(memoria.alfas_np),
              inspect.getsource(memoria.sinais_np)]
    return "\n".join(partes)


class _Media(torch.nn.Module):
    """Várias redes jogando pela média das probabilidades (a mesma conta do agent.py), para gravar o probe."""

    def __init__(self, redes):
        super().__init__()
        self.redes = torch.nn.ModuleList(redes)
        self.config = redes[0].config

    def logits(self, obs):
        return torch.log(torch.stack([torch.softmax(r.logits(obs), -1) for r in self.redes]).mean(0) + 1e-12)


def exporta(ckpt, saida: str, agentes: int = 4, deterministico: bool = True, time_nome: str | None = None,
            descricao: str = "", probe_passos: int = 400, probe_envs: int = 2, parado_max: int = 30,
            parado_modo: str = "template", temperatura: float = 0.0, membros=()):
    """`ckpt`: um .pt ou uma lista deles (conjunto: as redes jogam pela média das probabilidades; precisam ter a
    mesma observação). `temperatura` > 0: sorteia de softmax(logits / T) em vez da ação mais provável."""
    ckpts = [ckpt] if isinstance(ckpt, str) else list(ckpt)
    redes = [carrega(c).eval() for c in ckpts]
    chave = lambda m: (m.config["dim_obs"], m.config.get("dim_mem", 0))
    if any(chave(m) != chave(redes[0]) for m in redes):
        raise SystemExit("as redes de um conjunto precisam da mesma observação (dim_obs e memória)")
    modelo = redes[0] if len(redes) == 1 else _Media(redes)
    os.makedirs(os.path.join(saida, "weights"), exist_ok=True)
    for j, rede in enumerate(redes):
        lineares = [m for m in rede.ator if isinstance(m, torch.nn.Linear)]
        pesos = {f"W{i}": l.weight.detach().numpy() for i, l in enumerate(lineares)}
        pesos.update({f"b{i}": l.bias.detach().numpy() for i, l in enumerate(lineares)})
        np.savez(os.path.join(saida, "weights", "politica.npz" if len(redes) == 1 else f"politica_{j}.npz"),
                 n_camadas=len(lineares), normalizar=rede.normalizar, media=rede.norm.media.numpy(),
                 var=rede.norm.var.numpy(), clip=rede.norm.clip, ativacao=rede.config["ativacao"], **pesos)
    with open(os.path.join(saida, "agent.py"), "w", encoding="utf-8") as f:
        f.write(AGENTE.format(origem=" + ".join(ckpts) + (f", temperatura {temperatura}" if temperatura else ""),
                              features=_features_src(), deterministico=deterministico,
                              versao=VERSAO_POR_DIM[modelo.config["dim_obs"]], parado_max=int(parado_max),
                              parado_modo=parado_modo, memoria=bool(modelo.config.get("dim_mem")),
                              temperatura=float(temperatura)))
    nome = time_nome or os.path.basename(os.path.normpath(saida))
    with open(os.path.join(saida, "manifest.yml"), "w", encoding="utf-8") as f:
        f.write(f"team: {nome}\nmembers: {json.dumps(list(membros), ensure_ascii=False)}\n"
                f"controlled_players: {agentes}\n"
                f"deterministic: {'true' if deterministico else 'false'}\n"
                f"description: >\n  {descricao or 'PPO/BC sobre o cuju, exportado de ' + ' + '.join(ckpts)}\n")
    if deterministico:
        _grava_probe(modelo, saida, agentes, probe_passos, probe_envs)
    _confere(saida, modelo, agentes, temperatura_zero=temperatura > 0)
    if deterministico and temperatura > 0:
        # Com sorteio, o probe que vai para a arena é gravado pelo próprio agent.py (todos os passos, gerador semeado
        # no reset): o arena.check o reproduz. A rede já foi conferida contra o torch, na ação mais provável, acima.
        _grava_probe_agente(saida, agentes, probe_passos, probe_envs)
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
    # com memória, o agent.py precisa de TODOS os passos do episódio (o estado dele anda um passo por act)
    mem = MemoriaLote(envs, "cpu") if modelo.config.get("dim_mem") else None
    for t in range(passos):
        raw = b.raw()
        f = obs_torch(simple, raw, versao)
        if mem is not None:
            mem.atualiza(raw, 0)
            f = junta(f, mem.vetor())
        a = modelo.logits(f).argmax(-1)
        if mem is not None or t % 4 == 0:   # sem memória, um a cada 4 passos: probe pequeno e espalhado pela partida
            for e in range(envs):
                obs = [raw_para_dicts(raw, e, i) for i in range(agentes)]
                episodios[e].append({"obs": obs, "actions": [int(x) for x in a[e]]})
        simple, _, _, _ = b.step(a.to(torch.int32))
    b.close()
    with open(os.path.join(saida, "probe.pkl"), "wb") as fp:
        pickle.dump({"format": 1, "controlled_players": agentes, "episodes": episodios}, fp,
                    protocol=pickle.HIGHEST_PROTOCOL)


@torch.no_grad()
def _grava_probe_agente(saida, agentes, passos, envs):
    """Probe gravado pelo agent.py exportado (para um agente que sorteia), em todos os passos do episódio."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("agente_probe", os.path.join(saida, "agent.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ags = [mod.Agent(saida) for _ in range(envs)]
    b = cuju.BatchEnvironment(f"5_vs_5_l{agentes}_r0", environment_count=envs, device="cpu", with_raw=True,
                              seed=99, auto_reset=False)
    b.reset()
    episodios = [[] for _ in range(envs)]
    for _ in range(passos):
        raw = b.raw()
        acoes = torch.zeros((envs, agentes), dtype=torch.int32)
        for e in range(envs):
            obs = [raw_para_dicts(raw, e, i) for i in range(agentes)]
            a = ags[e].act(obs)
            episodios[e].append({"obs": obs, "actions": [int(x) for x in a]})
            acoes[e] = torch.tensor(a, dtype=torch.int32)
        b.step(acoes)
    b.close()
    with open(os.path.join(saida, "probe.pkl"), "wb") as fp:
        pickle.dump({"format": 1, "controlled_players": agentes, "episodes": episodios}, fp,
                    protocol=pickle.HIGHEST_PROTOCOL)


def _confere(saida, modelo, agentes, temperatura_zero=False):
    """Carrega o agent.py gerado e compara com a rede torch no próprio probe (`temperatura_zero`: confere a ação
    mais provável de um agente que sorteia)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("agente_exportado", os.path.join(saida, "agent.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ag = mod.Agent(saida)
    if temperatura_zero:
        ag.temperatura = 0.0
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
    p.add_argument("ckpt", nargs="+", help="um .pt, ou vários para um conjunto (média das probabilidades)")
    p.add_argument("--saida", required=True)
    p.add_argument("--agentes", type=int, default=None,
                   help="jogadores controlados; padrão: o do treino (cfg do checkpoint), ou 4")
    p.add_argument("--estocastico", action="store_true")
    p.add_argument("--temperatura", type=float, default=0.0,
                   help="> 0: sorteia de softmax(logits / T) em vez da ação mais provável, mantendo o anticongelamento "
                        "(T=0,3 subiu +0,42 contra o GRF MARL no cuju; DIARIO, 10/11)")
    p.add_argument("--time", default=None)
    p.add_argument("--descricao", default="")
    p.add_argument("--membros", default="", help="nomes da equipe no manifest, separados por ponto e vírgula "
                   "(27/11: a pasta sai como no dia da entrega)")
    p.add_argument("--parado-max", type=int, default=30,
                   help="anticongelamento: com a bola imóvel há N passos (padrão 30 = 3 s), sorteia da "
                        "política em vez da ação mais provável; 0 desliga (DIARIO, 03/11)")
    p.add_argument("--parado-modo", choices=["sorteio", "template"], default="template",
                   help="com a bola parada: jogar como o template, que vai na bola (v2, padrão desde 04/11: na "
                        "arena, 10V contra estátuas, onde o sorteio fazia 9 empates) ou sortear da rede (v1)")
    a = p.parse_args()
    if a.agentes is None:
        from treino.rede import agentes_do_treino
        a.agentes = agentes_do_treino(a.ckpt[0])
        print(f"controlled_players: {a.agentes} (do treino)")
    exporta(a.ckpt if len(a.ckpt) > 1 else a.ckpt[0], a.saida, a.agentes, not a.estocastico, a.time, a.descricao,
            parado_max=a.parado_max, parado_modo=a.parado_modo, temperatura=a.temperatura,
            membros=[m.strip() for m in a.membros.split(";") if m.strip()])


if __name__ == "__main__":
    main()
