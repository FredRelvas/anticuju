"""Ator-crítico MLP com normalização de observação DENTRO da rede (buffers salvos com os pesos).

A normalização mora na rede, e não num wrapper, porque estatística de wrapper não vai para a
submissão (armadilha registrada no CLAUDE.md §7). Os buffers são exportados junto dos pesos.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from treino.features import DIM_OBS

N_ACOES = 19


class NormCorrente(nn.Module):
    """Média/variância correntes (Welford em lote), com clip. Atualizada só por `atualiza`."""

    def __init__(self, dim: int, clip: float = 5.0):
        super().__init__()
        self.register_buffer("media", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("n", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def atualiza(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        m, v, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = m - self.media
        tot = self.n + n
        self.media += delta * n / tot
        self.var = (self.var * self.n + v * n + delta ** 2 * self.n * n / tot) / tot
        self.n = tot

    def forward(self, x):
        return ((x - self.media) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)


def _mlp(entrada, ocultas, saida, ativacao, ganho_final):
    camadas, d = [], entrada
    for h in ocultas:
        lin = nn.Linear(d, h)
        nn.init.orthogonal_(lin.weight, math.sqrt(2))
        nn.init.zeros_(lin.bias)
        camadas += [lin, ativacao()]
        d = h
    fim = nn.Linear(d, saida)
    nn.init.orthogonal_(fim.weight, ganho_final)
    nn.init.zeros_(fim.bias)
    return nn.Sequential(*camadas, fim)


class AtorCritico(nn.Module):
    """`dim_obs` é a observação de base (obs_v1/v2); com `dim_mem` > 0 a entrada tem mais a memória da partida
    (treino/memoria.py) no fim. Com `n_aux` > 0 há uma cabeça auxiliar, sobre a última camada oculta do ator, que
    adivinha contra quem é a partida (`classes_aux`): só treino, não vai para a submissão."""

    def __init__(self, dim_obs: int = DIM_OBS, n_acoes: int = N_ACOES, ocultas=(256, 256),
                 ativacao: str = "tanh", normalizar: bool = True, dim_mem: int = 0, n_aux: int = 0,
                 classes_aux=None):
        super().__init__()
        act = {"tanh": nn.Tanh, "relu": nn.ReLU}[ativacao]
        self.config = dict(dim_obs=dim_obs, n_acoes=n_acoes, ocultas=list(ocultas), ativacao=ativacao,
                           normalizar=normalizar)
        if dim_mem or n_aux:      # checkpoints sem memória continuam com o config de antes
            self.config.update(dim_mem=dim_mem, n_aux=n_aux, classes_aux=list(classes_aux or []))
        dim = dim_obs + dim_mem
        self.norm = NormCorrente(dim)
        self.normalizar = normalizar
        self.ator = _mlp(dim, ocultas, n_acoes, act, 0.01)
        self.critico = _mlp(dim, ocultas, 1, act, 1.0)
        self.aux = None
        if n_aux:
            self.aux = nn.Linear(list(ocultas)[-1], n_aux)
            nn.init.orthogonal_(self.aux.weight, 0.01)
            nn.init.zeros_(self.aux.bias)

    def _prep(self, obs):
        return self.norm(obs) if self.normalizar else obs

    def forward(self, obs):
        x = self._prep(obs)
        return self.ator(x), self.critico(x).squeeze(-1)

    def tudo(self, obs):
        """logits, valor e logits da cabeça auxiliar (do adversário), com uma passada só pelo ator."""
        x = self._prep(obs)
        h = self.ator[:-1](x)
        return self.ator[-1](h), self.critico(x).squeeze(-1), self.aux(h)

    def logits(self, obs):
        return self.ator(self._prep(obs))

    def valor(self, obs):
        return self.critico(self._prep(obs)).squeeze(-1)

    @torch.no_grad()
    def age(self, obs, deterministico: bool = False):
        lg = self.logits(obs)
        if deterministico:
            return lg.argmax(-1)
        return torch.distributions.Categorical(logits=lg).sample()


@torch.no_grad()
def amplia(modelo: AtorCritico, dim_mem: int, n_aux: int = 0, classes_aux=None) -> AtorCritico:
    """A mesma rede com `dim_mem` entradas novas no fim (memória) e, com `n_aux`, uma cabeça auxiliar nova.
    Os pesos das entradas novas começam em ZERO: a política e o valor ficam idênticos aos da rede original
    até o treino mexer neles. A normalização das entradas novas começa neutra (média 0, variância 1); o ppo.py
    a acerta com o primeiro rollout (sem efeito na política, porque os pesos ainda são zero)."""
    c = modelo.config
    d_ant = c["dim_obs"] + c.get("dim_mem", 0)
    novo = AtorCritico(c["dim_obs"], c["n_acoes"], c["ocultas"], c["ativacao"], c["normalizar"],
                       dim_mem=dim_mem, n_aux=n_aux, classes_aux=classes_aux).to(modelo.norm.media.device)
    sd = novo.state_dict()
    for k, v in modelo.state_dict().items():
        if k.startswith("aux."):
            continue
        if k in ("norm.media", "norm.var", "ator.0.weight", "critico.0.weight"):
            sd[k][..., :d_ant] = v
            if k.endswith("weight"):
                sd[k][..., d_ant:] = 0.0
        else:
            sd[k] = v.clone()
    novo.load_state_dict(sd)
    return novo


def carrega(caminho: str, map_location="cpu") -> AtorCritico:
    ck = torch.load(caminho, map_location=map_location, weights_only=False)
    m = AtorCritico(**ck["rede"])
    m.load_state_dict(ck["pesos"])
    return m


def agentes_do_treino(caminho: str, padrao: int = 4) -> int:
    """Quantos jogadores o checkpoint controlava no treino (o `cfg` gravado pelo ppo.py)."""
    ck = torch.load(caminho, map_location="cpu", weights_only=False)
    return int((ck.get("cfg") or {}).get("agentes", padrao))


def salva(modelo: AtorCritico, caminho: str, **extra):
    torch.save({"rede": modelo.config, "pesos": modelo.state_dict(), **extra}, caminho)
