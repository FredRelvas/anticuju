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
    def __init__(self, dim_obs: int = DIM_OBS, n_acoes: int = N_ACOES, ocultas=(256, 256),
                 ativacao: str = "tanh", normalizar: bool = True):
        super().__init__()
        act = {"tanh": nn.Tanh, "relu": nn.ReLU}[ativacao]
        self.config = dict(dim_obs=dim_obs, n_acoes=n_acoes, ocultas=list(ocultas), ativacao=ativacao,
                           normalizar=normalizar)
        self.norm = NormCorrente(dim_obs)
        self.normalizar = normalizar
        self.ator = _mlp(dim_obs, ocultas, n_acoes, act, 0.01)
        self.critico = _mlp(dim_obs, ocultas, 1, act, 1.0)

    def _prep(self, obs):
        return self.norm(obs) if self.normalizar else obs

    def forward(self, obs):
        x = self._prep(obs)
        return self.ator(x), self.critico(x).squeeze(-1)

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
