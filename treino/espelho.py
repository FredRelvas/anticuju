"""O campo espelhado de cima para baixo (y -> -y), para testar se a política é simétrica (DIARIO, 07/11).

`Espelhado(rede)` vê a observação refletida e devolve as ações refletidas (cima <-> baixo). O jogo é
simétrico nesse eixo, então uma política simétrica jogaria igual. Uso:
    python -m treino.avaliacao runs/<run>/final.pt --espelho --parado-max 30 --dificuldade 0.05 1.0
"""
import torch
from torch import nn

# componentes y na obs_v1/v2 (só os slots 0-4 de cada time: os slots 5-10 são -1 fixos em 5_vs_5)
_Y_SIMPLE = ([2 * i + 1 for i in range(5)] + [22 + 2 * i + 1 for i in range(5)] +
             [44 + 2 * i + 1 for i in range(5)] + [66 + 2 * i + 1 for i in range(5)] + [89, 92])
_Y_EGO = [128, 130, 132, 135, 139]          # pos, vel, bola - pos, gol - pos, adversário mais perto - pos
_Y_REL = [141 + 2 * k + 1 for k in range(10)]  # obs_v3: a posição relativa dos 10 jogadores (as distâncias não mudam)
STICKY = slice(115, 125)
STICKY_ESPELHO = [0, 7, 6, 5, 4, 3, 2, 1, 8, 9]  # left, top_left..bottom_left, sprint, dribble
# ação espelhada: top_left<->bottom_left (2, 8), top<->bottom (3, 7), top_right<->bottom_right (4, 6)
ACAO_ESPELHO = [0, 1, 8, 7, 6, 5, 4, 3, 2] + list(range(9, 19))


def espelhar_obs(f: torch.Tensor, dim_base: int | None = None) -> torch.Tensor:
    """`dim_base`: o tamanho da observação sem a memória (que vem no fim e não muda no espelho); padrão, a f inteira."""
    d = f.shape[-1] if dim_base is None else dim_base
    y = _Y_SIMPLE + (_Y_EGO if d >= 141 else []) + (_Y_REL if d >= 171 else [])
    g = f.clone()
    g[..., y] = -g[..., y]
    g[..., STICKY] = f[..., STICKY][..., STICKY_ESPELHO]
    return g


class Espelhado(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.config = base.config

    def logits(self, obs):
        return self.base.logits(espelhar_obs(obs, self.config["dim_obs"]))[..., ACAO_ESPELHO]

    @torch.no_grad()
    def age(self, obs, deterministico: bool = False):
        lg = self.logits(obs)
        if deterministico:
            return lg.argmax(-1)
        return torch.distributions.Categorical(logits=lg).sample()
