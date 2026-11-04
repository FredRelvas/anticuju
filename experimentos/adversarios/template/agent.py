"""Agente scriptado de referência (o template do professor): sem aprendizado, sem pesos.

Corre até a bola; com a bola, conduz para o gol adversário e chuta quando está a menos de 0,3 dele.
Controla 1 jogador. Foi a nossa submissão (my_team/) até 04/11/2026, quando a receita v2 (imitar este
agente com obs_v2 + PPO) o venceu por ~3 gols por partida na arena (DIARIO, 04/11). Hoje é o
adversário de referência dos torneios locais (baterias/avaliar_arena.sh) e o professor da imitação
(treino/imitacao.py, acao_template).

O contrato da arena (enunciado do professor, seção da submissão):

- ``Agent(path)``: ``path`` é esta pasta; os pesos de um agente treinado são carregados dela. A arena
  só deixa importar esta pasta e os pacotes da imagem.
- ``reset()``: chamado a cada saída de bola de início de partida.
- ``act(observations) -> list[int]``: um dict bruto do GRF por jogador controlado
  (``controlled_players`` no manifest.yml), uma ação em ``[0, 19)`` para cada um, na mesma ordem.
  As observações são sempre do ponto de vista do nosso time: somos ``left_team`` e atacamos para
  x = +1, de qualquer lado do campo.

O jogador de cada observação é ``obs["active"]`` (índice em ``obs["left_team"]``), que pode mudar
durante a partida: nunca suponha um slot fixo por jogador.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# gfootball default action set (gfootball/env/football_action_set.py).
IDLE, LEFT, TOP_LEFT, TOP, TOP_RIGHT, RIGHT, BOTTOM_RIGHT, BOTTOM, BOTTOM_LEFT = range(9)
LONG_PASS, HIGH_PASS, SHORT_PASS, SHOT, SPRINT = 9, 10, 11, 12, 13
RELEASE_DIRECTION, RELEASE_SPRINT, SLIDING, DRIBBLE, RELEASE_DRIBBLE = 14, 15, 16, 17, 18

# Eight movement actions, counter-clockwise from "right" in field coordinates
# (y grows downwards in gfootball, so "top" is negative y).
_DIRECTIONS = [RIGHT, TOP_RIGHT, TOP, TOP_LEFT, LEFT, BOTTOM_LEFT, BOTTOM, BOTTOM_RIGHT]
OPPONENT_GOAL = np.array([1.0, 0.0])


def move_towards(position: np.ndarray, target: np.ndarray) -> int:
    dx, dy = target - position
    angle = np.arctan2(-dy, dx)  # flip y so angles are counter-clockwise
    return _DIRECTIONS[int(np.round(angle / (np.pi / 4))) % 8]


class Agent:
    def __init__(self, path: Path):
        self.path = Path(path)
        # A learned agent would load its weights here, e.g.
        #   self.policy = torch.jit.load(str(self.path / "weights" / "policy.pt"))

    def reset(self) -> None:
        pass

    def act(self, observations: list[dict]) -> list[int]:
        return [self._act_one(obs) for obs in observations]

    def _act_one(self, obs: dict) -> int:
        me = obs["active"]
        position = np.asarray(obs["left_team"][me])
        ball = np.asarray(obs["ball"][:2])
        we_have_ball = obs["ball_owned_team"] == 0 and obs["ball_owned_player"] == me
        if not we_have_ball:
            return move_towards(position, ball)
        if np.linalg.norm(OPPONENT_GOAL - position) < 0.3:
            return SHOT
        return move_towards(position, OPPONENT_GOAL)
