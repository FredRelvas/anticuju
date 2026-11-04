"""Adversário de teste para a arena: os 4 jogadores de linha parados (ação 0 sempre; o goleiro é da IA).

Serve para achar comportamento estranho contra um adversário que o treino nunca viu: com a bola no pé
de uma estátua, um agente que não sabe ir buscá-la trava a partida (DIARIO, 03/11). No cuju, o mesmo
adversário é `--adversario estatua` (treino/avaliacao.py).
"""


class Agent:
    def __init__(self, path):
        pass

    def reset(self):
        pass

    def act(self, observations):
        return [0 for _ in observations]
