"""Agente exportado de relatorio/dados/b2b_imitacao/campeao_1para4_s1.pt. Gerado por treino/exportar.py — não editar à mão."""
import os

import numpy as np

PASSOS_PARTIDA = 3001.0

def simple115v2_np(o: dict) -> np.ndarray:
    """Port do `Simple115StateWrapper.convert_observation(..., fixed_positions=True)` do GRF."""
    v = []
    for i, nome in enumerate(("left_team", "left_team_direction", "right_team", "right_team_direction")):
        v.extend(np.asarray(o[nome], dtype=np.float32).reshape(-1).tolist())
        if len(v) < (i + 1) * 22:
            v.extend([-1.0] * ((i + 1) * 22 - len(v)))
    v.extend(np.asarray(o["ball"], dtype=np.float32).reshape(-1).tolist())
    v.extend(np.asarray(o["ball_direction"], dtype=np.float32).reshape(-1).tolist())
    dono = int(o["ball_owned_team"])
    v.extend([1.0, 0.0, 0.0] if dono == -1 else [0.0, 1.0, 0.0] if dono == 0 else [0.0, 0.0, 1.0])
    ativo = [0.0] * 11
    if int(o["active"]) != -1:
        ativo[int(o["active"])] = 1.0
    v.extend(ativo)
    modo = [0.0] * 7
    modo[int(o["game_mode"])] = 1.0
    v.extend(modo)
    return np.asarray(v, dtype=np.float32)

def ego_np(o: dict) -> np.ndarray:
    """As 14 features egocêntricas da obs_v2 (zeros se não há jogador ativo)."""
    me = int(o["active"])
    if me < 0:
        return np.zeros(14, dtype=np.float32)
    lt = np.asarray(o["left_team"], dtype=np.float32).reshape(-1, 2)
    ld = np.asarray(o["left_team_direction"], dtype=np.float32).reshape(-1, 2)
    rt = np.asarray(o["right_team"], dtype=np.float32).reshape(-1, 2)
    pos, vel = lt[me], ld[me]
    rb = np.asarray(o["ball"], dtype=np.float32).reshape(-1)[:2] - pos
    db = np.sqrt((rb * rb).sum(-1, keepdims=True))
    rg = np.asarray([1.0, 0.0], dtype=np.float32) - pos
    dg = np.sqrt((rg * rg).sum(-1, keepdims=True))
    tem = np.asarray([1.0 if (int(o["ball_owned_team"]) == 0 and int(o["ball_owned_player"]) == me) else 0.0],
                     dtype=np.float32)
    d = rt - pos
    dist = np.sqrt((d * d).sum(-1))
    k = int(np.argmin(dist))
    return np.concatenate([pos, vel, rb, db, rg, dg, tem, d[k], dist[k:k + 1]]).astype(np.float32)

def obs_np(o: dict, versao: int = 1) -> np.ndarray:
    """obs_v1 (ou v2) de um dict bruto do GRF (o que a arena entrega em `act`)."""
    s = simple115v2_np(o)
    sticky = np.asarray(o["sticky_actions"], dtype=np.float32).reshape(-1)[:10]
    relogio = np.float32(float(o["steps_left"]) / PASSOS_PARTIDA)
    placar = np.asarray(o["score"]).reshape(-1)
    saldo = np.float32(np.tanh((float(placar[0]) - float(placar[1])) / 2.0))
    partes = [s, sticky, np.asarray([relogio, saldo], dtype=np.float32)]
    if versao == 2:
        partes.append(ego_np(o))
    return np.concatenate(partes).astype(np.float32)


VERSAO = 2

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
        self.camadas = [(w[f"W{i}"].astype(np.float32), w[f"b{i}"].astype(np.float32)) for i in range(n)]
        self.ativacao = str(w["ativacao"])
        self.deterministico = True
        # Anticongelamento: com a bola imóvel há PARADO_MAX passos seguidos, sorteia da própria política
        # em vez da ação mais provável (DIARIO, 03/11: a IA segura a bola parada e a argmax repete
        # "pare" até o fim). 0 = desligado. O sorteio recomeça igual a cada partida (seed fixa no reset).
        self.parado_max = 30
        self.parado_modo = 'template'   # "sorteio" (sorteia da rede) ou "template" (vai na bola)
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
