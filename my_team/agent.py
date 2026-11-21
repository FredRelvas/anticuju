"""Agente exportado de relatorio/dados/b11_longo/campeao_b11_gamma997_s1.pt. Gerado por treino/exportar.py — não editar à mão."""
import os

import numpy as np

PASSOS_PARTIDA = 3001.0
MEIAS_VIDAS = (4, 16, 64, 256, 1024, 0)
N_SINAIS = 22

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

def rel_np(o: dict) -> np.ndarray:
    """As 30 features relativas da obs_v3 (zeros se não há jogador ativo)."""
    me = int(o["active"])
    if me < 0:
        return np.zeros(30, dtype=np.float32)
    lt = np.asarray(o["left_team"], dtype=np.float32).reshape(-1, 2)
    rt = np.asarray(o["right_team"], dtype=np.float32).reshape(-1, 2)
    d = np.concatenate([lt, rt]) - lt[me]
    dist = np.sqrt((d * d).sum(-1))
    return np.concatenate([d.reshape(-1), dist]).astype(np.float32)

def obs_np(o: dict, versao: int = 1) -> np.ndarray:
    """obs_v1 (ou v2) de um dict bruto do GRF (o que a arena entrega em `act`)."""
    s = simple115v2_np(o)
    sticky = np.asarray(o["sticky_actions"], dtype=np.float32).reshape(-1)[:10]
    relogio = np.float32(float(o["steps_left"]) / PASSOS_PARTIDA)
    placar = np.asarray(o["score"]).reshape(-1)
    saldo = np.float32(np.tanh((float(placar[0]) - float(placar[1])) / 2.0))
    partes = [s, sticky, np.asarray([relogio, saldo], dtype=np.float32)]
    if versao >= 2:
        partes.append(ego_np(o))
    if versao >= 3:
        partes.append(rel_np(o))
    return np.concatenate(partes).astype(np.float32)

def alfas_np():
    """Taxa de cada escala: alfa = 1 - 2^(-1/h); a média da partida inteira tem alfa 0 (sobra o 1/n)."""
    return np.asarray([1.0 - 0.5 ** (1.0 / h) if h else 0.0 for h in MEIAS_VIDAS], dtype=np.float32)

def sinais_np(o):
    """Os 22 sinais de um dict do GRF, na visão do time (qualquer jogador nosso serve: o que entra aqui é igual
    para todos). As somas de 4 são escritas à mão para a ordem das operações ser a mesma do torch."""
    b = np.asarray(o["ball"], dtype=np.float32).reshape(-1)
    bd = np.asarray(o["ball_direction"], dtype=np.float32).reshape(-1)
    lt = np.asarray(o["left_team"], dtype=np.float32).reshape(-1, 2)
    rt = np.asarray(o["right_team"], dtype=np.float32).reshape(-1, 2)
    rd = np.asarray(o["right_team_direction"], dtype=np.float32).reshape(-1, 2)
    dono = int(o["ball_owned_team"])
    modo = int(o["game_mode"])
    um, quarto = np.float32(1.0), np.float32(0.25)
    bvel = np.sqrt(bd[0] * bd[0] + bd[1] * bd[1])
    rx, ry = rt[1:5, 0], rt[1:5, 1]
    dx, dy = rx - b[0], ry - b[1]
    dd = np.sqrt(dx * dx + dy * dy)
    rv = np.sqrt(rd[1:5, 0] * rd[1:5, 0] + rd[1:5, 1] * rd[1:5, 1])
    ay = np.abs(ry)
    perto = (dd < np.float32(0.1)).astype(np.float32)
    lx, ly = lt[1:5, 0] - b[0], lt[1:5, 1] - b[1]
    ld = np.sqrt(lx * lx + ly * ly)
    s = [
        b[0], np.abs(b[1]), b[2], bvel, bd[0],
        um if dono == -1 else np.float32(0.0), um if dono == 0 else np.float32(0.0),
        um if dono == 1 else np.float32(0.0),
        um if (dono == 1 and bvel < np.float32(1e-3)) else np.float32(0.0),
        um if (dono == 1 and b[0] < np.float32(0.0)) else np.float32(0.0),
        um if modo != 0 else np.float32(0.0),
        (rx[0] + rx[1] + rx[2] + rx[3]) * quarto, rx.min(), rx.max(),
        (ay[0] + ay[1] + ay[2] + ay[3]) * quarto,
        (rv[0] + rv[1] + rv[2] + rv[3]) * quarto,
        (rd[1, 0] + rd[2, 0] + rd[3, 0] + rd[4, 0]) * quarto,
        rt[0, 0], dd.min(),
        (perto[0] + perto[1] + perto[2] + perto[3]) * quarto,
        (lt[1, 0] + lt[2, 0] + lt[3, 0] + lt[4, 0]) * quarto, ld.min(),
    ]
    return np.asarray(s, dtype=np.float32)


VERSAO = 2
MEMORIA = False   # memória da partida (treino/memoria.py): médias dos sinais do adversário em várias escalas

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
        self.deterministico = True
        # > 0: em vez da ação mais provável, sorteia de softmax(logits / T), com o gerador semeado a cada partida
        # (o agente continua reproduzível); o anticongelamento continua igual
        self.temperatura = 0.0
        # Anticongelamento: com a bola imóvel há PARADO_MAX passos seguidos, sorteia da própria política
        # em vez da ação mais provável (DIARIO, 03/11: a IA segura a bola parada e a argmax repete
        # "pare" até o fim). 0 = desligado. O sorteio recomeça igual a cada partida (seed fixa no reset).
        self.parado_max = 30
        self.parado_modo = 'template'   # "sorteio" (sorteia da rede) ou "template" (vai na bola)
        self.alfas = alfas_np()
        self.reset()

    @staticmethod
    def _carrega(arquivo):
        w = np.load(arquivo)
        n = int(w["n_camadas"])
        return dict(normalizar=bool(w["normalizar"]), media=w["media"].astype(np.float32),
                    desvio=np.sqrt(w["var"].astype(np.float32) + np.float32(1e-8)), clip=np.float32(w["clip"]),
                    camadas=[(w[f"W{i}"].astype(np.float32), w[f"b{i}"].astype(np.float32)) for i in range(n)],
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
