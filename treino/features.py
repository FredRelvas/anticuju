"""Observação do agente: a MESMA conversão no treino (cuju, torch, em lote) e na submissão
(GRF real, numpy, um dict por jogador).

obs_v1 (127 floats) = simple115v2 (115)          — posições/velocidades, bola, posse, ativo, game_mode
                    + sticky_actions (10)        — o que está "apertado": direção, sprint, dribble
                    + steps_left / 3001 (1)      — relógio: torna o fim da partida previsível
                    + tanh(saldo / 2) (1)        — placar, do nosso ponto de vista

Por que os extras: o simple115v2 não tem relógio, placar nem as ações persistentes. Sem as
sticky_actions a política não sabe que direção/sprint estão ligados (e `idle` não para o
jogador); sem o relógio a função de valor não consegue prever o fim da partida.

obs_v2 (141 floats) = obs_v1 + 14 features EGOCÊNTRICAS do jogador controlado: minha posição (2),
                    minha velocidade (2), bola relativa a mim (2) e distância (1), gol adversário
                    relativo (2) e distância (1), "eu tenho a bola" (1), adversário mais próximo
                    relativo (2) e distância (1).
obs_v3 (171 floats) = obs_v2 + 30 RELATIVAS: a posição dos 10 jogadores (os 5 nossos, eu incluído, que dá zero, e
                    os 5 deles, na ordem fixa dos índices do jogo) menos a minha (20) e a distância até cada um (10).
Por que a v3 (10/11): para passar e marcar, a rede precisa saber onde estão os companheiros e os adversários em
relação a mim; na v2 ela só tem o adversário mais próximo. O aluno do Omega Student, que nos vence, vê exatamente
isso (a posição relativa dos 10 jogadores e da bola na visão de cada camisa).

Por que a v2: no simple115v2 a posição do MEU jogador não é uma feature — a rede tem de calculá-la
multiplicando o one-hot do ativo pelas 5 posições (interação multiplicativa, que MLP aprende mal).
Evidência: o BC do agente scriptado do template (regra trivial sobre posição própria e bola) só
chegou a 85% de acerto com a v1 (DIARIO, 31/10).

`obs_np` é a versão da submissão e é testada contra `obs_torch` em `treino/testes.py`.
Estas funções são copiadas literalmente para o agent.py exportado — não importe nada além de numpy.
"""
from __future__ import annotations

import numpy as np

DIM_OBS = 127
DIM_POR_VERSAO = {1: 127, 2: 141, 3: 171}
VERSAO_POR_DIM = {127: 1, 141: 2, 171: 3}
PASSOS_PARTIDA = 3001.0


# ----------------------------------------------------------------------------- numpy (submissão)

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


# ----------------------------------------------------------------------------- torch (treino)

def ego_torch(raw):
    """As 14 features egocêntricas em lote, [E, A, 14] — mesma conta de `ego_np`."""
    import torch
    me = raw["active"].long()
    ok = (me >= 0).float().unsqueeze(-1)
    mi = me.clamp(min=0)
    idx = mi[..., None, None].expand(*mi.shape, 1, 2)
    pos = torch.gather(raw["left_team"].float(), -2, idx).squeeze(-2)
    vel = torch.gather(raw["left_team_direction"].float(), -2, idx).squeeze(-2)
    rb = raw["ball"][..., :2].float() - pos
    db = torch.sqrt((rb * rb).sum(-1, keepdim=True))
    rg = torch.tensor([1.0, 0.0], device=pos.device) - pos
    dg = torch.sqrt((rg * rg).sum(-1, keepdim=True))
    tem = ((raw["ball_owned_team"] == 0) & (raw["ball_owned_player"] == raw["active"])).float().unsqueeze(-1)
    d = raw["right_team"].float() - pos.unsqueeze(-2)
    dist = torch.sqrt((d * d).sum(-1))
    k = dist.argmin(-1)
    dk = torch.gather(d, -2, k[..., None, None].expand(*k.shape, 1, 2)).squeeze(-2)
    distk = torch.gather(dist, -1, k.unsqueeze(-1))
    return torch.cat([pos, vel, rb, db, rg, dg, tem, dk, distk], -1) * ok


def rel_torch(raw):
    """As 30 features relativas da obs_v3 em lote, [E, A, 30] — mesma conta de `rel_np`."""
    import torch
    me = raw["active"].long()
    ok = (me >= 0).float().unsqueeze(-1)
    mi = me.clamp(min=0)
    lt = raw["left_team"].float()
    pos = torch.gather(lt, -2, mi[..., None, None].expand(*mi.shape, 1, 2))
    d = torch.cat([lt, raw["right_team"].float()], -2) - pos
    dist = torch.sqrt((d * d).sum(-1))
    return torch.cat([d.flatten(-2), dist], -1) * ok


def obs_torch(simple115, raw, versao: int = 1):
    """obs_v1 (ou v2) em lote. `simple115`: [E, A, 115] do cuju; `raw`: dict de tensores [E, A, ...]."""
    import torch
    sticky = raw["sticky_actions"][..., :10].float()
    relogio = (raw["steps_left"].float() / PASSOS_PARTIDA).unsqueeze(-1)
    placar = raw["score"].float()
    saldo = torch.tanh((placar[..., 0] - placar[..., 1]) / 2.0).unsqueeze(-1)
    partes = [simple115.float(), sticky, relogio, saldo]
    if versao >= 2:
        partes.append(ego_torch(raw))
    if versao >= 3:
        partes.append(rel_torch(raw))
    return torch.cat(partes, dim=-1)


def raw_para_dicts(raw, e: int, a: int) -> dict:
    """Um dict no formato do GRF (numpy) a partir do raw em lote do cuju — para testes."""
    d = {}
    for k, v in raw.items():
        x = v[e, a]
        # .copy(): os tensores do cuju são buffers reaproveitados a cada passo, e .numpy() de um
        # tensor de CPU NÃO copia — sem isto o dict muda sozinho no passo seguinte.
        d[k] = x.cpu().numpy().copy() if hasattr(x, "cpu") else np.array(x)
    for k in ("ball_owned_team", "ball_owned_player", "active", "designated", "steps_left", "game_mode"):
        d[k] = int(d[k])
    return d
