"""Adversário externo: uma política 5 contra 5 pré-treinada do GRF_MARL (github.com/jidiai/GRF_MARL), como
pasta de submissão da arena. Gerado por experimentos/adversarios/grf_marl/montar.py.

O codificador de observação e a máscara de ações são o código deles (Apache 2.0, Digital Brain Laboratory,
Yan Song e He Jiang), copiado de light_malib/envs/gr_football/encoders/encoder_basic.py,
light_malib/model/gr_football/enhanced_LightActionMask_5/ e light_malib/envs/gr_football/state.py, sem o
gym e só com numpy. A rede (LayerNorm + MLP com ReLU) roda em numpy com os pesos do actor.pt deles.
Determinístico: argmax dos logits com a máscara, como o `explore=False` deles.
"""
import os

import numpy as np

# ações (action_set v2 sem a 19)
(NO_OP, LEFT, TOP_LEFT, TOP, TOP_RIGHT, RIGHT, BOTTOM_RIGHT, BOTTOM, BOTTOM_LEFT, LONG_PASS, HIGH_PASS,
 SHORT_PASS, SHOT, SPRINT, RELEASE_MOVE, RELEASE_SPRINT, SLIDE, DRIBBLE, RELEASE_DRIBBLE) = range(19)


def _zona_bola(ball_x, ball_y):
    MIDDLE_X, PENALTY_X, END_X = 0.2, 0.64, 1.0
    PENALTY_Y, END_Y = 0.27, 0.42
    if (-END_X <= ball_x < -PENALTY_X) and (-PENALTY_Y < ball_y < PENALTY_Y):
        return [1.0, 0, 0, 0, 0, 0]
    elif (-END_X <= ball_x < -MIDDLE_X) and (-END_Y < ball_y < END_Y):
        return [0, 1.0, 0, 0, 0, 0]
    elif (-MIDDLE_X <= ball_x <= MIDDLE_X) and (-END_Y < ball_y < END_Y):
        return [0, 0, 1.0, 0, 0, 0]
    elif (PENALTY_X < ball_x <= END_X) and (-PENALTY_Y < ball_y < PENALTY_Y):
        return [0, 0, 0, 1.0, 0, 0]
    elif (MIDDLE_X < ball_x <= END_X) and (-END_Y < ball_y < END_Y):
        return [0, 0, 0, 0, 1.0, 0]
    return [0, 0, 0, 0, 0, 1.0]


def _papel(role):
    r = [0.0] * 10
    r[int(role)] = 1.0
    return np.array(r)


def _mascara_basic(obs, ball_distance):
    """encoder_basic._get_avail_new (a máscara estrita dos modelos de 133 entradas)."""
    avail = [1] * 19
    if obs["ball_owned_team"] == 1:
        avail[LONG_PASS] = avail[HIGH_PASS] = avail[SHORT_PASS] = avail[SHOT] = avail[DRIBBLE] = 0
        if ball_distance > 0.03:
            avail[SLIDE] = 0
    elif obs["ball_owned_team"] == -1 and ball_distance > 0.03 and obs["game_mode"] == 0:
        avail[LONG_PASS] = avail[HIGH_PASS] = avail[SHORT_PASS] = avail[SHOT] = avail[DRIBBLE] = 0
        avail[SLIDE] = 0
    else:
        avail[SLIDE] = 0
        if ball_distance > 0.03:
            avail[LONG_PASS] = avail[HIGH_PASS] = avail[SHORT_PASS] = avail[SHOT] = avail[DRIBBLE] = 0
    sticky = obs["sticky_actions"]
    if sticky[8] == 0:
        avail[RELEASE_SPRINT] = 0
    if sticky[9] == 1:
        avail[SLIDE] = 0
    else:
        avail[RELEASE_DRIBBLE] = 0
    if np.sum(sticky[:8]) == 0:
        avail[RELEASE_MOVE] = 0
    ball_x, ball_y, _ = obs["ball"]
    if ball_x < 0.64 or ball_y < -0.27 or 0.27 < ball_y:
        avail[SHOT] = 0
    elif (0.64 <= ball_x <= 1.0) and (-0.27 <= ball_y <= 0.27):
        avail[HIGH_PASS], avail[LONG_PASS] = 0, 0
    if obs["game_mode"] == 2 and ball_x < -0.7:
        avail = [1] + [0] * 18
        avail[LONG_PASS] = avail[HIGH_PASS] = avail[SHORT_PASS] = 1
    elif obs["game_mode"] == 4 and ball_x > 0.9:
        avail = [1] + [0] * 18
        avail[LONG_PASS] = avail[HIGH_PASS] = avail[SHORT_PASS] = 1
    elif obs["game_mode"] == 6 and ball_x > 0.6:
        avail = [1] + [0] * 18
        avail[SHOT] = 1
    return np.array(avail)


def _mascara_leve(obs, ball_distance):
    """enhanced_LightActionMask_5._get_avail_new (a máscara leve dos modelos de 192 entradas)."""
    avail = [1] * 19
    if obs["ball_owned_team"] == 0:
        avail[SLIDE] = 0
    ball_x = obs["ball"][0]
    if obs["game_mode"] == 6 and ball_x > 0.6:
        avail = [1] + [0] * 18
        avail[SHOT] = 1
    return np.array(avail)


class _Impedimento:
    """state.State.get_offside, com a memória do último impedimento (5 jogadores por lado)."""

    def __init__(self, n=5):
        self.n = n
        self.l = np.zeros(n, np.float32)
        self.r = np.zeros(n, np.float32)

    def __call__(self, obs):
        ball = np.array(obs["ball"][:2])
        ally = np.array(obs["left_team"])
        enemy = np.array(obs["right_team"])
        if obs["game_mode"] != 0:
            self.l = np.zeros(self.n, np.float32)
            self.r = np.zeros(self.n, np.float32)
            return np.zeros(self.n, np.float32), np.zeros(self.n, np.float32)
        recalc, time_bola, jog_bola = False, -1, -1
        if obs["ball_owned_team"] > -1:
            time_bola, jog_bola, recalc = obs["ball_owned_team"], obs["ball_owned_player"], True
        else:
            da = np.linalg.norm(ball - ally, axis=-1)
            de = np.linalg.norm(ball - enemy, axis=-1)
            if np.min(da) < np.min(de):
                if np.min(da) < 0.017:
                    recalc, time_bola, jog_bola = True, 0, np.argmin(da)
            elif np.min(de) < np.min(da):
                if np.min(de) < 0.017:
                    recalc, time_bola, jog_bola = True, 1, np.argmin(de)
        if not recalc:
            return self.l, self.r
        lo = np.zeros(self.n, np.float32)
        ro = np.zeros(self.n, np.float32)
        if time_bola == 0:
            xs = np.sort(np.array([obs["right_team"][k][0] for k in range(self.n)]))
            linha = max(xs[-2], ball[0])
            for k in range(1, self.n):
                if obs["left_team"][k][0] > linha and k != jog_bola and obs["left_team"][k][0] > 0.0:
                    lo[k] = 1.0
        else:
            xs = np.sort(np.array([obs["left_team"][k][0] for k in range(5)]))
            linha = min(xs[1], ball[0])
            for k in range(1, self.n):
                if obs["right_team"][k][0] < linha and k != jog_bola and obs["right_team"][k][0] < 0.0:
                    ro[k] = 1.0
        self.l, self.r = lo, ro
        return lo, ro


def codificar(obs, codificador, impedimento):
    """encode_each dos dois codificadores: 'basic' (133 = encoder_basic com num_players=10) ou
    'enhanced5' (192 = os mesmos 133 com outra máscara + 59 de estado da partida)."""
    me = obs["active"]
    lt = np.array(obs["left_team"])
    ltd = np.array(obs["left_team_direction"])
    px, py = lt[me]
    pdir = ltd[me]
    pspeed = np.linalg.norm(pdir)
    ball_x, ball_y, ball_z = obs["ball"]
    bxr, byr = ball_x - px, ball_y - py
    bxs, bys, _ = obs["ball_direction"]
    bdist = np.linalg.norm([bxr, byr])
    bspeed = np.linalg.norm([bxs, bys])
    owned = 0.0 if obs["ball_owned_team"] == -1 else 1.0
    by_us = 1.0 if obs["ball_owned_team"] == 0 else 0.0
    far = 1.0 if bdist > 0.03 else 0.0
    avail = _mascara_basic(obs, bdist) if codificador == "basic" else _mascara_leve(obs, bdist)
    player = np.concatenate((lt[me], pdir * 100, [pspeed * 100], _papel(obs["left_team_roles"][me]),
                             [far, obs["left_team_tired_factor"][me], obs["sticky_actions"][9],
                              obs["sticky_actions"][8]]))
    ball = np.concatenate((np.array(obs["ball"]), np.array(_zona_bola(ball_x, ball_y)), np.array([bxr, byr]),
                           np.array(obs["ball_direction"]) * 20, np.array([bspeed * 20, bdist, owned, by_us])))
    olt = np.delete(lt, me, axis=0)
    oltd = np.delete(ltd, me, axis=0)
    ldist = np.linalg.norm(olt - lt[me], axis=1, keepdims=True)
    lspeed = np.linalg.norm(oltd, axis=1, keepdims=True)
    ltired = np.delete(np.array(obs["left_team_tired_factor"]), me, axis=0).reshape(-1, 1)
    left = np.concatenate((olt * 2, oltd * 100, lspeed * 100, ldist * 2, ltired), axis=1)
    left_closest = left[np.argmin(ldist)]
    rt = np.array(obs["right_team"])
    rtd = np.array(obs["right_team_direction"])
    rdist = np.linalg.norm(rt - lt[me], axis=1, keepdims=True)
    rspeed = np.linalg.norm(rtd, axis=1, keepdims=True)
    rtired = np.array(obs["right_team_tired_factor"]).reshape(-1, 1)
    right = np.concatenate((rt * 2, rtd * 100, rspeed * 100, rdist * 2, rtired), axis=1)
    right_closest = right[np.argmin(rdist)]
    # a ordem é a sorted() das chaves: avail, ball, left_closest, left_team, player, right_closest, right_team
    partes = [avail, ball, left_closest, left, player, right_closest, right]
    if codificador == "enhanced5":
        steps_left = obs["steps_left"]
        half = steps_left - 1501 if steps_left > 1500 else steps_left
        half = 1.0 * min(half, 300.0) / 300.0
        saldo = max(-1.0, min((obs["score"][0] - obs["score"][1]) / 5.0, 1.0))
        modo = np.zeros(7, dtype=np.float32)
        modo[obs["game_mode"]] = 1
        match_state = np.concatenate((np.array([1.0 * steps_left / 3001, half, saldo]), modo))
        lo, ro = impedimento(obs)
        card = np.concatenate((obs["left_team_yellow_card"], obs["left_team_active"],
                               obs["right_team_yellow_card"], obs["right_team_active"]))
        bd = np.concatenate((np.linalg.norm(olt - np.array(obs["ball"][:2]), axis=1),
                             np.linalg.norm(rt - np.array(obs["ball"][:2]), axis=1)))
        partes += [match_state, np.concatenate((lo, ro)), card, obs["sticky_actions"], bd]
    x = np.hstack([np.array(p, dtype=np.float32).flatten() for p in partes])
    return x, avail


def _ln(x, w, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * w + b


class Agent:
    def __init__(self, path):
        w = np.load(os.path.join(path, "weights", "politica.npz"))
        self.codificador = str(w["codificador"])
        self.ln = [(w[f"ln{i}_w"], w[f"ln{i}_b"]) for i in range(int(w["n_ln"]))]
        self.camadas = [(w[f"W{i}"], w[f"b{i}"]) for i in range(int(w["n_camadas"]))]
        self.saida = (w["Wout"], w["bout"])
        self.reset()

    def reset(self):
        self.impedimento = {}

    def act(self, observations):
        acoes = []
        for i, o in enumerate(observations):
            if int(o["active"]) < 0:
                acoes.append(0)
                continue
            imp = self.impedimento.setdefault(i, _Impedimento())
            x, avail = codificar(o, self.codificador, imp)
            if len(self.ln) == 1:
                h = _ln(x, *self.ln[0])
            else:
                d = self.ln[0][0].shape[0]
                h = np.concatenate([_ln(x[:d], *self.ln[0]), _ln(x[d:], *self.ln[1])])
            for W, b in self.camadas:
                h = np.maximum(h @ W.T + b, 0.0)
            logits = h @ self.saida[0].T + self.saida[1]
            logits = logits - 1e10 * (1 - avail)
            acoes.append(int(np.argmax(logits)))
        return acoes
