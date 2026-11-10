"""As políticas pré-treinadas do GRF_MARL em lote no cuju (torch): professores para destilar e adversários
para a liga (DIARIO, 07/11).

É o mesmo cálculo do `experimentos/adversarios/grf_marl/agent_grf.py` (o codificador e a máscara deles,
copiados de github.com/jidiai/GRF_MARL, Apache 2.0), vetorizado sobre [E, A] jogadores. Os pesos vêm da
pasta montada por `experimentos/adversarios/grf_marl/montar.py` (teams/grf_<nome>/weights/politica.npz).

    prof = PoliticaGRF("teams/grf_GKBug_v0")
    logits = prof.logits(raw)          # raw: o dict de tensores do cuju, [E, A, ...] na visão de cada jogador
    acao = prof.age(raw)               # argmax com a máscara, como o explore=False deles

O impedimento (só no codificador de 192 entradas) tem memória por jogador, como o `State` deles: chame
`reiniciar(mascara)` nas partidas que recomeçam. Na saída de bola (game_mode != 0) ele zera sozinho.
"""
from __future__ import annotations

import os

import numpy as np
import torch

(NO_OP, LEFT, TOP_LEFT, TOP, TOP_RIGHT, RIGHT, BOTTOM_RIGHT, BOTTOM, BOTTOM_LEFT, LONG_PASS, HIGH_PASS,
 SHORT_PASS, SHOT, SPRINT, RELEASE_MOVE, RELEASE_SPRINT, SLIDE, DRIBBLE, RELEASE_DRIBBLE) = range(19)


def _zona(bx, by):
    """[..., 6] one-hot da zona da bola (`_encode_ball_which_zone`, primeira condição que vale)."""
    MIDDLE_X, PENALTY_X, END_X, PENALTY_Y, END_Y = 0.2, 0.64, 1.0, 0.27, 0.42
    c = [(-END_X <= bx) & (bx < -PENALTY_X) & (-PENALTY_Y < by) & (by < PENALTY_Y),
         (-END_X <= bx) & (bx < -MIDDLE_X) & (-END_Y < by) & (by < END_Y),
         (-MIDDLE_X <= bx) & (bx <= MIDDLE_X) & (-END_Y < by) & (by < END_Y),
         (PENALTY_X < bx) & (bx <= END_X) & (-PENALTY_Y < by) & (by < PENALTY_Y),
         (MIDDLE_X < bx) & (bx <= END_X) & (-END_Y < by) & (by < END_Y)]
    out = torch.zeros(*bx.shape, 6, device=bx.device)
    livre = torch.ones_like(bx, dtype=torch.bool)
    for i, ci in enumerate(c):
        sel = ci & livre
        out[..., i] = sel.float()
        livre = livre & ~ci
    out[..., 5] = livre.float()
    return out


def _mascara_basic(raw, bdist):
    """encoder_basic._get_avail_new, em lote. [E, A, 19]."""
    dono, modo = raw["ball_owned_team"], raw["game_mode"]
    sticky = raw["sticky_actions"].float()
    bx, by = raw["ball"][..., 0], raw["ball"][..., 1]
    av = torch.ones(*dono.shape, 19, device=dono.device)
    longe = bdist > 0.03
    deles = dono == 1
    livre_longe = (dono == -1) & longe & (modo == 0)
    nosso = ~deles & ~livre_longe
    for k in (LONG_PASS, HIGH_PASS, SHORT_PASS, SHOT, DRIBBLE):
        av[..., k] = torch.where(deles | livre_longe | (nosso & longe), 0.0, av[..., k])
    av[..., SLIDE] = torch.where((deles & longe) | livre_longe | nosso, 0.0, av[..., SLIDE])
    av[..., RELEASE_SPRINT] = torch.where(sticky[..., 8] == 0, 0.0, av[..., RELEASE_SPRINT])
    av[..., SLIDE] = torch.where(sticky[..., 9] == 1, 0.0, av[..., SLIDE])
    av[..., RELEASE_DRIBBLE] = torch.where(sticky[..., 9] == 1, av[..., RELEASE_DRIBBLE], 0.0)
    av[..., RELEASE_MOVE] = torch.where(sticky[..., :8].sum(-1) == 0, 0.0, av[..., RELEASE_MOVE])
    sem_chute = (bx < 0.64) | (by < -0.27) | (0.27 < by)
    na_area = ~sem_chute & (bx <= 1.0) & (-0.27 <= by) & (by <= 0.27)
    av[..., SHOT] = torch.where(sem_chute, 0.0, av[..., SHOT])
    for k in (HIGH_PASS, LONG_PASS):
        av[..., k] = torch.where(na_area, 0.0, av[..., k])
    tiro_meta = (modo == 2) & (bx < -0.7)
    escanteio = ~tiro_meta & (modo == 4) & (bx > 0.9)
    penalti = ~tiro_meta & ~escanteio & (modo == 6) & (bx > 0.6)
    so_passe = torch.zeros(19, device=dono.device)
    so_passe[[NO_OP, LONG_PASS, HIGH_PASS, SHORT_PASS]] = 1
    so_chute = torch.zeros(19, device=dono.device)
    so_chute[[NO_OP, SHOT]] = 1
    av = torch.where((tiro_meta | escanteio)[..., None], so_passe, av)
    av = torch.where(penalti[..., None], so_chute, av)
    return av


def _mascara_leve(raw):
    """enhanced_LightActionMask_5._get_avail_new, em lote. [E, A, 19]."""
    dono, modo, bx = raw["ball_owned_team"], raw["game_mode"], raw["ball"][..., 0]
    av = torch.ones(*dono.shape, 19, device=dono.device)
    av[..., SLIDE] = torch.where(dono == 0, 0.0, 1.0)
    so_chute = torch.zeros(19, device=dono.device)
    so_chute[[NO_OP, SHOT]] = 1
    return torch.where(((modo == 6) & (bx > 0.6))[..., None], so_chute, av)


def _sem_eu(x, me):
    """x [E, A, 5, ...] sem o jogador `me` [E, A] -> [E, A, 4, ...] (np.delete na ordem)."""
    idx = torch.arange(5, device=x.device).expand(*me.shape, 5)
    manter = idx != me[..., None]
    ordem = torch.argsort((~manter).float(), dim=-1, stable=True)[..., :4]
    shape = list(ordem.shape) + [1] * (x.dim() - 3)
    return torch.gather(x, 2, ordem.reshape(shape).expand(*ordem.shape, *x.shape[3:]))


def politica_externa(pasta: str, device: str = "cpu", seed: int = 0):
    """Um adversário que lê o raw do cuju: o Omega Student (pasta com weights/student.pt, treino/omega.py) ou
    uma política do GRF MARL. Os dois têm logits(raw), age(raw) e reiniciar(mascara)."""
    from treino.omega import PoliticaOmega, eh_omega
    return PoliticaOmega(pasta, device=device, seed=seed) if eh_omega(pasta) else PoliticaGRF(pasta, device=device)


class PoliticaGRF:
    externa = True      # lê o raw do cuju, não a nossa observação

    def __init__(self, pasta: str, device: str = "cpu"):
        w = np.load(os.path.join(pasta, "weights", "politica.npz"))
        t = lambda k: torch.tensor(w[k], dtype=torch.float32, device=device)   # noqa: E731
        self.nome = os.path.basename(pasta.rstrip("/"))
        self.codificador = str(w["codificador"])
        self.ln = [(t(f"ln{i}_w"), t(f"ln{i}_b")) for i in range(int(w["n_ln"]))]
        self.camadas = [(t(f"W{i}"), t(f"b{i}")) for i in range(int(w["n_camadas"]))]
        self.saida = (t("Wout"), t("bout"))
        self.device = device
        self._imp = None            # (esq, dir) [E, A, 5] do impedimento, criado no primeiro uso

    # -- impedimento (state.State.get_offside) --------------------------------------------------
    def reiniciar(self, mascara=None):
        if self._imp is None:
            return
        if mascara is None:
            self._imp = None
        else:
            for x in self._imp:
                x[mascara] = 0.0

    def _impedimento(self, raw):
        lt, rt = raw["left_team"].float(), raw["right_team"].float()
        ball = raw["ball"][..., :2].float()
        dono, jog, modo = raw["ball_owned_team"], raw["ball_owned_player"], raw["game_mode"]
        E, A = dono.shape
        if self._imp is None or self._imp[0].shape[:2] != (E, A):
            self._imp = (torch.zeros(E, A, 5, device=lt.device), torch.zeros(E, A, 5, device=lt.device))
        da = (ball[..., None, :] - lt).norm(dim=-1)
        de = (ball[..., None, :] - rt).norm(dim=-1)
        ma, ia = da.min(-1)
        me_, ie = de.min(-1)
        com_dono = dono > -1
        perto_nos = ~com_dono & (ma < me_) & (ma < 0.017)
        perto_eles = ~com_dono & (me_ < ma) & (me_ < 0.017)
        recalc = com_dono | perto_nos | perto_eles
        time_b = torch.where(com_dono, dono, torch.where(perto_nos, 0, 1))
        jog_b = torch.where(com_dono, jog, torch.where(perto_nos, ia, ie))
        k = torch.arange(5, device=lt.device)
        # nós com a bola: a linha é o penúltimo deles (ou a bola, se mais funda)
        linha_r = torch.maximum(rt[..., 0].sort(-1).values[..., -2], ball[..., 0])
        lo = ((lt[..., 0] > linha_r[..., None]) & (k != jog_b[..., None]) & (lt[..., 0] > 0.0) & (k >= 1)).float()
        linha_l = torch.minimum(lt[..., 0].sort(-1).values[..., 1], ball[..., 0])
        ro = ((rt[..., 0] < linha_l[..., None]) & (k != jog_b[..., None]) & (rt[..., 0] < 0.0) & (k >= 1)).float()
        nos = (time_b == 0)[..., None]
        novo_l = torch.where(nos, lo, torch.zeros_like(lo))
        novo_r = torch.where(nos, torch.zeros_like(ro), ro)
        l = torch.where(recalc[..., None], novo_l, self._imp[0])
        r = torch.where(recalc[..., None], novo_r, self._imp[1])
        fora = (modo != 0)[..., None]
        l = torch.where(fora, torch.zeros_like(l), l)
        r = torch.where(fora, torch.zeros_like(r), r)
        self._imp = (l, r)
        return l, r

    # -- codificador ------------------------------------------------------------------------------
    def codificar(self, raw):
        """[E, A, 133 ou 192] e a máscara [E, A, 19], na ordem sorted() das chaves do encode_each deles."""
        me = raw["active"].long().clamp(min=0)
        lt, ltd = raw["left_team"].float(), raw["left_team_direction"].float()
        rt, rtd = raw["right_team"].float(), raw["right_team_direction"].float()
        g2 = lambda x: torch.gather(x, 2, me[..., None, None].expand(*me.shape, 1, x.shape[-1])).squeeze(2)  # noqa: E731
        g1 = lambda x: torch.gather(x, 2, me[..., None]).squeeze(2)                                       # noqa: E731
        pos, pdir = g2(lt), g2(ltd)
        pspeed = pdir.norm(dim=-1, keepdim=True)
        ball = raw["ball"].float()
        bdir = raw["ball_direction"].float()
        rel = ball[..., :2] - pos
        bdist = rel.norm(dim=-1)
        bspeed = bdir[..., :2].norm(dim=-1)
        dono = raw["ball_owned_team"]
        owned = (dono != -1).float()
        by_us = (dono == 0).float()
        far = (bdist > 0.03).float()
        sticky = raw["sticky_actions"].float()
        papel = torch.nn.functional.one_hot(g1(raw["left_team_roles"].long()), 10).float()
        tired = raw["left_team_tired_factor"].float()
        avail = _mascara_basic(raw, bdist) if self.codificador == "basic" else _mascara_leve(raw)
        player = torch.cat([pos, pdir * 100, pspeed * 100, papel,
                            torch.stack([far, g1(tired), sticky[..., 9], sticky[..., 8]], -1)], -1)
        ball_st = torch.cat([ball, _zona(ball[..., 0], ball[..., 1]), rel, bdir * 20,
                             torch.stack([bspeed * 20, bdist, owned, by_us], -1)], -1)
        olt, oltd = _sem_eu(lt, me), _sem_eu(ltd, me)
        otired = _sem_eu(tired[..., None], me)
        ldist = (olt - pos[..., None, :]).norm(dim=-1, keepdim=True)
        left = torch.cat([olt * 2, oltd * 100, oltd.norm(dim=-1, keepdim=True) * 100, ldist * 2, otired], -1)
        left_closest = torch.gather(left, 2, ldist.argmin(2, keepdim=True).expand(*me.shape, 1, 7)).squeeze(2)
        rdist = (rt - pos[..., None, :]).norm(dim=-1, keepdim=True)
        right = torch.cat([rt * 2, rtd * 100, rtd.norm(dim=-1, keepdim=True) * 100, rdist * 2,
                           raw["right_team_tired_factor"].float()[..., None]], -1)
        right_closest = torch.gather(right, 2, rdist.argmin(2, keepdim=True).expand(*me.shape, 1, 7)).squeeze(2)
        partes = [avail, ball_st, left_closest, left.flatten(2), player, right_closest, right.flatten(2)]
        if self.codificador == "enhanced5":
            sl = raw["steps_left"].float()
            half = torch.where(sl > 1500, sl - 1501, sl).clamp(max=300.0) / 300.0
            placar = raw["score"].float()
            saldo = ((placar[..., 0] - placar[..., 1]) / 5.0).clamp(-1.0, 1.0)
            modo = torch.nn.functional.one_hot(raw["game_mode"].long(), 7).float()
            lo, ro = self._impedimento(raw)
            card = torch.cat([raw["left_team_yellow_card"].float(), raw["left_team_active"].float(),
                              raw["right_team_yellow_card"].float(), raw["right_team_active"].float()], -1)
            bd = torch.cat([(olt - ball[..., None, :2]).norm(dim=-1), (rt - ball[..., None, :2]).norm(dim=-1)], -1)
            partes += [torch.stack([sl / 3001, half, saldo], -1), modo, lo, ro, card, sticky, bd]
        return torch.cat(partes, -1), avail

    # -- rede ---------------------------------------------------------------------------------------
    @torch.no_grad()
    def logits(self, raw):
        x, avail = self.codificar(raw)
        if len(self.ln) == 1:
            h = torch.nn.functional.layer_norm(x, (x.shape[-1],), *self.ln[0])
        else:
            d = self.ln[0][0].shape[0]
            h = torch.cat([torch.nn.functional.layer_norm(x[..., :d], (d,), *self.ln[0]),
                           torch.nn.functional.layer_norm(x[..., d:], (x.shape[-1] - d,), *self.ln[1])], -1)
        for W, b in self.camadas:
            h = torch.relu(h @ W.T + b)
        lg = h @ self.saida[0].T + self.saida[1]
        return lg - 1e10 * (1 - avail)

    @torch.no_grad()
    def age(self, raw, deterministico: bool = True):
        lg = self.logits(raw)
        if deterministico:
            return lg.argmax(-1)
        return torch.distributions.Categorical(logits=lg).sample()
