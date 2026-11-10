"""Modelo de mundo do 5_vs_5: aprender a DINÂMICA do simulador, e não a melhor jogada.

Hipótese (do Fred): se uma rede prevê o que o simulador fará a seguir, dado o estado e as ações
dos nossos jogadores, ela vira um "ambiente próprio" — mais barato que o simulador, mas com erro
que se acumula a cada passo imaginado. O uso pretendido é o agente CONSULTAR esse modelo antes de
agir ("se eu chutar agora, o que acontece?"), o que exige uma função de valor razoável para
pontuar onde a imaginação termina — por isso o planejador usa o crítico de uma política já
treinada pelo PPO.

Três medições, todas em `python -m treino.mundo tudo --politica <pt>`:
  1. um passo     : erro do modelo vs. física ingênua de velocidade constante;
  2. malha aberta : erro acumulado ao encadear o modelo por H passos (até 5 s de jogo);
  3. MPC          : quando temos a bola, imaginar H passos para cada ação candidata do portador e
                    escolher a de maior (gol previsto + γ^H·V); comparar com a política pura nas
                    MESMAS partidas (seeds fixas) contra a IA do jogo.

Estado global (visão do time da esquerda, 5 jogadores por lado):
  contínuo [46]: nossas posições (10), nossas velocidades (10), deles (10+10), bola xyz (3), bola vel (3)
  categórico   : dono da bola (nenhum/nós/eles), game_mode (7)
  exato        : sticky_actions dos nossos 4 agentes (função determinística das ações), relógio.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import cuju

from treino.features import obs_torch, PASSOS_PARTIDA
from treino.imitacao import aplica_sticky
from treino.rede import carrega

D_CONT = 46
D_IN = 2 * D_CONT + 3 + 7 + 40 + 4 * 19


# ----------------------------------------------------------------------------- estado

def estado(raw):
    """Do raw em lote (visão do agente 0 = time da esquerda) para o estado global."""
    lt, ld = raw["left_team"][:, 0, :5], raw["left_team_direction"][:, 0, :5]
    rt, rd = raw["right_team"][:, 0, :5], raw["right_team_direction"][:, 0, :5]
    E = lt.shape[0]
    cont = torch.cat([lt.reshape(E, -1), ld.reshape(E, -1), rt.reshape(E, -1), rd.reshape(E, -1),
                      raw["ball"][:, 0], raw["ball_direction"][:, 0]], -1).float()
    dono = (raw["ball_owned_team"][:, 0] + 1).long()     # 0 nenhum, 1 nós, 2 eles
    modo = raw["game_mode"][:, 0].long()
    return cont.clone(), dono.clone(), modo.clone()


def obs_de_estado(cont, dono, modo, ativos, sticky, steps_left, saldo):
    """Reconstrói a obs_v1 [E, 4, 127] de cada agente a partir do estado (para a política/crítico
    poderem agir e avaliar DENTRO da imaginação). `ativos` [E, 4]: índice do jogador de cada agente."""
    E = cont.shape[0]
    menos1 = torch.full((E, 12), -1.0)
    s = torch.cat([cont[:, 0:10], menos1, cont[:, 10:20], menos1, cont[:, 20:30], menos1, cont[:, 30:40], menos1,
                   cont[:, 40:43], cont[:, 43:46], F.one_hot(dono, 3).float()], -1)       # [E, 97]
    s = s[:, None].expand(E, 4, 97)
    at = F.one_hot(ativos.clamp(min=0), 11).float()
    md = F.one_hot(modo, 7).float()[:, None].expand(E, 4, 7)
    rel = (steps_left.float() / PASSOS_PARTIDA)[:, None, None].expand(E, 4, 1)
    sd = torch.tanh(saldo.float() / 2.0)[:, None, None].expand(E, 4, 1)
    return torch.cat([s, at, md, sticky, rel, sd], -1)


# ----------------------------------------------------------------------------- dados

@torch.no_grad()
def coleta(politica, n_envs=128, passos=3001, seed=500, eps=0.1, threads=0):
    """Joga `politica` (estocástica, com eps de ações aleatórias para cobrir mais do espaço)
    e grava as transições. Retorna dict de tensores [T, E, ...]."""
    b = cuju.BatchEnvironment("5_vs_5_l4_r0", environment_count=n_envs, device="cpu", with_raw=True,
                              seed=seed, threads=threads)
    simple = b.reset()
    g = torch.Generator().manual_seed(seed)
    reg = {k: [] for k in ("cont", "dono", "modo", "sticky", "acao", "gol", "done")}
    for _ in range(passos):
        raw = b.raw()
        f = obs_torch(simple, raw)
        a = politica.age(f, False) if politica is not None else torch.randint(0, 19, (n_envs, 4))
        troca = torch.rand((n_envs, 4), generator=g) < eps
        a = torch.where(troca, torch.randint(0, 19, (n_envs, 4), generator=g), a)
        c, d, m = estado(raw)
        reg["cont"].append(c); reg["dono"].append(d); reg["modo"].append(m)
        reg["sticky"].append(f[..., 115:125].clone()); reg["acao"].append(a.clone())
        simple, _, done, info = b.step(a.to(torch.int32))
        reg["gol"].append(info["score_reward"].long().clone() + 1)   # 0 contra, 1 nada, 2 a favor
        reg["done"].append(done.clone())
    b.close()
    return {k: torch.stack(v) for k, v in reg.items()}


def entradas(cont_t, cont_ant, dono, modo, sticky, acao):
    return torch.cat([cont_t, cont_t - cont_ant, F.one_hot(dono, 3).float(), F.one_hot(modo, 7).float(),
                      sticky.reshape(sticky.shape[0], -1), F.one_hot(acao, 19).float().reshape(acao.shape[0], -1)], -1)


def monta_dataset(d):
    """Transições (t-1, t) -> t+1 que não cruzam fim de partida."""
    T = d["cont"].shape[0]
    X, Yc, Yd, Ym, Yg = [], [], [], [], []
    for t in range(1, T - 1):
        ok = (d["done"][t - 1] == 0) & (d["done"][t] == 0)
        if not bool(ok.any()):
            continue
        x = entradas(d["cont"][t], d["cont"][t - 1], d["dono"][t], d["modo"][t], d["sticky"][t], d["acao"][t])
        X.append(x[ok]); Yc.append((d["cont"][t + 1] - d["cont"][t])[ok])
        Yd.append(d["dono"][t + 1][ok]); Ym.append(d["modo"][t + 1][ok]); Yg.append(d["gol"][t][ok])
    return torch.cat(X), torch.cat(Yc), torch.cat(Yd), torch.cat(Ym), torch.cat(Yg)


# ----------------------------------------------------------------------------- modelo

def fisica(cont):
    """Física ingênua de um passo, como DELTA: posição += velocidade (o `direction` do GRF é o
    deslocamento por passo); velocidade constante."""
    d = torch.zeros_like(cont)
    d[..., 0:10] = cont[..., 10:20]; d[..., 20:30] = cont[..., 30:40]; d[..., 40:43] = cont[..., 43:46]
    return d


class ModeloMundo(nn.Module):
    def __init__(self, ocultas=512, camadas=3, residual=False):
        super().__init__()
        self.register_buffer("residual", torch.tensor(bool(residual)))
        self.register_buffer("mx", torch.zeros(D_IN)); self.register_buffer("sx", torch.ones(D_IN))
        self.register_buffer("my", torch.zeros(D_CONT)); self.register_buffer("sy", torch.ones(D_CONT))
        cam, d = [], D_IN
        for _ in range(camadas):
            cam += [nn.Linear(d, ocultas), nn.LayerNorm(ocultas), nn.SiLU()]
            d = ocultas
        self.tronco = nn.Sequential(*cam)
        self.delta = nn.Linear(ocultas, D_CONT)
        self.dono = nn.Linear(ocultas, 3)
        self.modo = nn.Linear(ocultas, 7)
        self.gol = nn.Linear(ocultas, 3)

    def forward(self, x):
        h = self.tronco((x - self.mx) / self.sx)
        return self.delta(h), self.dono(h), self.modo(h), self.gol(h)

    def passo(self, cont_t, cont_ant, dono, modo, sticky, acao):
        """Um passo imaginado. Retorna (cont_{t+1}, dono, modo, P(gol a favor) - P(gol contra))."""
        dn, ld, lm, lg = self(entradas(cont_t, cont_ant, dono, modo, sticky, acao))
        cont_novo = cont_t + dn * self.sy + self.my
        if bool(self.residual):
            cont_novo = cont_novo + fisica(cont_t)
        pg = F.softmax(lg, -1)
        return cont_novo, ld.argmax(-1), lm.argmax(-1), pg[:, 2] - pg[:, 0]


def treina(X, Yc, Yd, Ym, Yg, epocas=15, lr=1e-3, bs=4096, residual=False):
    """residual=True: o alvo contínuo é a CORREÇÃO à física ingênua, e a MSE só conta em jogo corrido
    (as reposições teletransportam jogadores e bola e, sem isso, dominam a loss — ver DIARIO)."""
    n = X.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    nv = n // 10
    iv, it = perm[:nv], perm[nv:]
    if residual:
        Yc = Yc - fisica(X[:, :D_CONT])
    corrido = ((X[:, 2 * D_CONT + 3] == 1) & (Ym == 0) & (Yg == 1)).float() if residual else torch.ones(n)
    mm = ModeloMundo(residual=residual)
    mm.mx.copy_(X[it].mean(0)); mm.sx.copy_(X[it].std(0) + 1e-4)
    mm.my.copy_(Yc[it].mean(0)); mm.sy.copy_(Yc[it].std(0) + 1e-6)
    opt = torch.optim.AdamW(mm.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epocas)
    peso_gol = torch.tensor([20.0, 1.0, 20.0])
    for ep in range(epocas):
        mm.train()
        p2 = it[torch.randperm(it.numel())]
        tot = 0.0
        for i in range(0, p2.numel(), bs):
            idx = p2[i:i + bs]
            dn, ld, lm, lg = mm(X[idx])
            mse = (((dn - (Yc[idx] - mm.my) / mm.sy) ** 2).mean(-1) * corrido[idx]).sum() / corrido[idx].sum().clamp(min=1)
            perda = (mse + F.cross_entropy(ld, Yd[idx])
                     + F.cross_entropy(lm, Ym[idx]) + 0.1 * F.cross_entropy(lg, Yg[idx], weight=peso_gol))
            opt.zero_grad(); perda.backward(); opt.step()
            tot += perda.item() * idx.numel()
        sch.step()
        print(f"[mundo] época {ep + 1}/{epocas} loss={tot / it.numel():.4f}", flush=True)
    return mm, iv


# ----------------------------------------------------------------------------- medições 1 e 2

GRUPOS = {"nossos_pos": slice(0, 10), "deles_pos": slice(20, 30), "bola_pos": slice(40, 43)}


@torch.no_grad()
def erro_um_passo(mm, X, Yc, Yd, Ym, iv, Yg=None):
    mm.eval()
    _Yg_iv = Yg[iv] if Yg is not None else torch.ones(iv.numel(), dtype=torch.long)
    dn, ld, lm, _ = mm(X[iv])
    pred = dn * mm.sy + mm.my
    if bool(mm.residual):
        pred = pred + fisica(X[iv][:, :D_CONT])
    real = Yc[iv]
    cont = X[iv][:, :D_CONT]
    # física ingênua: pos += vel; vel constante (o "direction" do GRF é deslocamento por passo)
    base = torch.zeros_like(real)
    base[:, 0:10] = cont[:, 10:20]; base[:, 20:30] = cont[:, 30:40]; base[:, 40:43] = cont[:, 43:46]
    out = {}
    for nome, sl in GRUPOS.items():
        out[nome] = dict(modelo=float((pred[:, sl] - real[:, sl]).pow(2).mean().sqrt()),
                         vel_constante=float((base[:, sl] - real[:, sl]).pow(2).mean().sqrt()),
                         parado=float(real[:, sl].pow(2).mean().sqrt()))
    # "jogo corrido": sem gol e com game_mode normal antes e depois — exclui os teletransportes das
    # reposições (saída de bola, lateral...), que dominam o RMSE acima com saltos de até 1 unidade
    corrido = (X[iv][:, 2 * D_CONT + 3] == 1) & (Ym[iv] == 0) & (_Yg_iv == 1)
    for nome, sl in GRUPOS.items():
        out[nome + "_corrido"] = dict(modelo=float((pred[corrido][:, sl] - real[corrido][:, sl]).abs().median()),
                                      vel_constante=float((base[corrido][:, sl] - real[corrido][:, sl]).abs().median()),
                                      parado=float(real[corrido][:, sl].abs().median()))
    out["frac_corrido"] = float(corrido.float().mean())
    out["acc_dono"] = float((ld.argmax(-1) == Yd[iv]).float().mean())
    out["acc_modo"] = float((lm.argmax(-1) == Ym[iv]).float().mean())
    return out


@torch.no_grad()
def erro_malha_aberta(mm, d, H=50, n_inicios=400, seed=3):
    """Encadeia o modelo H passos a partir de estados reais, com as ações reais gravadas.
    Erro (RMSE, unidades do campo; x: 1 = 54,4 m) de bola e jogadores em função de h."""
    mm.eval()
    T, E = d["cont"].shape[:2]
    g = torch.Generator().manual_seed(seed)
    t0 = torch.randint(1, T - H - 1, (n_inicios,), generator=g)
    e0 = torch.randint(0, E, (n_inicios,), generator=g)
    ok = torch.ones(n_inicios, dtype=torch.bool)
    for h in range(-1, H + 1):
        ok &= d["done"][t0 + h, e0] == 0
    t0, e0 = t0[ok], e0[ok]
    c = d["cont"][t0, e0]; ca = d["cont"][t0 - 1, e0]; dono = d["dono"][t0, e0]; modo = d["modo"][t0, e0]
    cb, cba = c.clone(), ca.clone()          # baseline velocidade constante
    res = {k: [] for k in ("bola_modelo", "bola_vel_const", "jog_modelo", "jog_vel_const", "acc_dono")}
    for h in range(H):
        st = d["sticky"][t0 + h, e0]; ac = d["acao"][t0 + h, e0]
        c_novo, dono, modo, _ = mm.passo(c, ca, dono, modo, st, ac)
        ca, c = c, c_novo
        cb_novo = cb.clone()
        cb_novo[:, 0:10] += cb[:, 10:20]; cb_novo[:, 20:30] += cb[:, 30:40]; cb_novo[:, 40:43] += cb[:, 43:46]
        cba, cb = cb, cb_novo
        real = d["cont"][t0 + h + 1, e0]
        res["bola_modelo"].append(float((c[:, 40:42] - real[:, 40:42]).norm(dim=-1).mean()))
        res["bola_vel_const"].append(float((cb[:, 40:42] - real[:, 40:42]).norm(dim=-1).mean()))
        jm = (c[:, 0:30].reshape(-1, 15, 2) - real[:, 0:30].reshape(-1, 15, 2))[:, [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]]
        jb = (cb[:, 0:30].reshape(-1, 15, 2) - real[:, 0:30].reshape(-1, 15, 2))[:, [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]]
        res["jog_modelo"].append(float(jm.norm(dim=-1).mean()))
        res["jog_vel_const"].append(float(jb.norm(dim=-1).mean()))
        res["acc_dono"].append(float((dono == d["dono"][t0 + h + 1, e0]).float().mean()))
    res["n_inicios"] = int(t0.numel())
    return res


# ----------------------------------------------------------------------------- medição 3: MPC

@torch.no_grad()
def joga_mpc(politica, mm, partidas=32, seed=4242, H=8, gamma=0.993, usar_mpc=True, threads=0, margem=0.0):
    """Contra a IA do jogo. Com usar_mpc, o agente com a bola escolhe sua ação imaginando H passos
    para cada candidata {top-4 da política} ∪ {passe longo, alto, curto, chute}, e os demais seguem
    a política. Sem usar_mpc é a política pura (argmax) — mesmas seeds, mesmas partidas iniciais."""
    b = cuju.BatchEnvironment("5_vs_5_l4_r0", environment_count=partidas, device="cpu", with_raw=True,
                              seed=seed, auto_reset=False, threads=threads)
    simple = b.reset()
    gp = torch.zeros(partidas); gc = torch.zeros(partidas)
    ant = None
    trocas = 0; decisoes = 0
    t_plan = 0.0
    for _ in range(3001):
        raw = b.raw()
        f = obs_torch(simple, raw)
        lg = politica.logits(f)
        a = lg.argmax(-1)
        c, dono, modo = estado(raw)
        if ant is None:
            ant = c.clone()
        if usar_mpc:
            ativo = raw["active"].long()
            tem = (raw["ball_owned_team"] == 0) & (raw["ball_owned_player"] == raw["active"])   # [E, 4]
            envs = torch.nonzero(tem.any(1)).flatten()
            if envs.numel():
                tp = time.perf_counter()
                quem = tem[envs].float().argmax(1)
                top = lg[envs, quem].topk(4, -1).indices
                cand = torch.cat([top, torch.tensor([9, 10, 11, 12]).expand(envs.numel(), 4)], 1)   # [n, 8]
                n, C = cand.shape
                rep = lambda x: x[envs].repeat_interleave(C, 0)
                cc, cca, cd, cm = rep(c), rep(ant), rep(dono), rep(modo)
                st = rep(f[..., 115:125]); at = rep(ativo)
                sl = rep(raw["steps_left"][:, 0]); placar = raw["score"][:, 0].float()
                sd = rep(placar[:, 0] - placar[:, 1])
                acao = rep(a).clone()
                acao[torch.arange(n * C), quem.repeat_interleave(C)] = cand.reshape(-1)
                valor = torch.zeros(n * C)
                for h in range(H):
                    st_novo = aplica_sticky(torch.cat([torch.zeros(n * C, 4, 115), st,
                                                       torch.zeros(n * C, 4, 2)], -1), acao)
                    c_n, cd, cm, rg = mm.passo(cc, cca, cd, cm, st, acao)
                    valor += (gamma ** h) * rg
                    cca, cc, st = cc, c_n, st_novo
                    sl = (sl - 1).clamp(min=0)
                    o = obs_de_estado(cc, cd, cm, at, st, sl, sd)
                    acao = politica.logits(o).argmax(-1)
                valor += (gamma ** H) * politica.valor(o).mean(-1)
                v = valor.reshape(n, C)
                # margem: só troca a ação da política (candidata 0 = argmax) se a melhor imaginada
                # for melhor por mais que `margem` — defesa contra o planejador explorar erro do modelo
                idx = torch.where(v.max(1).values > v[:, 0] + margem, v.argmax(1), torch.zeros_like(v[:, 0], dtype=torch.long))
                melhor = cand[torch.arange(n), idx]
                trocas += int((melhor != a[envs, quem]).sum()); decisoes += n
                a[envs, quem] = melhor
                t_plan += time.perf_counter() - tp
        ant = c
        simple, _, done, info = b.step(a.to(torch.int32))
        sr = info["score_reward"]
        gp += (sr > 0).float(); gc += (sr < 0).float()
        if bool(done.bool().all()):
            break
    b.close()
    s = gp - gc
    return dict(saldo=float(s.mean()), saldo_ep=float(s.std() / math.sqrt(partidas)), gols_pro=float(gp.mean()),
                gols_contra=float(gc.mean()), vitorias=int((s > 0).sum()), empates=int((s == 0).sum()),
                derrotas=int((s < 0).sum()), decisoes_mpc=decisoes, trocas_mpc=trocas,
                ms_por_decisao=1000 * t_plan / max(decisoes, 1), saldo_por_partida=s.tolist())


@torch.no_grad()
def joga_mpc_oraculo(politica, partidas=32, seed=4242, H=8, gamma=0.993, n_cand=8, threads=0, passos=3001, margem=0.0,
                     adversario=None, planejar=True, registro=None, ancora_cada=16):
    """O MESMO planejador de `joga_mpc`, mas imaginando com o PRÓPRIO simulador: o estado de cada
    partida é copiado (get_state/set_state do cuju, com o gerador aleatório junto) para um lote de
    rascunho, onde cada ação candidata é jogada de verdade por H passos. É um modelo de mundo
    PERFEITO. Se nem assim o MPC melhora a política, o gargalo é a função de valor que fecha a
    imaginação; se melhora, o gargalo é o modelo aprendido.

    `adversario`: pasta teams/grf_* (08/11). O time do GRF MARL controla os 4 de linha da direita, na
    partida e no rascunho, onde é simulado exatamente (determinístico, com o estado do impedimento
    copiado). `planejar=False` joga a política pura nas mesmas partidas: é a linha de base.

    `registro` (dict, 09/11): guarda o que a destilação do planejador precisa (`treino/destila_plano.py`):
    a obs de cada portador em que o planejador decidiu, as candidatas, o valor de cada uma e a escolhida; e,
    a cada `ancora_cada` passos, as obs dos 4 agentes (âncora para o resto da política não mudar)."""
    from treino.features import VERSAO_POR_DIM
    versao = VERSAO_POR_DIM[politica.config["dim_obs"]]
    R = 4 if adversario else 0
    adv_b = adv_r = None
    if adversario:
        from treino.grf_marl import PoliticaGRF
        adv_b, adv_r = PoliticaGRF(adversario), PoliticaGRF(adversario)
    lado = lambda raw, a, z: {k: v[:, a:z] for k, v in raw.items()}   # noqa: E731
    b = cuju.BatchEnvironment(f"5_vs_5_l4_r{R}", environment_count=partidas, device="cpu", with_raw=True,
                              seed=seed, auto_reset=False, threads=threads)
    r = cuju.BatchEnvironment(f"5_vs_5_l4_r{R}", environment_count=partidas * n_cand, device="cpu", with_raw=True,
                              seed=seed + 1, auto_reset=False, threads=threads) if planejar else None
    if r is not None:
        r.reset()
    simple = b.reset()
    gp = torch.zeros(partidas); gc = torch.zeros(partidas)
    trocas = decisoes = 0
    t_plan = 0.0
    for passo in range(passos):
        raw = b.raw()
        f = obs_torch(simple, raw, versao)[:, :4]
        lg = politica.logits(f)
        a = lg.argmax(-1)
        a_adv = adv_b.age(lado(raw, 4, 8)) if adv_b is not None else None
        tem = (raw["ball_owned_team"][:, :4] == 0) & (raw["ball_owned_player"][:, :4] == raw["active"][:, :4])
        envs = torch.nonzero(tem.any(1)).flatten() if planejar else torch.zeros(0, dtype=torch.long)
        if envs.numel():
            tp = time.perf_counter()
            quem = tem[envs].float().argmax(1)
            top = lg[envs, quem].topk(4, -1).indices
            cand = torch.cat([top, torch.tensor([9, 10, 11, 12]).expand(envs.numel(), 4)], 1)[:, :n_cand]
            n, C = cand.shape
            for i, e in enumerate(envs.tolist()):
                st = b.get_state(e)
                for c in range(C):
                    r.set_state(i * C + c, st)
            usados = n * C
            acao = torch.zeros((partidas * n_cand, 4 + R), dtype=torch.long)
            acao[:usados, :4] = a[envs].repeat_interleave(C, 0)
            acao[torch.arange(usados), quem.repeat_interleave(C)] = cand.reshape(-1)
            if adv_b is not None:
                acao[:usados, 4:] = a_adv[envs].repeat_interleave(C, 0)
                if adv_b._imp is not None:      # o impedimento do rascunho parte do da partida
                    adv_r._imp = tuple(torch.zeros(partidas * n_cand, *x.shape[1:]) for x in adv_b._imp)
                    for x_r, x_b in zip(adv_r._imp, adv_b._imp):
                        x_r[:usados] = x_b[envs].repeat_interleave(C, 0)
            valor = torch.zeros(partidas * n_cand)
            for h in range(H):
                s_r, _, _, info_r = r.step(acao.to(torch.int32))
                valor += (gamma ** h) * info_r["score_reward"].float()
                raw_r = r.raw()
                o = obs_torch(s_r, raw_r, versao)[:, :4]
                acao[:, :4] = politica.logits(o).argmax(-1)
                if adv_r is not None:
                    acao[:, 4:] = adv_r.age(lado(raw_r, 4, 8))
            valor += (gamma ** H) * politica.valor(o).mean(-1)
            v = valor[:usados].reshape(n, C)
            idx = torch.where(v.max(1).values > v[:, 0] + margem, v.argmax(1), torch.zeros_like(v[:, 0], dtype=torch.long))
            melhor = cand[torch.arange(n), idx]
            trocas += int((melhor != a[envs, quem]).sum()); decisoes += n
            if registro is not None:
                registro.setdefault("obs", []).append(f[envs, quem].clone())
                registro.setdefault("cand", []).append(cand.clone())
                registro.setdefault("valor", []).append(v.clone())
                registro.setdefault("alvo", []).append(melhor.clone())
            a[envs, quem] = melhor
            t_plan += time.perf_counter() - tp
        if registro is not None and passo % ancora_cada == 0:
            registro.setdefault("ancora", []).append(f.reshape(-1, f.shape[-1]).clone())
        acoes = a if a_adv is None else torch.cat([a, a_adv], 1)
        simple, _, done, info = b.step(acoes.to(torch.int32))
        sr = info["score_reward"]
        gp += (sr > 0).float(); gc += (sr < 0).float()
        if bool(done.bool().all()):
            break
    b.close()
    if r is not None:
        r.close()
    s = gp - gc
    return dict(saldo=float(s.mean()), saldo_ep=float(s.std() / math.sqrt(partidas)), gols_pro=float(gp.mean()),
                gols_contra=float(gc.mean()), vitorias=int((s > 0).sum()), empates=int((s == 0).sum()),
                derrotas=int((s < 0).sum()), decisoes_mpc=decisoes, trocas_mpc=trocas,
                ms_por_decisao=1000 * t_plan / max(decisoes, 1), saldo_por_partida=s.tolist())


# ----------------------------------------------------------------------------- linha de comando

def main():
    p = argparse.ArgumentParser()
    p.add_argument("etapa", choices=["tudo", "oraculo"])
    p.add_argument("--politica", required=True)
    p.add_argument("--saida", default="runs/mundo")
    p.add_argument("--envs", type=int, default=128)
    p.add_argument("--epocas", type=int, default=15)
    p.add_argument("--partidas-mpc", type=int, default=32)
    p.add_argument("--H", type=int, nargs="+", default=[4, 8])
    p.add_argument("--margem", type=float, default=0.0, help="MPC só troca a ação da política se ganhar por > margem")
    p.add_argument("--residual", action="store_true", help="modelo prevê a correção à física ingênua (MSE só em jogo corrido)")
    p.add_argument("--adversario", default=None, help="oraculo: pasta teams/grf_* (padrão: a IA do jogo)")
    p.add_argument("--passos", type=int, default=3001, help="oraculo: passos por partida (menos = teste rápido)")
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    from treino.rede import agentes_do_treino
    if agentes_do_treino(a.politica) != 4:
        raise SystemExit(f"{a.politica} controla {agentes_do_treino(a.politica)} jogador(es); o modelo de mundo "
                         "só suporta políticas de 4 (cenário 5_vs_5_l4_r0 fixo neste arquivo)")
    from treino.meta import grava as grava_meta
    grava_meta(a.saida, device="cpu", etapa=a.etapa, politica=a.politica)
    torch.manual_seed(0)
    pol = carrega(a.politica).eval()
    if a.etapa != "oraculo" and pol.config["dim_obs"] != 127:
        raise SystemExit("o modelo de mundo reconstrói a obs_v1 (127); política com outra observação não serve")
    if a.etapa == "oraculo":
        res = {}
        kw = dict(adversario=a.adversario, passos=a.passos, threads=a.threads)
        t0 = time.perf_counter()
        res["politica_pura"] = joga_mpc_oraculo(pol, a.partidas_mpc, planejar=False, **kw)
        res["politica_pura"]["segundos"] = time.perf_counter() - t0
        print("[mundo] POLÍTICA PURA:", {k: v for k, v in res["politica_pura"].items() if k != "saldo_por_partida"}, flush=True)
        for H in a.H:
            t0 = time.perf_counter()
            res[f"oraculo_H{H}"] = joga_mpc_oraculo(pol, a.partidas_mpc, H=H, margem=a.margem, **kw)
            res[f"oraculo_H{H}"]["segundos"] = time.perf_counter() - t0
            print(f"[mundo] MPC ORÁCULO H={H}:", {k: v for k, v in res[f"oraculo_H{H}"].items() if k != "saldo_por_partida"}, flush=True)
        adv = os.path.basename(a.adversario.rstrip("/")) if a.adversario else "ia"
        with open(os.path.join(a.saida, f"resumo_oraculo_{adv}_m{a.margem:g}.json"), "w", encoding="utf-8") as f:
            json.dump(dict(politica=a.politica, adversario=adv, margem=a.margem, oraculo=res), f, indent=1)
        return
    tempos = {}
    t0 = time.perf_counter(); d = coleta(pol, n_envs=a.envs); tempos["coleta_s"] = time.perf_counter() - t0
    X, Yc, Yd, Ym, Yg = monta_dataset(d)
    print(f"[mundo] {X.shape[0]:,} transições em {tempos['coleta_s']:.0f}s", flush=True)
    t0 = time.perf_counter(); mm, iv = treina(X, Yc, Yd, Ym, Yg, epocas=a.epocas, residual=a.residual); tempos["treino_s"] = time.perf_counter() - t0
    torch.save(mm.state_dict(), os.path.join(a.saida, "modelo_mundo.pt"))
    um = erro_um_passo(mm, X, Yc, Yd, Ym, iv, Yg)
    print("[mundo] um passo:", json.dumps(um), flush=True)
    del X, Yc, Yd, Ym, Yg
    d_teste = coleta(pol, n_envs=32, seed=9001)           # partidas novas, nunca vistas no treino
    ma = erro_malha_aberta(mm, d_teste)
    print("[mundo] malha aberta h=1,5,10,20,50 bola:", [round(ma["bola_modelo"][h - 1], 4) for h in (1, 5, 10, 20, 50)],
          "vel_const:", [round(ma["bola_vel_const"][h - 1], 4) for h in (1, 5, 10, 20, 50)], flush=True)
    mpc = {}
    t0 = time.perf_counter()
    mpc["politica_pura"] = joga_mpc(pol, mm, a.partidas_mpc, usar_mpc=False)
    print("[mundo] política pura:", {k: v for k, v in mpc["politica_pura"].items() if k != "saldo_por_partida"}, flush=True)
    for H in a.H:
        mpc[f"mpc_H{H}"] = joga_mpc(pol, mm, a.partidas_mpc, H=H, margem=a.margem)
        print(f"[mundo] MPC H={H}:", {k: v for k, v in mpc[f"mpc_H{H}"].items() if k != "saldo_por_partida"}, flush=True)
    tempos["mpc_s"] = time.perf_counter() - t0
    with open(os.path.join(a.saida, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(dict(politica=a.politica, tempos=tempos, um_passo=um, malha_aberta=ma, mpc=mpc), f, indent=1)


if __name__ == "__main__":
    main()
