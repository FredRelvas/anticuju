"""Imitação da IA padrão do GRF ("builtin AI") por rótulos inferidos — o método do VPT.

Problema: quando a IA controla um jogador (ação 19 do action_set v2) o GRF não expõe que ação
"apertou" (as sticky_actions ficam zeradas — ver experimentos/scripts/sonda_ia.py). Sem rótulo
não há clonagem de comportamento direta.

Solução (Baker et al., 2022, "Video PreTraining"):
  1. `dados_idm`  : jogamos com ações CONHECIDAS (o `bot` do GRF + trechos aleatórios) e gravamos
                    (obs_t, futuro próximo t+1..t+K) -> ação canônica a_t;
  2. `treina_idm` : um modelo de dinâmica INVERSA aprende a ação a partir do estado e do que
                    aconteceu depois (é não-causal: olha o futuro, por isso é fácil);
  3. `rotula_ia`  : a IA joga os nossos 4 jogadores; o IDM rotula cada passo, e mantemos um
                    estado "sticky virtual" — o que as sticky_actions seriam se NÓS tivéssemos
                    apertado aqueles rótulos — para que a obs do dataset seja igual à que a política
                    verá na arena;
  4. `treina_bc`  : clonagem de comportamento (entropia cruzada) da política sobre esse dataset.

Ação canônica: várias ações têm o mesmo efeito (ex.: `idle` com "direita" apertada == "direita";
`sprint` com sprint já ligado == nada). Colapsamos as equivalências num rótulo único para que o
IDM não tenha de adivinhar o indistinguível: "neutro" = a direção mantida (1..8) ou 0.

    python -m treino.imitacao tudo --saida runs/imitacao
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
from cuju.players import Bot

from treino.features import obs_torch, DIM_OBS
from treino.rede import AtorCritico, salva

K = 4               # passos futuros que o IDM enxerga (--janela muda)
D_COMPACTO = 12     # pos(2) vel(2) do jogador, bola pos(3) vel(3), jogador tem a bola(1), time tem a bola(1)


def d_idm() -> int:
    return DIM_OBS + K * D_COMPACTO
SL_DIR = slice(115, 123)   # sticky de direção dentro da obs_v1 (ações 1..8 -> índices 0..7)
SL_SPRINT, SL_DRIBBLE = 123, 124

DIR8 = torch.tensor([[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1]], dtype=torch.float32)
DIR8 = DIR8 / DIR8.norm(dim=1, keepdim=True)


# ----------------------------------------------------------------------------- utilidades

def compacto(raw) -> torch.Tensor:
    """[E, A, 12]: o que o IDM olha no futuro."""
    me = raw["active"].long().clamp(min=0)
    idx = me[..., None, None].expand(-1, -1, 1, 2)
    pos = torch.gather(raw["left_team"], 2, idx)[:, :, 0]
    vel = torch.gather(raw["left_team_direction"], 2, idx)[:, :, 0]
    bola, vbola = raw["ball"], raw["ball_direction"]
    tem = ((raw["ball_owned_team"] == 0) & (raw["ball_owned_player"] == raw["active"])).float()[..., None]
    time_tem = (raw["ball_owned_team"] == 0).float()[..., None]
    return torch.cat([pos, vel, bola, vbola, tem, time_tem], -1).float()


def neutro(obs) -> torch.Tensor:
    """Ação que não muda nada: a direção mantida (1..8) ou 0."""
    d = obs[..., SL_DIR]
    return torch.where(d.sum(-1) > 0, d.argmax(-1) + 1, torch.zeros_like(d[..., 0], dtype=torch.long))


def canonica(acao: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """Colapsa ações equivalentes dado o estado sticky ANTES da ação (dentro da obs_v1)."""
    a = acao.long()
    n = neutro(obs)
    dir_atual = n
    sprint = obs[..., SL_SPRINT] > 0.5
    dribble = obs[..., SL_DRIBBLE] > 0.5
    eh_dir = (a >= 1) & (a <= 8)
    out = a.clone()
    out = torch.where(a == 0, n, out)
    out = torch.where(eh_dir & (a == dir_atual), n, out)
    out = torch.where((a == 14) & (dir_atual == 0), n, out)
    out = torch.where((a == 13) & sprint, n, out)
    out = torch.where((a == 15) & ~sprint, n, out)
    out = torch.where((a == 17) & dribble, n, out)
    out = torch.where((a == 18) & ~dribble, n, out)
    return out


def aplica_sticky(obs: torch.Tensor, acao: torch.Tensor) -> torch.Tensor:
    """Estado sticky (10 flags) depois de apertar `acao`, partindo do que está em `obs`."""
    st = obs[..., 115:125].clone()
    a = acao.long()
    eh_dir = (a >= 1) & (a <= 8)
    nova = F.one_hot((a - 1).clamp(0, 7), 8).float()
    st[..., :8] = torch.where(eh_dir[..., None], nova, st[..., :8])
    st[..., :8] = torch.where((a == 14)[..., None], torch.zeros_like(st[..., :8]), st[..., :8])
    st[..., 8] = torch.where(a == 13, 1.0, torch.where(a == 15, 0.0, st[..., 8]))
    st[..., 9] = torch.where(a == 17, 1.0, torch.where(a == 18, 0.0, st[..., 9]))
    return st


def janela(comp: torch.Tensor, t: int) -> torch.Tensor:
    """comp: [T, E, A, 12] -> [E, A, K*12] com s_{t+k} - s_t, k = 1..K."""
    base = comp[t]
    return torch.cat([comp[t + k] - base for k in range(1, K + 1)], -1)


def _direcao_para(dx, dy):
    v = torch.stack([dx, dy], -1)
    return (v @ DIR8.T).argmax(-1) + 1


# ----------------------------------------------------------------------------- 1. dados do IDM

@torch.no_grad()
def dados_idm(n_envs=64, passos=3001, seed=21, p_aleatorio=0.25, threads=0):
    """Ações conhecidas: o bot do GRF (pressure -> correr para a bola) com trechos aleatórios
    mantidos por durações geométricas. Retorna X [N, D_IDM] e y [N] (ação canônica)."""
    b = cuju.BatchEnvironment("5_vs_5_l4_r0", environment_count=n_envs, device="cpu", with_raw=True,
                              action_set="full", seed=seed, threads=threads)
    simple = b.reset()
    bots = [Bot(b, i) for i in range(4)]
    g = torch.Generator().manual_seed(seed)
    E, A = n_envs, 4
    modo_aleat = torch.zeros((E, A), dtype=torch.bool)
    acao_aleat = torch.zeros((E, A), dtype=torch.long)
    obs_l, acao_l, comp_l, done_l = [], [], [], []
    for t in range(passos + K):
        raw = b.raw()
        obs = obs_torch(simple, raw)
        a_bot = torch.stack([bt.act(raw) for bt in bots], 1).long()
        me = raw["active"].long().clamp(min=0)
        pos = torch.gather(raw["left_team"], 2, me[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
        bola = raw["ball"][..., :2]
        a_bot = torch.where(a_bot == 21, _direcao_para(bola[..., 0] - pos[..., 0], bola[..., 1] - pos[..., 1]), a_bot)
        a_bot = torch.where(a_bot == 30, torch.zeros_like(a_bot), a_bot)
        # trechos aleatórios: entra com p_aleatorio/8 por passo, sai com 1/6 (duração média 6)
        entra = torch.rand((E, A), generator=g) < p_aleatorio / 8
        sai = torch.rand((E, A), generator=g) < 1 / 6
        novo = entra & ~modo_aleat
        acao_aleat = torch.where(novo, torch.randint(0, 19, (E, A), generator=g), acao_aleat)
        modo_aleat = (modo_aleat & ~sai) | novo
        # dentro de um trecho aleatório: repete a ação sorteada às vezes, às vezes sorteia outra
        resorteia = modo_aleat & (torch.rand((E, A), generator=g) < 0.3)
        acao_aleat = torch.where(resorteia, torch.randint(0, 19, (E, A), generator=g), acao_aleat)
        a = torch.where(modo_aleat, acao_aleat, a_bot)
        obs_l.append(obs.clone()); acao_l.append(a.clone()); comp_l.append(compacto(raw))
        simple, _, done, _ = b.step(a.to(torch.int32))
        done_l.append(done.clone())
    b.close()
    obs_t = torch.stack(obs_l); acao_t = torch.stack(acao_l); comp_t = torch.stack(comp_l); done_t = torch.stack(done_l)
    X, y = [], []
    for t in range(passos):
        valido = done_t[t:t + K].sum(0) == 0       # janela não cruza um fim de partida
        x = torch.cat([obs_t[t], janela(comp_t, t)], -1)
        c = canonica(acao_t[t], obs_t[t])
        X.append(x[valido].reshape(-1, d_idm())); y.append(c[valido].reshape(-1))
    return torch.cat(X), torch.cat(y)


# ----------------------------------------------------------------------------- 2. IDM

class IDM(nn.Module):
    def __init__(self, ocultas=512):
        super().__init__()
        self.register_buffer("media", torch.zeros(d_idm()))
        self.register_buffer("desvio", torch.ones(d_idm()))
        self.net = nn.Sequential(nn.Linear(d_idm(), ocultas), nn.ReLU(), nn.Linear(ocultas, ocultas), nn.ReLU(),
                                 nn.Linear(ocultas, ocultas), nn.ReLU(), nn.Linear(ocultas, 19))

    def forward(self, x):
        return self.net(((x - self.media) / self.desvio).clamp(-10, 10))


def _treina_classificador(modelo, X, y, Xv, yv, epocas, lr, bs, nome, pesos=None):
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epocas)
    for ep in range(epocas):
        modelo.train()
        perm = torch.randperm(X.shape[0])
        perda_m = 0.0
        for i in range(0, X.shape[0], bs):
            idx = perm[i:i + bs]
            perda = F.cross_entropy(modelo(X[idx]) if not hasattr(modelo, "logits") else modelo.logits(X[idx]), y[idx],
                                    weight=pesos)
            opt.zero_grad(); perda.backward(); opt.step()
            perda_m += perda.item() * len(idx)
        sched.step()
        acc = acuracia(modelo, Xv, yv)
        print(f"[{nome}] época {ep + 1}/{epocas} loss={perda_m / X.shape[0]:.4f} acc_val={acc:.4f}", flush=True)
    return acc


@torch.no_grad()
def acuracia(modelo, X, y, bs=65536):
    modelo.eval()
    certo = 0
    for i in range(0, X.shape[0], bs):
        lg = modelo(X[i:i + bs]) if not hasattr(modelo, "logits") else modelo.logits(X[i:i + bs])
        certo += int((lg.argmax(-1) == y[i:i + bs]).sum())
    return certo / X.shape[0]


@torch.no_grad()
def acuracia_por_classe(modelo, X, y):
    pred = modelo(X).argmax(-1)
    out = {}
    for c in range(19):
        m = y == c
        if int(m.sum()):
            out[c] = (int(m.sum()), round(float((pred[m] == c).float().mean()), 3))
    return out


def treina_idm(X, y, epocas=12, lr=1e-3, bs=4096, balancear=0.0):
    """balancear=0.5 -> pesos de classe ∝ freq^-0.5 (chutes e passes são raros e importam)."""
    n = X.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    nv = n // 10
    iv, it = perm[:nv], perm[nv:]
    idm = IDM()
    idm.media.copy_(X[it].mean(0)); idm.desvio.copy_(X[it].std(0) + 1e-3)
    pesos = None
    if balancear:
        freq = torch.bincount(y[it], minlength=19).float().clamp(min=1) / it.numel()
        pesos = freq ** (-balancear)
        pesos = pesos / (pesos * freq).sum()
    acc = _treina_classificador(idm, X[it], y[it], X[iv], y[iv], epocas, lr, bs, "IDM", pesos)
    return idm, acc, acuracia_por_classe(idm, X[iv], y[iv])


# ----------------------------------------------------------------------------- 3. rotular a IA

@torch.no_grad()
def rotula_ia(idm, n_envs=96, passos=3001, seed=77, threads=0):
    """A IA joga nossos 4 jogadores (ação 19). Rotulamos cada passo com o IDM, mantendo o estado
    sticky virtual. Retorna obs_v1 (com sticky virtual) [N, 127] e rótulos [N]."""
    b = cuju.BatchEnvironment("5_vs_5_l4_r0", environment_count=n_envs, device="cpu", with_raw=True,
                              action_set="v2", seed=seed, threads=threads)
    simple = b.reset()
    E, A = n_envs, 4
    acoes = torch.full((E, A), 19, dtype=torch.int32)
    obs_l, comp_l, done_l = [], [], []
    for _ in range(passos + K):
        raw = b.raw()
        obs_l.append(obs_torch(simple, raw)); comp_l.append(compacto(raw))
        simple, _, done, _ = b.step(acoes)
        done_l.append(done.clone())
    b.close()
    obs_t = torch.stack(obs_l); comp_t = torch.stack(comp_l); done_t = torch.stack(done_l)
    idm.eval()
    sticky = torch.zeros((E, A, 10))
    X, y = [], []
    hist = torch.zeros(19)
    for t in range(passos):
        o = obs_t[t].clone()
        o[..., 115:125] = sticky
        x = torch.cat([o, janela(comp_t, t)], -1)
        rot = idm(x).argmax(-1)
        valido = done_t[t:t + K].sum(0) == 0
        X.append(o[valido].reshape(-1, DIM_OBS)); y.append(rot[valido].reshape(-1))
        hist += torch.bincount(rot.flatten(), minlength=19).float()
        sticky = aplica_sticky(o, rot)
        sticky[done_t[t].bool()] = 0.0      # partida nova: nada apertado
    return torch.cat(X), torch.cat(y), (hist / hist.sum()).tolist()


# ----------------------------------------------------------------------------- 4. BC

def treina_bc(X, y, epocas=10, lr=1e-3, bs=4096, ocultas=(256, 256)):
    n = X.shape[0]
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    nv = n // 10
    iv, it = perm[:nv], perm[nv:]
    pol = AtorCritico(dim_obs=X.shape[1], ocultas=ocultas)
    pol.norm.atualiza(X[it])
    acc = _treina_classificador(pol, X[it], y[it], X[iv], y[iv], epocas, lr, bs, "BC")
    return pol, acc


# ----------------------------------------------------------------------------- professor scriptado

_DIR_TEMPLATE = torch.tensor([5, 4, 3, 2, 1, 8, 7, 6])   # right, top_right, top, top_left, left, ... (experimentos/adversarios/template/agent.py)


def acao_template(raw) -> torch.Tensor:
    """O agente do template (arena/template/agent.py), vetorizado: corre para a bola; com a bola,
    conduz para o gol e chuta a < 0,3 dele. Vence a IA 0,05 no GRF real com 1 jogador."""
    me = raw["active"].long().clamp(min=0)
    pos = torch.gather(raw["left_team"], 2, me[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
    bola = raw["ball"][..., :2]
    tem = (raw["ball_owned_team"] == 0) & (raw["ball_owned_player"] == raw["active"])
    gol = torch.tensor([1.0, 0.0], device=pos.device)
    alvo = torch.where(tem[..., None], gol.expand_as(pos), bola)
    d = alvo - pos
    ang = torch.atan2(-d[..., 1], d[..., 0])
    idx = torch.round(ang / (math.pi / 4)).long() % 8
    acao = _DIR_TEMPLATE.to(idx.device)[idx]
    chute = tem & ((gol - pos).norm(dim=-1) < 0.3)
    return torch.where(chute, torch.full_like(acao, 12), acao)


@torch.no_grad()
def dados_template(agentes=4, n_envs=128, passos=3001, seed=31, eps=0.2, threads=0, versao=1):
    """BC com rótulos EXATOS do professor scriptado. Coleta com ruído (DART, Laskey et al. 2017):
    com prob. eps a ação EXECUTADA é aleatória, mas o rótulo é sempre a do professor — assim o
    dataset tem estados "fora da trajetória ideal" com a correção certa."""
    b = cuju.BatchEnvironment(f"5_vs_5_l{agentes}_r0", environment_count=n_envs, device="cpu",
                              with_raw=True, seed=seed, threads=threads)
    simple = b.reset()
    g = torch.Generator().manual_seed(seed)
    X, y = [], []
    for _ in range(passos):
        raw = b.raw()
        obs = obs_torch(simple, raw, versao)
        rot = acao_template(raw)
        X.append(obs.reshape(-1, obs.shape[-1]).clone()); y.append(rot.reshape(-1).clone())
        ruido = torch.rand(rot.shape, generator=g) < eps
        exec_ = torch.where(ruido, torch.randint(0, 19, rot.shape, generator=g), rot)
        simple, _, _, _ = b.step(exec_.to(torch.int32))
    b.close()
    return torch.cat(X), torch.cat(y)


# ----------------------------------------------------------------------------- linha de comando

def main():
    from treino.avaliacao import avaliar
    p = argparse.ArgumentParser()
    p.add_argument("etapa", choices=["tudo", "template"])
    p.add_argument("--saida", default="runs/imitacao")
    p.add_argument("--envs-idm", type=int, default=64)
    p.add_argument("--envs-ia", type=int, default=96)
    p.add_argument("--epocas-idm", type=int, default=12)
    p.add_argument("--epocas-bc", type=int, default=10)
    p.add_argument("--janela", type=int, default=4, help="K: passos futuros vistos pelo IDM")
    p.add_argument("--balancear", type=float, default=0.0)
    p.add_argument("--agentes", type=int, default=4, help="só para 'template'")
    p.add_argument("--envs-template", type=int, default=128, help="só para 'template'")
    p.add_argument("--eps", type=float, default=0.2, help="ruído DART na coleta, só para 'template'")
    p.add_argument("--obs-versao", type=int, default=1, help="só para 'template': 1 = obs_v1, 2 = obs_v2")
    a = p.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    torch.manual_seed(0)
    global K
    K = a.janela
    from treino.meta import grava as grava_meta
    grava_meta(a.saida, device="cpu", etapa=a.etapa)
    if a.etapa == "template":
        return main_template(a)
    tempos = {}

    t0 = time.perf_counter()
    X, y = dados_idm(n_envs=a.envs_idm)
    tempos["dados_idm_s"] = time.perf_counter() - t0
    print(f"dados IDM: {X.shape[0]:,} amostras em {tempos['dados_idm_s']:.0f}s", flush=True)
    dist_rot = (torch.bincount(y, minlength=19).float() / y.numel()).tolist()

    t0 = time.perf_counter()
    idm, acc_idm, por_classe = treina_idm(X, y, epocas=a.epocas_idm, balancear=a.balancear)
    tempos["treino_idm_s"] = time.perf_counter() - t0
    torch.save(idm.state_dict(), os.path.join(a.saida, "idm.pt"))
    del X, y

    t0 = time.perf_counter()
    Xb, yb, hist_ia = rotula_ia(idm, n_envs=a.envs_ia)
    tempos["rotular_ia_s"] = time.perf_counter() - t0
    print(f"dataset da IA: {Xb.shape[0]:,} amostras em {tempos['rotular_ia_s']:.0f}s", flush=True)

    t0 = time.perf_counter()
    pol, acc_bc = treina_bc(Xb, yb, epocas=a.epocas_bc)
    tempos["treino_bc_s"] = time.perf_counter() - t0
    salva(pol, os.path.join(a.saida, "bc.pt"))

    t0 = time.perf_counter()
    aval = {}
    for det in (True, False):
        r = avaliar(pol, partidas=64, agentes=4, deterministico=det)
        r.pop("hist_acoes")
        aval["det" if det else "est"] = r
        print(f"BC ({'det' if det else 'est'}) x IA: {r}", flush=True)
    tempos["avaliacao_s"] = time.perf_counter() - t0
    resumo = dict(acc_idm_val=acc_idm, acc_idm_por_classe=por_classe, dist_rotulos_idm=dist_rot,
                  dist_rotulos_ia=hist_ia, acc_bc_val=acc_bc, avaliacao=aval, tempos=tempos)
    with open(os.path.join(a.saida, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2)
    print(json.dumps({k: v for k, v in resumo.items() if k not in ("acc_idm_por_classe",)}, indent=1)[:3000])



def main_template(a):
    """BC do professor scriptado: coleta com ruído DART, treina, avalia contra a IA."""
    from treino.avaliacao import avaliar
    t0 = time.perf_counter()
    X, y = dados_template(agentes=a.agentes, n_envs=a.envs_template, eps=a.eps, versao=a.obs_versao)
    t_dados = time.perf_counter() - t0
    print(f"dados template: {X.shape[0]:,} amostras em {t_dados:.0f}s", flush=True)
    t0 = time.perf_counter()
    pol, acc = treina_bc(X, y, epocas=a.epocas_bc)
    t_bc = time.perf_counter() - t0
    salva(pol, os.path.join(a.saida, "bc.pt"))
    aval = {}
    for det in (True, False):
        r = avaliar(pol, partidas=64, agentes=a.agentes, deterministico=det)
        r.pop("hist_acoes")
        aval["det" if det else "est"] = r
        print(f"BC-template ({'det' if det else 'est'}) x IA: {r}", flush=True)
    json.dump(dict(professor="template", agentes=a.agentes, eps=a.eps, obs_versao=a.obs_versao, acc_bc_val=acc, avaliacao=aval,
                   tempos=dict(dados_s=t_dados, treino_bc_s=t_bc)),
              open(os.path.join(a.saida, "resumo.json"), "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
