"""Sonda: qual "professor" vale imitar? Placar contra a IA do jogo (dificuldade 0,05) em 5_vs_5.

Candidatos, todos controlando os 4 jogadores de linha da esquerda:
- ia_ia      : 5_vs_5_l0_r0, a IA joga dos dois lados (referência de simetria)
- acao19     : action_set v2, os 4 agentes jogam a ação 19 (builtin_ai)
- bot_full   : o `bot` scriptado do GRF (cuju.players.Bot), action_set full (usa pressure)
- bot_19     : o mesmo bot, mas com pressure/release_pressure trocados por "ir na direção da bola"
               — só ações 0..18, que é o que a arena aceita
- aleatorio  : ações uniformes em 0..18
- parado     : idle

Cada candidato joga E partidas completas (3001 passos) com auto_reset=False.
"""
import argparse
import time

import torch
import cuju
from cuju.players import Bot

DIR8 = torch.tensor([[-1, 0], [-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1]], dtype=torch.float32)
DIR8 = DIR8 / DIR8.norm(dim=1, keepdim=True)  # ações 1..8: left, top_left, top, top_right, right, ...


def direcao_para(dx, dy):
    """Ação de direção (1..8) mais alinhada com o vetor (dx, dy)."""
    v = torch.stack([dx, dy], -1)
    return (v @ DIR8.T).argmax(-1) + 1


def jogar(nome, E, seed):
    action_set = {"bot_full": "full", "bot_19": "full", "acao19": "v2"}.get(nome, "default")
    cenario = "5_vs_5_l0_r0" if nome == "ia_ia" else "5_vs_5_l4_r0"
    b = cuju.BatchEnvironment(cenario, environment_count=E, device="cpu", auto_reset=False,
                              with_raw=True, action_set=action_set, seed=seed)
    b.reset()
    bots = [Bot(b, i) for i in range(4)] if nome.startswith("bot") else None
    g = torch.Generator().manual_seed(seed)
    gf = torch.zeros(E, dtype=torch.int64)
    ga = torch.zeros(E, dtype=torch.int64)
    cont = torch.zeros(19 if action_set == "default" else 33, dtype=torch.int64)
    t0 = time.perf_counter()
    for _ in range(3001):
        if nome == "ia_ia":
            a = torch.zeros((E, 0), dtype=torch.int32)
        elif nome == "acao19":
            a = torch.full((E, 4), 19, dtype=torch.int32)
        elif nome == "aleatorio":
            a = torch.randint(0, 19, (E, 4), dtype=torch.int32, generator=g)
        elif nome == "parado":
            a = torch.zeros((E, 4), dtype=torch.int32)
        else:
            raw = b.raw()
            a = torch.stack([bt.act(raw) for bt in bots], 1)
            if nome == "bot_19":
                # pressure (21) -> correr na direção da bola; release_pressure (30) -> idle
                me = raw["active"].long().clamp(min=0)
                pos = torch.gather(raw["left_team"], 2, me[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
                bola = raw["ball"][..., :2]
                d = direcao_para(bola[..., 0] - pos[..., 0], bola[..., 1] - pos[..., 1]).to(torch.int32)
                a = torch.where(a == 21, d, a)
                a = torch.where(a == 30, torch.zeros_like(a), a)
        if a.shape[1]:
            cont += torch.bincount(a.flatten().long(), minlength=cont.numel())[: cont.numel()]
        _, _, done, info = b.step(a)
        sr = info["score_reward"]
        gf += (sr > 0).long()
        ga += (sr < 0).long()
        if bool(done.bool().all()):
            break
    dt = time.perf_counter() - t0
    b.close()
    return gf, ga, cont, dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--candidatos", nargs="+",
                   default=["ia_ia", "acao19", "bot_full", "bot_19", "aleatorio", "parado"])
    a = p.parse_args()
    print("candidato,partidas,gols_pro_media,gols_contra_media,saldo_medio,vitorias,empates,derrotas,segundos")
    for nome in a.candidatos:
        gf, ga, cont, dt = jogar(nome, a.envs, a.seed)
        v = int((gf > ga).sum()); e = int((gf == ga).sum()); d = int((gf < ga).sum())
        print(f"{nome},{a.envs},{gf.float().mean():.2f},{ga.float().mean():.2f},"
              f"{(gf - ga).float().mean():+.2f},{v},{e},{d},{dt:.0f}", flush=True)
        if cont.sum() > 0:
            top = torch.argsort(cont, descending=True)[:6]
            frac = (cont[top].float() / cont.sum()).tolist()
            print("   ações mais usadas:", [(int(i), round(f, 3)) for i, f in zip(top, frac)], flush=True)


if __name__ == "__main__":
    main()
