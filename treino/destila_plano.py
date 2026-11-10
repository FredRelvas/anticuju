"""Destilar o planejador com o simulador na rede (09/11, pedido do Fred).

O planejador de `treino/mundo.py` (`joga_mpc_oraculo`) decide pelo jogador com a bola: joga cada uma de 8
candidatas por H passos numa cópia do estado, com o resto do time e o adversário seguindo as próprias redes,
e fecha o horizonte com o crítico. Com H=16 ele levou o aluno do passe de -0,63 a +2,38 contra o defense_v3
(DIARIO, 08/11), mas custa ~90 ms por decisão e precisa do simulador: não cabe na arena (20 ms, sem cuju).
Aqui a rede aprende a imitar as escolhas dele (uma rodada de melhoria de política, como no AlphaZero):

  1. coleta: o planejador joga com a política contra cada adversário e grava, em cada decisão, a obs do
     portador e a ação escolhida; a cada 16 passos grava também as obs dos 4 agentes (as âncoras);
  2. ajusta: só o ator muda, com cross-entropy nas escolhas do planejador e KL(política original || nova)
     nas âncoras, para o resto do comportamento ficar como estava. O crítico não muda;
  3. avalia: a política pura, sem planejador, original e ajustada, nas mesmas partidas contra cada adversário.

Com `--iteracoes 2`, a 2ª coleta usa a política ajustada (DAgger: os estados que a nova política visita).

    python -m treino.destila_plano tudo --politica runs/b4b_fase2/b4b_kl_fixo_s2/final.pt \\
        --saida runs/b4c_plano/plano_kl_fixo_s2 [--partidas 16] [--H 16] [--iteracoes 1] [--threads 4]
    python -m treino.destila_plano coleta --politica X.pt --adversario teams/grf_defense_v3 --saida D [...]
    python -m treino.destila_plano ajusta --politica X.pt --dados D/dados_it1_*.pt --saida D
    python -m treino.destila_plano avalia --politica X.pt --nova D/final.pt --saida D

Os adversários são os 9 do GRF MARL e a IA do jogo (0,05). O template não entra: o planejador não simula o
agente scriptado. Cuidado ao ler o resultado: o planejador conhece o adversário exatamente, então a rede
pode aprender respostas a esses 10 times; a régua é a arena, contra times que a coleta não viu.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import time

import torch
import torch.nn.functional as F

from treino.mundo import joga_mpc_oraculo
from treino.rede import carrega, salva

GRF = ["teams/grf_GKBug_v0", "teams/grf_GKBug_v1", "teams/grf_GKBug_v2", "teams/grf_GKBug_v3",
       "teams/grf_PassingMain_v1", "teams/grf_PassingMain_v2", "teams/grf_defense_v3",
       "teams/grf_3-1_LongPass", "teams/grf_3-1_formation"]
ADVERSARIOS = GRF + [None]          # None = a IA do jogo


def rotulo(adv):
    return os.path.basename(adv.rstrip("/")) if adv else "ia"


def coleta(politica_pt, adversario, saida, iteracao=1, partidas=16, H=16, threads=4, seed=1000, passos=3001):
    """Uma partida em lote contra um adversário, com o planejador; grava dados_it<i>_<adv>.pt."""
    os.makedirs(saida, exist_ok=True)
    arq = os.path.join(saida, f"dados_it{iteracao}_{rotulo(adversario)}.pt")
    if os.path.exists(arq):
        print(f"[plano] {arq} já existe", flush=True)
        return arq
    pol = carrega(politica_pt).eval()
    reg = {}
    t0 = time.perf_counter()
    res = joga_mpc_oraculo(pol, partidas, seed=seed + 97 * iteracao, H=H, threads=threads, passos=passos,
                           adversario=adversario, registro=reg)
    dados = {k: torch.cat(v) for k, v in reg.items()}
    dados["meta"] = dict(adversario=rotulo(adversario), politica=politica_pt, iteracao=iteracao, H=H,
                         partidas=partidas, saldo_planejador=res["saldo"], decisoes=res["decisoes_mpc"],
                         trocas=res["trocas_mpc"], ms_por_decisao=res["ms_por_decisao"],
                         minutos=(time.perf_counter() - t0) / 60)
    torch.save(dados, arq)
    m = dados["meta"]
    print(f"[plano] it{iteracao} x {m['adversario']}: planejador {m['saldo_planejador']:+.2f}, {m['decisoes']} decisões "
          f"({100 * m['trocas'] / max(m['decisoes'], 1):.0f}% trocadas), {m['ms_por_decisao']:.0f} ms/decisão, "
          f"{m['minutos']:.1f} min", flush=True)
    return arq


def ajusta(politica_pt, arquivos, saida, epocas=5, lr=1e-4, lam_kl=1.0, bs=2048, seed=0, nome="final.pt"):
    """Ajusta o ator da política para imitar o planejador, ancorado nela mesma."""
    torch.manual_seed(seed)
    ref = carrega(politica_pt).eval().requires_grad_(False)
    nova = copy.deepcopy(ref).requires_grad_(False)
    nova.ator.requires_grad_(True)
    ds = [torch.load(a, weights_only=False) for a in arquivos]
    O = torch.cat([d["obs"] for d in ds]); Y = torch.cat([d["alvo"] for d in ds])
    P0 = torch.cat([d["cand"][:, 0] for d in ds])          # a ação mais provável da política original
    A = torch.cat([d["ancora"] for d in ds])
    n = O.shape[0]
    perm = torch.randperm(n); nv = max(n // 10, 1)
    iv, it = perm[:nv], perm[nv:]
    pa = torch.randperm(A.shape[0]); na = max(A.shape[0] // 10, 1)
    av, at = pa[:na], pa[na:]
    with torch.no_grad():
        lp_ref_A = F.log_softmax(ref.logits(A), -1)

    @torch.no_grad()
    def mede(rede):
        lg = rede.logits(O[iv])
        acerto = (lg.argmax(-1) == Y[iv]).float().mean().item()
        troca = Y[iv] != P0[iv]
        acerto_trocas = (lg.argmax(-1)[troca] == Y[iv][troca]).float().mean().item() if troca.any() else float("nan")
        lpn = F.log_softmax(rede.logits(A[av]), -1)
        kl = (lp_ref_A[av].exp() * (lp_ref_A[av] - lpn)).sum(-1).mean().item()
        muda = (lpn.argmax(-1) != lp_ref_A[av].argmax(-1)).float().mean().item()
        return dict(acerto=acerto, acerto_trocas=acerto_trocas, kl_ancora=kl, ancora_muda=muda)

    hist = [dict(epoca=0, **mede(nova))]
    print(f"[plano] {n:,} decisões ({(Y != P0).float().mean().item():.0%} trocadas), {A.shape[0]:,} âncoras; "
          f"antes: {hist[0]}", flush=True)
    opt = torch.optim.Adam(nova.ator.parameters(), lr=lr)
    nova.train()
    for ep in range(1, epocas + 1):
        ordem = it[torch.randperm(it.numel())]
        for i in range(0, ordem.numel(), bs):
            j = ordem[i:i + bs]
            k = at[torch.randint(at.numel(), (bs,))]
            ce = F.cross_entropy(nova.logits(O[j]), Y[j])
            lpn = F.log_softmax(nova.logits(A[k]), -1)
            kl = (lp_ref_A[k].exp() * (lp_ref_A[k] - lpn)).sum(-1).mean()
            loss = ce + lam_kl * kl
            opt.zero_grad(); loss.backward(); opt.step()
        nova.eval()
        hist.append(dict(epoca=ep, **mede(nova)))
        nova.train()
        print(f"[plano] época {ep}: {hist[-1]}", flush=True)
    nova.eval().requires_grad_(False)
    ck = torch.load(politica_pt, map_location="cpu", weights_only=False)
    os.makedirs(saida, exist_ok=True)
    salva(nova, os.path.join(saida, nome), cfg=ck.get("cfg"), origem=politica_pt,
          destila_plano=dict(arquivos=arquivos, epocas=epocas, lr=lr, lam_kl=lam_kl))
    with open(os.path.join(saida, nome.replace(".pt", "_ajuste.json")), "w", encoding="utf-8") as f:
        json.dump(dict(politica=politica_pt, arquivos=arquivos, decisoes=n, ancoras=int(A.shape[0]),
                       historico=hist), f, indent=1)
    return os.path.join(saida, nome)


def avalia(politica_pt, nova_pt, saida, partidas=32, threads=4, seed=4242, passos=3001, adversarios=None):
    """Política pura (sem planejador nem anticongelamento) original × ajustada, nas mesmas partidas."""
    res = {}
    for adv in (adversarios or ADVERSARIOS):
        lin = {}
        for nome, pt in (("original", politica_pt), ("ajustada", nova_pt)):
            r = joga_mpc_oraculo(carrega(pt).eval(), partidas, seed=seed, threads=threads, adversario=adv,
                                 planejar=False, passos=passos)
            lin[nome] = {k: r[k] for k in ("saldo", "saldo_ep", "vitorias", "empates", "derrotas")}
        res[rotulo(adv)] = lin
        print(f"[plano] x {rotulo(adv)}: original {lin['original']['saldo']:+.2f}, "
              f"ajustada {lin['ajustada']['saldo']:+.2f} ± {lin['ajustada']['saldo_ep']:.2f}", flush=True)
    med = {k: sum(v[k]["saldo"] for v in res.values()) / len(res) for k in ("original", "ajustada")}
    print(f"[plano] média x os {len(res)}: original {med['original']:+.2f}, ajustada {med['ajustada']:+.2f}", flush=True)
    with open(os.path.join(saida, "avaliacao_pura.json"), "w", encoding="utf-8") as f:
        json.dump(dict(original=politica_pt, ajustada=nova_pt, partidas=partidas, seed=seed, media=med,
                       por_adversario=res), f, indent=1)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etapa", choices=["tudo", "coleta", "ajusta", "avalia"])
    p.add_argument("--politica", required=True)
    p.add_argument("--saida", required=True)
    p.add_argument("--adversario", default=None, help="coleta: pasta teams/grf_* ou vazio = IA")
    p.add_argument("--dados", nargs="+", default=None, help="ajusta: arquivos dados_*.pt")
    p.add_argument("--nova", default=None, help="avalia: a política ajustada")
    p.add_argument("--partidas", type=int, default=16, help="coleta: partidas por adversário")
    p.add_argument("--partidas-aval", type=int, default=32)
    p.add_argument("--H", type=int, default=16)
    p.add_argument("--iteracoes", type=int, default=1)
    p.add_argument("--iteracao", type=int, default=1, help="coleta: o número da iteração no nome do arquivo")
    p.add_argument("--epocas", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lam-kl", type=float, default=1.0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--passos", type=int, default=3001, help="passos por partida (menos = teste rápido)")
    a = p.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    from treino.meta import grava as grava_meta
    grava_meta(a.saida, device="cpu", etapa=a.etapa, politica=a.politica)
    if a.etapa == "coleta":
        coleta(a.politica, a.adversario, a.saida, a.iteracao, a.partidas, a.H, a.threads, passos=a.passos)
    elif a.etapa == "ajusta":
        ajusta(a.politica, a.dados, a.saida, a.epocas, a.lr, a.lam_kl)
    elif a.etapa == "avalia":
        avalia(a.politica, a.nova, a.saida, a.partidas_aval, a.threads, passos=a.passos)
    else:
        t0 = time.perf_counter()
        atual = a.politica
        for i in range(1, a.iteracoes + 1):
            arqs = [coleta(atual, adv, a.saida, i, a.partidas, a.H, a.threads, passos=a.passos) for adv in ADVERSARIOS]
            todos = sorted(glob.glob(os.path.join(a.saida, "dados_it*_*.pt")))
            nome = "final.pt" if i == a.iteracoes else f"it{i}.pt"
            # cada iteração ajusta a política ORIGINAL com todos os dados até aqui (DAgger agrega)
            atual = ajusta(a.politica, todos, a.saida, a.epocas, a.lr, a.lam_kl, nome=nome)
        avalia(a.politica, atual, a.saida, a.partidas_aval, a.threads, passos=a.passos)
        with open(os.path.join(a.saida, "resumo.json"), "w", encoding="utf-8") as f:
            json.dump(dict(politica=a.politica, final=atual, iteracoes=a.iteracoes, partidas=a.partidas, H=a.H,
                           minutos=(time.perf_counter() - t0) / 60), f, indent=1)


if __name__ == "__main__":
    main()
