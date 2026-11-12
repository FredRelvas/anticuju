"""Torneio no cuju entre candidatos a my_team, para escolher sem a arena (11/11, pedido do Fred).

O cuju é o motor do GRF bit a bit; os 9 do GRF MARL e o Omega jogam em lote (treino/grf_marl.py, treino/omega.py) e
os nossos jogam como no agent.py exportado (determinísticos, com o anticongelamento: template com a bola parada há
30 passos). Comparado com a arena: muito mais partidas por par no mesmo tempo, e roda num PC do LAB150 sem Docker
(o laboratório não tem Docker nem Apptainer). A arena fica para confirmar o vencedor.

Cada candidato joga contra os 9 do GRF MARL, o Omega e o template (`--seeds` x `--partidas`, sempre na esquerda,
como em treino.avaliacao) e contra cada outro candidato (os dois lados, as mesmas situações iniciais). Cada tarefa
grava um JSON em <saida>/tarefas/, então rodar de novo retoma; um candidato cujo arquivo ainda não existe fica de
fora (e entra numa próxima rodada do mesmo comando). No fim: <saida>/tabela.csv e <saida>/resumo.md.

Vício e estilo (12/11, pedido do Fred: buscar um estilo próprio, sem ficar viciado em vencer só o GRF MARL ou só o
Omega). `--reservado nome=ckpt` são redes que NUNCA entram no treino (nem no pool): se um candidato sobe contra o GRF
MARL e o Omega e cai contra elas, é vício. Nos jogos contra os reservados mede-se também o estilo: a fração das
ações do candidato iguais à que o PassingMain_v2, o GKBug_v0 e o Omega jogariam no mesmo estado.

    python experimentos/scripts/torneio_cuju.py --saida runs/torneio_cuju/1111 \\
        --candidato my_team=relatorio/dados/b4b_fase2/campeao_kl_fixo_s2.pt \\
        --candidato geracao2=relatorio/dados/b4c_kl_fixo/campeao_geracao2.pt --processos 6 --threads 2
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

GRF = ["GKBug_v0", "GKBug_v1", "GKBug_v2", "GKBug_v3", "PassingMain_v1", "PassingMain_v2", "defense_v3",
       "3-1_LongPass", "3-1_formation"]
EXTERNOS = {**{n: f"teams/grf_{n}" for n in GRF}, "omega": "teams/omega_aluno"}
REFERENCIAS = {"PassingMain_v2": "teams/grf_PassingMain_v2", "GKBug_v0": "teams/grf_GKBug_v0", "omega": "teams/omega_aluno"}
KW = dict(agentes=4, deterministico=True, parado_max=30, parado_modo="template")


def _tarefa(args):
    """Uma tarefa: (candidato, adversário, seed). Devolve o caminho do JSON gravado."""
    import torch
    from treino.avaliacao import avaliar
    from treino.grf_marl import politica_externa
    from treino.rede import carrega

    tipo, nome, ckpt, adv, ckpt_adv, seed, partidas, threads, arq = args
    torch.set_num_threads(threads)
    t0 = time.time()
    m = carrega(ckpt).eval()
    if tipo == "externo":
        r = avaliar(m, partidas, seed=seed, adversario=politica_externa(EXTERNOS[adv], seed=seed), threads=threads, **KW)
        saldos = r["saldo_por_partida"]
    elif tipo == "template":
        r = avaliar(m, partidas, seed=seed, adversario="template", threads=threads, **KW)
        saldos = r["saldo_por_partida"]
    else:                                   # confronto (ou reservado): os dois lados, as mesmas seeds
        m2 = carrega(ckpt_adv).eval()
        refs = ({n: politica_externa(p, seed=seed) for n, p in REFERENCIAS.items()} if tipo == "reservado" else None)
        ida = avaliar(m, partidas, seed=seed, adversario=m2, threads=threads, referencias=refs, **KW)
        volta = avaliar(m2, partidas, seed=seed, adversario=m, threads=threads, **KW)
        saldos = list(ida["saldo_por_partida"]) + [-s for s in volta["saldo_por_partida"]]
        estilo = ida.get("estilo") or None
    json.dump(dict(candidato=nome, adversario=adv, tipo=tipo, seed=seed, saldos=saldos,
                   estilo=estilo if tipo == "reservado" else None, minutos=(time.time() - t0) / 60),
              open(arq + ".tmp", "w"))
    os.replace(arq + ".tmp", arq)
    print(f"{nome} x {adv} (seed {seed}): {sum(saldos) / len(saldos):+.2f} em {len(saldos)} | "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)
    return arq


def tarefas(cands, reservados, seeds, partidas, threads, pasta):
    nomes = list(cands)
    out = []
    for i, c in enumerate(nomes):
        for s in seeds:
            for adv in list(EXTERNOS) + ["template"]:
                out.append(("template" if adv == "template" else "externo", c, cands[c], adv, None, s))
            for c2 in nomes[i + 1:]:
                out.append(("confronto", c, cands[c], c2, cands[c2], s))
            for r, ck in reservados.items():
                out.append(("reservado", c, cands[c], r, ck, s))
    return [(*t, partidas, threads, os.path.join(pasta, f"{t[1]}__{t[3]}__{t[5]}.json")) for t in out]


def resumo(saida, nomes, reservados=()):
    from treino.avaliacao import ic95
    res, estilo = {}, {}
    for f in os.listdir(os.path.join(saida, "tarefas")):
        if not f.endswith(".json"):
            continue
        d = json.load(open(os.path.join(saida, "tarefas", f)))
        if d["candidato"] not in nomes or (d["adversario"] not in nomes and d["adversario"] not in EXTERNOS
                                           and d["adversario"] != "template" and d["adversario"] not in reservados):
            continue
        res.setdefault((d["candidato"], d["adversario"]), []).extend(d["saldos"])
        for n, v in (d.get("estilo") or {}).items():
            estilo.setdefault((d["candidato"], n), []).append(v)
        if d["adversario"] in nomes:        # o confronto vale para os dois lados
            res.setdefault((d["adversario"], d["candidato"]), []).extend(-s for s in d["saldos"])
    linhas = []
    for (c, a), ss in sorted(res.items()):
        m, lo, hi = ic95(ss)
        linhas.append(dict(candidato=c, adversario=a, saldo=m, ic_lo=lo, ic_hi=hi, partidas=len(ss),
                           vitorias=sum(s > 0 for s in ss), empates=sum(s == 0 for s in ss),
                           derrotas=sum(s < 0 for s in ss)))
    with open(os.path.join(saida, "tabela.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    fmt = lambda c, a: (lambda ss: "" if not ss else "{:+.2f} [{:+.2f}, {:+.2f}]".format(*ic95(ss)))(res.get((c, a)))  # noqa: E731
    cab = ["candidato", "média × 9 GRF MARL", "pior dos 9", "Omega", "template"] + [f"× {n}" for n in nomes]
    md = ["| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)]
    for c in nomes:
        grf = [res[(c, g)] for g in GRF if (c, g) in res]
        todos = [s for ss in grf for s in ss]
        media = ("{:+.2f} [{:+.2f}, {:+.2f}]".format(*ic95(todos)) + ("" if len(grf) == 9 else f" ({len(grf)}/9)")
                 if grf else "")
        pior = min(((sum(res[(c, g)]) / len(res[(c, g)]), g) for g in GRF if (c, g) in res), default=None)
        md.append("| " + " | ".join([c, media, f"{pior[0]:+.2f} ({pior[1]})" if pior else "", fmt(c, "omega"),
                                     fmt(c, "template")] + [fmt(c, n) if n != c else "—" for n in nomes]) + " |")
    n_por_par = sorted({len(ss) for ss in res.values()})
    md.append(f"\nSaldo por partida do candidato da linha, IC 95%; partidas por par: {n_por_par}. "
              "Contra o GRF MARL, a média é sobre as partidas dos 9 juntas.")
    if reservados:
        refs = list(REFERENCIAS)
        cab = (["candidato", "média × reservados"] + [f"× {r}" for r in reservados]
               + [f"ações iguais a {n}" for n in refs])
        md += ["", "**Vício e estilo.** Os reservados nunca entram no treino; o estilo é medido nos jogos contra eles.", "",
               "| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)]
        for c in nomes:
            todos = [s for r in reservados for s in res.get((c, r), [])]
            media = "{:+.2f} [{:+.2f}, {:+.2f}]".format(*ic95(todos)) if todos else ""
            est = [f"{100 * sum(v) / len(v):.0f}%" if (v := estilo.get((c, n))) else "" for n in refs]
            md.append("| " + " | ".join([c, media] + [fmt(c, r) for r in reservados] + est) + " |")
    open(os.path.join(saida, "resumo.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--saida", required=True)
    p.add_argument("--candidato", action="append", required=True, metavar="NOME=CKPT")
    p.add_argument("--reservado", action="append", default=[], metavar="NOME=CKPT",
                   help="rede que nunca entra no treino: mede vício (saldo) e estilo (ações iguais às referências)")
    p.add_argument("--seeds", type=int, default=4, help="seeds do cuju por par (4242, 4243, ...)")
    p.add_argument("--partidas", type=int, default=32, help="partidas por seed (o confronto joga o dobro)")
    p.add_argument("--processos", type=int, default=6)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    cands, faltam = {}, []
    for c in a.candidato:
        nome, ckpt = c.split("=", 1)
        (cands.__setitem__(nome, ckpt) if os.path.exists(ckpt) else faltam.append(f"{nome} ({ckpt})"))
    if faltam:
        print("[torneio] fora desta rodada (arquivo não existe): " + ", ".join(faltam), flush=True)
    reservados = dict(r.split("=", 1) for r in a.reservado)
    for r, ck in reservados.items():
        if not os.path.exists(ck):
            raise SystemExit(f"reservado {r}: {ck} não existe")
    pasta = os.path.join(a.saida, "tarefas")
    os.makedirs(pasta, exist_ok=True)
    json.dump(dict(candidatos=cands, reservados=reservados, faltam=faltam, seeds=a.seeds, partidas=a.partidas, kw=KW,
                   referencias_estilo=REFERENCIAS), open(os.path.join(a.saida, "config.json"), "w"), indent=1)
    todas = tarefas(cands, reservados, [4242 + i for i in range(a.seeds)], a.partidas, a.threads, pasta)
    pend = [t for t in todas if not os.path.exists(t[-1])]
    print(f"[torneio] {len(cands)} candidatos, {len(todas)} tarefas, {len(pend)} pendentes, "
          f"{a.processos} processos x {a.threads} threads", flush=True)
    t0 = time.time()
    if pend:
        with mp.get_context("spawn").Pool(a.processos) as pool:
            for _ in pool.imap_unordered(_tarefa, pend):
                pass
    print(f"[torneio] {len(pend)} tarefas em {(time.time() - t0) / 60:.1f} min", flush=True)
    resumo(a.saida, list(cands), list(reservados))


if __name__ == "__main__":
    main()
