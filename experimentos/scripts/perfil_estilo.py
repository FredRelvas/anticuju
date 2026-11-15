"""Perfil de estilo dos nossos melhores times (13/11, pedido do Fred: ver como cada um joga, não só se vence).

Cada time joga, no cuju e como no agent.py exportado (determinístico, anticongelamento do template), contra um painel
fixo de adversários (o template, o Omega e o PassingMain_v2, por padrão). Da mesma avaliação que o treino usa
(treino/avaliacao.py) saem, além do saldo:
- a bola: posse, duração média da posse, trocas de posse, território (x médio da bola), bola parada;
- o ataque: chutes, passes pedidos com a bola, passes que chegaram a um companheiro, linha de fundo, escanteios;
- o time: jogadores perto da bola (enxame), distância entre companheiros, x médio de cada jogador de linha (o
  formato) e a pressão (fração da posse deles com um nosso a menos de 2 m da bola);
- as ações: a fração de cada uma das 19 (passe curto, longo, alto, chute, sprint, drible, carrinho, direções...);
- o estilo: a fração das ações iguais às que o PassingMain_v2, o GKBug_v0 e o Omega jogariam no mesmo estado.

Cada tarefa grava um JSON em <saida>/tarefas/ (rodar de novo retoma). No fim: <saida>/perfil.csv e <saida>/perfil.md.

    python experimentos/scripts/perfil_estilo.py --saida runs/perfil_estilo/1311 --processos 4 --threads 2
    python experimentos/scripts/perfil_estilo.py --saida runs/perfil_estilo/1511 \
        --time r4 --time "b9_livre=runs/b9_livre/b9_livre/final.pt=sem KL, 2,5B"     # só estes (os da lista pelo nome)

Com a mesma seed e o mesmo número de partidas, a tarefa de um time é a mesma em qualquer saída: dá para copiar os JSON
de uma saída anterior para <saida>/tarefas/ em vez de jogar de novo.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)

# os campeões de cada fase, na ordem em que foram o my_team (o r3 sem KL entra como contraste)
TIMES = [
    ("v2_s1", "relatorio/dados/b2_imitacao/campeao_v2_s1.pt", "imitar o template + PPO, 1 jogador (04/11)"),
    ("1para4_s3", "relatorio/dados/b2b_imitacao/campeao_1para4_s3.pt", "+100M com os 4 jogadores (07/11)"),
    ("liga_s1", "relatorio/dados/b3_selfplay/campeao_liga_s1.pt", "+100M de liga, self-play (08/11)"),
    ("dest_passe", "relatorio/dados/b4_destilacao/campeao_dest_passe_s1.pt", "destilação do PassingMain_v2 (08/11)"),
    ("kl_fixo_s2", "relatorio/dados/b4b_fase2/campeao_kl_fixo_s2.pt", "+100M de PPO com KL 0,2 (09/11)"),
    ("geracao2", "relatorio/dados/b4c_kl_fixo/campeao_geracao2.pt", "geração 2 (10/11; não foi my_team)"),
    ("M1", "relatorio/dados/b8_liga/campeao_principal_r1.pt", "liga, rodada 1, KL 0,1 (12/11)"),
    ("M2", "relatorio/dados/b8b_liga_r2/campeao_principal_r2.pt", "liga, rodada 2, KL 0,05 (12/11)"),
    ("r3_semKL", "runs/b8d_liga_r3/b8_principal_r3/final.pt", "liga, rodada 3, KL 0 (não passou)"),
    ("r4", "relatorio/dados/b8e_liga_r4/campeao_principal_r4.pt", "liga, rodada 4, KL 0,02 (my_team, 13/11)"),
]
PAINEL = {"template": "template", "omega": "teams/omega_aluno", "PassingMain_v2": "teams/grf_PassingMain_v2"}
REFERENCIAS = {"PassingMain_v2": "teams/grf_PassingMain_v2", "GKBug_v0": "teams/grf_GKBug_v0", "omega": "teams/omega_aluno"}
ACOES = ["parado", "esq", "cima_esq", "cima", "cima_dir", "dir", "baixo_dir", "baixo", "baixo_esq", "passe_longo",
         "passe_alto", "passe_curto", "chute", "sprint", "solta_dir", "solta_sprint", "carrinho", "drible", "solta_drible"]


def _tarefa(args):
    import torch
    from treino.avaliacao import avaliar
    from treino.grf_marl import politica_externa
    from treino.rede import carrega

    nome, ckpt, adv, seed, partidas, threads, arq = args
    torch.set_num_threads(threads)
    t0 = time.time()
    m = carrega(ckpt).eval()
    cfg = torch.load(ckpt, map_location="cpu", weights_only=True).get("cfg", {})     # quantos jogadores o treino usou
    agentes = int(cfg.get("agentes", 4) or 4)
    refs = {n: politica_externa(p, seed=seed) for n, p in REFERENCIAS.items()} if agentes == 4 else None
    oponente = "template" if PAINEL[adv] == "template" else politica_externa(PAINEL[adv], seed=seed)
    r = avaliar(m, partidas, agentes=agentes, seed=seed, adversario=oponente, threads=threads, deterministico=True,
                parado_max=30, parado_modo="template", referencias=refs)
    r = {k: v for k, v in r.items() if k != "saldo_por_partida"}
    json.dump(dict(time=nome, adversario=adv, seed=seed, agentes=agentes, **r), open(arq + ".tmp", "w"))
    os.replace(arq + ".tmp", arq)
    print(f"{nome} x {adv}: saldo {r['saldo']:+.2f}, posse {r['posse_nossa']:.2f} | {(time.time() - t0) / 60:.1f} min",
          flush=True)
    return arq


def resumo(saida, times):
    res = [json.load(open(os.path.join(saida, "tarefas", f))) for f in sorted(os.listdir(os.path.join(saida, "tarefas")))
           if f.endswith(".json")]
    linhas = []
    for r in res:
        h = r.pop("hist_acoes")
        est = r.pop("estilo") or {}
        linhas.append({**r, **{f"acao_{n}": h[i] for i, n in enumerate(ACOES)},
                       **{f"estilo_{n}": v for n, v in est.items()}})
    chaves = list(dict.fromkeys(k for l in linhas for k in l))
    with open(os.path.join(saida, "perfil.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, chaves)
        w.writeheader()
        w.writerows(linhas)

    def media(nome, k, advs=None):
        v = [l[k] for l in linhas if l["time"] == nome and k in l and (advs is None or l["adversario"] in advs)
             and l[k] == l[k]]
        return sum(v) / len(v) if v else float("nan")

    nomes = [n for n, _, _ in times if any(l["time"] == n for l in linhas)]
    advs = list(PAINEL)
    md = ["# Perfil de estilo dos nossos melhores times", "",
          f"Cuju, determinísticos com o anticongelamento do agent.py; contra {', '.join(advs)} "
          f"({linhas[0]['partidas'] if linhas else '?'} partidas cada). Médias sobre os {len(advs)} adversários, "
          "menos o saldo, que vai por adversário.", ""]
    desc = {n: d for n, _, d in times}
    md += ["## Quem é quem", "", "| time | o que é |", "|---|---|"] + [f"| `{n}` | {desc[n]} |" for n in nomes] + [""]
    md += ["## Saldo por partida", "", "| time | " + " | ".join(f"× {a}" for a in advs) + " |",
           "|---|" + "---|" * len(advs)]
    md += [f"| `{n}` | " + " | ".join(f"{media(n, 'saldo', [a]):+.2f}" for a in advs) + " |" for n in nomes] + [""]
    col = [("posse", "posse_nossa", "{:.0%}"), ("posse média (s)", "posse_media_s_nossa", "{:.1f}"),
           ("trocas de posse", "trocas_posse", "{:.0f}"), ("território (x da bola)", "territorio", "{:+.2f}"),
           ("bola parada nossa", "parada_nossa", "{:.0%}"), ("chutes", "chutes", "{:.1f}"),
           ("passes pedidos", "passes", "{:.0f}"), ("passes certos", "passes_certos", "{:.0%}"),
           ("linha de fundo", "linha_fundo", "{:.1f}"), ("escanteios", "escanteios", "{:.1f}")]
    md += ["## A bola e o ataque (por partida)", "", "| time | " + " | ".join(c[0] for c in col) + " |",
           "|---|" + "---|" * len(col)]
    md += [f"| `{n}` | " + " | ".join(fmt.format(media(n, k)) for _, k, fmt in col) + " |" for n in nomes] + [""]
    col = [("perto da bola (de 4)", "nossos_perto_bola", "{:.2f}"), ("enxame (3+ na bola)", "enxame", "{:.0%}"),
           ("distância entre companheiros (m)", "dist_companheiros_m", "{:.1f}"),
           ("x médio j1", "x_j1", "{:+.2f}"), ("j2", "x_j2", "{:+.2f}"), ("j3", "x_j3", "{:+.2f}"),
           ("j4", "x_j4", "{:+.2f}"), ("amplitude", "amplitude_papeis", "{:.2f}"),
           ("pressão na posse deles", "pressao_deles", "{:.0%}")]
    md += ["## O time sem a bola e o formato", "", "| time | " + " | ".join(c[0] for c in col) + " |",
           "|---|" + "---|" * len(col)]
    md += [f"| `{n}` | " + " | ".join(fmt.format(media(n, k)) for _, k, fmt in col) + " |" for n in nomes] + [""]
    grupos = [("direções", ACOES[1:9]), ("parado", ["parado"]), ("passe curto", ["passe_curto"]),
              ("passe longo", ["passe_longo"]), ("passe alto", ["passe_alto"]), ("chute", ["chute"]),
              ("sprint", ["sprint"]), ("drible", ["drible"]), ("carrinho", ["carrinho"]),
              ("soltar (dir/sprint/drible)", ["solta_dir", "solta_sprint", "solta_drible"])]
    md += ["## As ações (fração de todas as decisões)", "", "| time | " + " | ".join(g for g, _ in grupos) + " |",
           "|---|" + "---|" * len(grupos)]
    md += [f"| `{n}` | " + " | ".join(f"{sum(media(n, 'acao_' + a) for a in g):.1%}" for _, g in grupos) + " |"
           for n in nomes] + [""]
    refs = list(REFERENCIAS)
    md += ["## Estilo: ações iguais às de cada referência no mesmo estado", "",
           "| time | " + " | ".join(refs) + " |", "|---|" + "---|" * len(refs)]
    md += [f"| `{n}` | " + " | ".join(f"{media(n, 'estilo_' + r):.0%}" for r in refs) + " |" for n in nomes] + [""]
    md += ["(Times de 1 jogador não têm a medida de estilo: as referências jogam com 4.)", ""]
    open(os.path.join(saida, "perfil.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--saida", required=True)
    p.add_argument("--partidas", type=int, default=32)
    p.add_argument("--seed", type=int, default=5151)
    p.add_argument("--processos", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--so-resumo", action="store_true")
    p.add_argument("--time", action="append", default=[], metavar="NOME[=CKPT[=DESCRIÇÃO]]",
                   help="só estes times; um nome da lista padrão dispensa o caminho")
    a = p.parse_args()
    os.chdir(RAIZ)
    lista = TIMES
    if a.time:
        padrao = {n: (n, ck, d) for n, ck, d in TIMES}
        lista = []
        for t in a.time:
            partes = t.split("=", 2)
            if len(partes) == 1:
                if partes[0] not in padrao:
                    raise SystemExit(f"--time {partes[0]}: não está na lista padrão; passe NOME=CKPT")
                lista.append(padrao[partes[0]])
            else:
                lista.append((partes[0], partes[1], partes[2] if len(partes) > 2 else ""))
    times = [t for t in lista if os.path.exists(t[1])]
    for n, ck, _ in lista:
        if not os.path.exists(ck):
            print(f"[perfil] fora: {n} ({ck} não existe)", flush=True)
    pasta = os.path.join(a.saida, "tarefas")
    os.makedirs(pasta, exist_ok=True)
    todas = [(n, ck, adv, a.seed, a.partidas, a.threads, os.path.join(pasta, f"{n}__{adv}.json"))
             for n, ck, _ in times for adv in PAINEL]
    pend = [t for t in todas if not os.path.exists(t[-1])]
    if not a.so_resumo and pend:
        print(f"[perfil] {len(times)} times x {len(PAINEL)} adversários: {len(pend)} tarefas pendentes", flush=True)
        t0 = time.time()
        with mp.get_context("spawn").Pool(a.processos) as pool:
            for _ in pool.imap_unordered(_tarefa, pend):
                pass
        print(f"[perfil] {len(pend)} tarefas em {(time.time() - t0) / 60:.1f} min", flush=True)
    resumo(a.saida, times)


if __name__ == "__main__":
    main()
