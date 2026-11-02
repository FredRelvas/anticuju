"""Junta os resultados de uma bateria numa tabela (markdown + CSV) para comparar hipóteses.

    python -m baterias.resumir runs/b1_ppo                      # imprime a tabela
    python -m baterias.resumir runs/b1_ppo --md relatorio/b1_ppo.md
    python -m baterias.resumir runs/b1_ppo --diario             # + rascunho de entrada no DIARIO.md

Por run (seeds do mesmo run, sufixo _s<n>, viram média ± desvio):
  hipótese (de hipotese.json, gravado pelo lançador), passos, minutos de computação, passos/s;
  da avaliação periódica (cuju, partidas com seeds fixas): saldo contra a IA no FIM e no MELHOR ponto
  (e em que passo), saldo contra o template no fim, e comportamento no fim — posse de cada time,
  disputa física (um de cada time a < 2 m da bola), quanto pressionamos a posse deles, trocas de posse,
  tempo com a bola parada nos pés do adversário (o "impasse"), território, chutes e passes.

ATENÇÃO ao ler "melhor": é o máximo de várias avaliações ruidosas, e escolher o máximo infla o número
(viés de seleção — DIARIO, 01/11). Compare runs pelo FIM e confirme finalistas com partidas novas.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import shutil
import re
import statistics as st

COLS = [
    ("passos", "passos (M)", lambda v: v / 1e6),
    ("minutos_treino", "min", None),
    ("sps_medio", "passos/s", None),
    ("saldo_fim", "saldo×IA fim", None),
    ("saldo_melhor", "saldo×IA melhor", None),
    ("passos_melhor_M", "melhor em (M)", None),
    ("tpl_saldo_fim", "saldo×template fim", None),
    ("posse_fim", "posse nossa", None),
    ("posse_deles_fim", "posse deles", None),
    ("disputa_fim", "disputa", None),
    ("pressao_deles_fim", "pressionamos", None),
    ("trocas_fim", "trocas de posse", None),
    ("parada_deles_fim", "bola parada c/ eles", None),
    ("territorio_fim", "território", None),
    ("chutes_fim", "chutes/partida", None),
    ("passes_fim", "passes/partida", None),
    ("passes_certos_fim", "passes certos", None),
    ("enxame_fim", "enxame", None),
    ("amplitude_papeis_fim", "amplitude papéis", None),
]


def le_run(pasta):
    r = {"nome": os.path.basename(pasta)}
    h = os.path.join(pasta, "hipotese.json")
    if os.path.exists(h):
        hj = json.load(open(h, encoding="utf-8"))
        r["hipotese"], r["yml"] = hj.get("hipotese", ""), hj.get("yml")
    if os.path.exists(os.path.join(pasta, "resumo.json")):
        dados = json.load(open(os.path.join(pasta, "resumo.json"), encoding="utf-8"))
        if isinstance(dados, dict):          # treino.ppo; sondas/imitação gravam outras formas
            r.update({k: v for k, v in dados.items() if not isinstance(v, (dict, list))})
    av = os.path.join(pasta, "avaliacao.csv")
    if os.path.exists(av):
        linhas = list(csv.DictReader(open(av, encoding="utf-8")))
        if linhas:
            f = lambda l, k: float(l[k]) if l.get(k) not in (None, "", "nan") else float("nan")
            sal = [max(f(l, "det_saldo"), f(l, "est_saldo")) for l in linhas]
            i = max(range(len(sal)), key=lambda k: sal[k])
            fim = linhas[-1]
            r.update(saldo_fim=sal[-1], saldo_melhor=sal[i], passos_melhor_M=int(linhas[i]["passos"]) / 1e6)
            for chave, col in (("tpl_saldo_fim", "tpl_saldo"), ("posse_fim", "det_posse_nossa"),
                               ("posse_deles_fim", "det_posse_deles"), ("disputa_fim", "det_disputa"),
                               ("pressao_deles_fim", "det_pressao_deles"), ("trocas_fim", "det_trocas_posse"),
                               ("parada_deles_fim", "det_parada_deles"), ("territorio_fim", "det_territorio"),
                               ("chutes_fim", "det_chutes"),
                               ("passes_fim", "det_passes"),            # runs antigos: pedidos de passe
                               ("passes_fim", "det_passes_tentados"),   # desde 02/11: passes que saíram do pé
                               ("passes_certos_fim", "det_passes_certos"), ("enxame_fim", "det_enxame"),
                               ("amplitude_papeis_fim", "det_amplitude_papeis")):
                if col in fim:
                    r[chave] = f(fim, col)
    return r


def fmt(v):
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def agrega(rs):
    lin = {"seeds": len(rs), "hipotese": next((x.get("hipotese") for x in rs if x.get("hipotese")), "")}
    for c, _, conv in COLS:
        v = [x[c] for x in rs if c in x and x[c] == x[c]]
        if conv:
            v = [conv(x) for x in v]
        if not v:
            lin[c] = ""
        elif len(v) == 1:
            lin[c] = fmt(v[0])
        else:
            lin[c] = f"{st.mean(v):.3g} ± {st.stdev(v):.2g}"
    return lin


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pasta")
    p.add_argument("--md", default=None)
    p.add_argument("--diario", action="store_true", help="acrescenta um rascunho de entrada ao experimentos/DIARIO.md")
    a = p.parse_args()
    runs = [le_run(os.path.join(a.pasta, d)) for d in sorted(os.listdir(a.pasta))
            if os.path.isdir(os.path.join(a.pasta, d)) and d != "logs"]
    grupos = {}
    for r in runs:
        grupos.setdefault(re.sub(r"_s\d+$", "", r["nome"]), []).append(r)
    linhas = [{"run": g, **agrega(rs)} for g, rs in grupos.items()]
    cab = ["run", "seeds"] + [c for c, _, _ in COLS]
    nomes = ["run", "seeds"] + [n for _, n, _ in COLS]
    md = "| " + " | ".join(nomes) + " |\n|" + "---|" * len(nomes) + "\n"
    md += "\n".join("| " + " | ".join(str(l.get(c, "")) for c in cab) + " |" for l in linhas) + "\n"
    hip = "\n".join(f"- **{l['run']}**: {l['hipotese']}" for l in linhas if l.get("hipotese"))
    texto = md + ("\n**Hipóteses:**\n\n" + hip + "\n" if hip else "")
    print(texto)
    with open(os.path.join(a.pasta, "resumo_bateria.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run", "seeds", "hipotese"] + [c for c, _, _ in COLS])
        w.writeheader(); w.writerows(linhas)
    if a.md:
        os.makedirs(os.path.dirname(a.md) or ".", exist_ok=True)
        open(a.md, "w", encoding="utf-8").write(texto)
    if a.diario:
        # O diário fica curto: a tabela completa vai para relatorio/dados/<bateria>/ (versionada) e a
        # entrada só aponta para ela, com os números que decidem e a decisão (DIARIO, 02/11).
        from baterias.diario import registra
        bateria = os.path.basename(os.path.normpath(a.pasta))
        destino = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "relatorio", "dados", bateria)
        os.makedirs(destino, exist_ok=True)
        open(os.path.join(destino, "resumo.md"), "w", encoding="utf-8").write(texto)
        shutil.copy(os.path.join(a.pasta, "resumo_bateria.csv"), destino)
        yml = next((r["yml"] for r in runs if r.get("yml")), f"baterias/{bateria}.yml")   # com --rotulo, a pasta muda
        corpo = (f"**O que foi rodado.** `{yml}`, {len(runs)} runs em `runs/{bateria}/` (config, "
                 f"`meta.json` com o commit, `hipotese.json`, CSVs). Tabela completa: "
                 f"`relatorio/dados/{bateria}/resumo.md`.\n\n"
                 f"**O que os números mostraram.** (A PREENCHER: 2–3 frases com os números que decidem.)\n\n"
                 f"**Decisão.** (A PREENCHER: quem passa para a próxima etapa e por quê; o que foi descartado.)")
        registra(f"resultados da bateria `{bateria}`", corpo, "(A PREENCHER)")
        print(f"tabela em relatorio/dados/{bateria}/ e rascunho no experimentos/DIARIO.md — complete números e decisão.")


if __name__ == "__main__":
    main()
