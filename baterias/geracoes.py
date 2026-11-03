"""Ciclo de gerações: treinar a partir do campeão -> portão de promoção -> novo campeão -> repetir.

    python -m baterias.geracoes baterias/geracoes.yml --gpus 0 1 --por-gpu 2
    python -m baterias.geracoes baterias/geracoes.yml --so-portao      # refaz só a avaliação da geração atual

Por que existe (DIARIO, 01/11):
- Self-play sozinho anda em círculos: o agente aprende a vencer a versão mais recente de si mesmo e
  esquece como vencer as antigas. Aqui um candidato só vira campeão se VENCER o campeão atual (IC 95%
  acima de zero), NÃO PERDER para nenhum campeão anterior e NÃO PIORAR contra o template e a IA além
  de uma tolerância — progresso monotônico no que importa.
- O enunciado cobra "o que determinou a passagem de uma fase para a seguinte" e o agente final
  "contra versões anteriores dele mesmo": cada geração é uma fase com critério explícito e números.

Uma geração g:
  1. candidatos: runs de treino.ppo (via baterias.lancar, retomáveis) a partir do campeão atual, com os
     campeões anteriores + especialistas no pool de adversários (pool_fixos) e avaliação periódica
     contra o campeão atual;
  2. portão, no cuju (mesmo jogo do torneio, bit a bit; roda na GPU sem Docker): cada candidato
     (checkpoint `final`, para não inflar com viés de seleção) joga 2 x `partidas` contra o campeão
     atual e contra cada anterior (trocando de lado) e `partidas` contra o template e a IA;
  3. promove o candidato aprovado com maior saldo contra o campeão atual (ou nenhum);
  4. registra: runs/geracoes/<nome>/estado.json, historico.csv, RELATORIO.md (e o DIARIO, com --diario).
Para quando atinge `max_geracoes` ou fica `parar_apos_sem_promocao` gerações seguidas sem promover.
A arena (GRF original) entra nos marcos, no Mac: bash baterias/avaliar_arena.sh com os campeões.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime
import json
import os
import shutil
import subprocess
import sys
import time

import torch
import yaml

from treino.avaliacao import avaliar, confronto
from treino.rede import carrega


def _agentes(ckpt: str) -> int:
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    return int((d.get("cfg") or {}).get("agentes", 4))


def _dev(pedido: str) -> str:
    if pedido == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return pedido


class Ciclo:
    def __init__(self, cfg: dict, raiz_runs: str = "runs"):
        self.cfg = cfg
        self.nome = cfg.get("nome", "liga")
        self.pasta = os.path.join(raiz_runs, "geracoes", self.nome)
        self.pasta_campeoes = os.path.join(self.pasta, "campeoes")
        os.makedirs(self.pasta_campeoes, exist_ok=True)
        self.caminho_estado = os.path.join(self.pasta, "estado.json")
        self.estado = self._carrega_estado()

    # ------------------------------------------------------------------ estado
    def _carrega_estado(self) -> dict:
        if os.path.exists(self.caminho_estado):
            return json.load(open(self.caminho_estado, encoding="utf-8"))
        ini = self.cfg["campeao_inicial"]
        if not os.path.exists(ini):
            raise SystemExit(f"campeão inicial não existe: {ini}")
        destino = os.path.join(self.pasta_campeoes, "g000.pt")
        shutil.copy(ini, destino)
        est = {"geracao": 1, "sem_promocao": 0, "agentes": _agentes(ini),
               "campeoes": [{"geracao": 0, "ckpt": destino, "origem": ini,
                             "promovido_em": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}],
               "historico": []}
        self._grava(est)
        return est

    def _grava(self, est=None):
        est = est or self.estado
        tmp = self.caminho_estado + ".tmp"
        json.dump(est, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        os.replace(tmp, self.caminho_estado)

    @property
    def campeao(self) -> dict:
        return self.estado["campeoes"][-1]

    # ------------------------------------------------------------------ 1. treino dos candidatos
    def bateria_da_geracao(self, g: int) -> tuple[str, dict]:
        t = self.cfg["treino"]
        anteriores = [c["ckpt"] for c in self.estado["campeoes"]]
        pool = anteriores + list(self.cfg.get("especialistas") or [])
        nome_bat = f"geracoes/{self.nome}/g{g:03d}"
        runs = []
        for cand in t["candidatos"]:
            s = dict(cand.get("set") or {})
            s.setdefault("init", self.campeao["ckpt"])
            s.setdefault("agentes", self.estado["agentes"])    # o portão usa os jogadores do campeão
            if s.get("frac_selfplay", 0) > 0:
                s.setdefault("pool_fixos", list(pool))       # cópia: sem âncoras no YAML gerado
            s.setdefault("avaliar_contra", [self.campeao["ckpt"]])
            runs.append({"nome": f"g{g:03d}_{cand['nome']}",
                         "hipotese": (f"Geração {g}: candidato '{cand['nome']}' a partir do campeão "
                                      f"g{self.campeao['geracao']:03d}; pool com {len(pool)} redes fixas "
                                      f"(campeões anteriores + especialistas). {cand.get('hipotese', '')}").strip(),
                         "set": s})
        bat = {"bateria": nome_bat, "descricao": f"Ciclo de gerações '{self.nome}', geração {g}.",
               "base": t.get("base"), "runs": runs}
        caminho = os.path.join("runs", nome_bat, "bateria.yml")
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        yaml.safe_dump(bat, open(caminho, "w", encoding="utf-8"), sort_keys=False, allow_unicode=True)
        return caminho, bat

    def treina(self, g: int, gpus, por_gpu: int, cpu_paralelos: int):
        caminho, _ = self.bateria_da_geracao(g)
        cmd = [sys.executable, "-m", "baterias.lancar", caminho, "--gpus", *gpus, "--por-gpu", str(por_gpu),
               "--cpu-paralelos", str(cpu_paralelos)]
        print(f"[geracoes] geração {g}: treinando candidatos -> {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)

    # ------------------------------------------------------------------ 2. portão
    def portao(self, g: int) -> dict:
        p = self.cfg["promocao"]
        dev = _dev(self.cfg.get("device", "cpu"))   # lote pequeno: na GPU cada passo custa ~0,1 s (DIARIO, 02/11)
        A = self.estado["agentes"]
        n = int(p.get("partidas", 64))
        seed = int(p.get("seed", 4321))
        pm = int(p.get("parado_max", 30))    # anticongelamento, como na submissão exportada (DIARIO, 03/11)
        ck_nome = self.cfg["treino"].get("checkpoint", "final") + ".pt"
        _, bat = self.bateria_da_geracao(g)
        campeao = carrega(self.campeao["ckpt"]).to(dev).eval()
        anteriores = [(c["geracao"], carrega(c["ckpt"]).to(dev).eval()) for c in self.estado["campeoes"][:-1]]
        # referência: o campeão atual contra o template e a IA, nas mesmas seeds
        ref_tpl = avaliar(campeao, n, A, seed, True, "template", parado_max=pm)["saldo"]
        ref_ia = avaliar(campeao, n, A, seed, True, None, parado_max=pm)["saldo"]
        resultados = []
        for r in bat["runs"]:
            ck = os.path.join("runs", bat["bateria"], r["nome"], ck_nome)
            if not os.path.exists(ck):
                print(f"[geracoes] {r['nome']}: sem {ck_nome} (treino falhou?) — fora do portão", flush=True)
                continue
            t0 = time.perf_counter()
            cand = carrega(ck).to(dev).eval()
            vs_camp = confronto(cand, campeao, n, seed, A, parado_max=pm)
            vs_ant = {f"g{gg:03d}": confronto(cand, m, n, seed, A, parado_max=pm) for gg, m in anteriores}
            tpl = avaliar(cand, n, A, seed, True, "template", parado_max=pm)
            ia = avaliar(cand, n, A, seed, True, None, parado_max=pm)
            motivos = []
            if p.get("exige_vencer_campeao", True) and not vs_camp["ic_lo"] > 0:
                motivos.append(f"não venceu o campeão com IC>0 (saldo {vs_camp['saldo']:+.2f}, IC [{vs_camp['ic_lo']:+.2f}, {vs_camp['ic_hi']:+.2f}])")
            tol_ant = float(p.get("tolerancia_anteriores", 0.0))
            for k, v in vs_ant.items():
                if v["saldo"] < tol_ant:
                    motivos.append(f"perdeu para {k} ({v['saldo']:+.2f})")
            if tpl["saldo"] < ref_tpl - float(p.get("tolerancia_template", 0.25)):
                motivos.append(f"piorou contra o template ({tpl['saldo']:+.2f} x campeão {ref_tpl:+.2f})")
            if ia["saldo"] < ref_ia - float(p.get("tolerancia_ia", 0.25)):
                motivos.append(f"piorou contra a IA ({ia['saldo']:+.2f} x campeão {ref_ia:+.2f})")
            resumo_run = {}
            rj = os.path.join("runs", bat["bateria"], r["nome"], "resumo.json")
            if os.path.exists(rj):
                resumo_run = json.load(open(rj, encoding="utf-8"))
            res = dict(candidato=r["nome"], ckpt=ck, vs_campeao=vs_camp, vs_anteriores=vs_ant,
                       template=tpl["saldo"], ia=ia["saldo"], posse=ia["posse_nossa"], parada_deles=ia["parada_deles"],
                       ref_template=ref_tpl, ref_ia=ref_ia, aprovado=not motivos, motivos=motivos,
                       minutos_treino=resumo_run.get("minutos_treino"), passos=resumo_run.get("passos"),
                       segundos_portao=time.perf_counter() - t0)
            print(f"[geracoes] g{g:03d} {r['nome']}: x campeão {vs_camp['saldo']:+.2f} "
                  f"[{vs_camp['ic_lo']:+.2f}, {vs_camp['ic_hi']:+.2f}] | x template {tpl['saldo']:+.2f} "
                  f"(campeão {ref_tpl:+.2f}) | x IA {ia['saldo']:+.2f} (campeão {ref_ia:+.2f}) -> "
                  f"{'APROVADO' if not motivos else 'reprovado: ' + '; '.join(motivos)}", flush=True)
            resultados.append(res)
        return dict(geracao=g, campeao=f"g{self.campeao['geracao']:03d}", resultados=resultados)

    # ------------------------------------------------------------------ 3. promoção e registro
    def decide(self, rel: dict, diario: bool):
        g = rel["geracao"]
        aprovados = [r for r in rel["resultados"] if r["aprovado"]]
        promovido = max(aprovados, key=lambda r: r["vs_campeao"]["saldo"]) if aprovados else None
        if promovido:
            destino = os.path.join(self.pasta_campeoes, f"g{g:03d}.pt")
            shutil.copy(promovido["ckpt"], destino)
            self.estado["campeoes"].append({"geracao": g, "ckpt": destino, "origem": promovido["ckpt"],
                                            "promovido_em": datetime.datetime.now().astimezone().isoformat(timespec="seconds")})
            self.estado["sem_promocao"] = 0
        else:
            self.estado["sem_promocao"] += 1
        rel["promovido"] = promovido["candidato"] if promovido else None
        self.estado["historico"].append(rel)
        self.estado["geracao"] = g + 1
        self._grava()
        self._historico_csv()
        self._relatorio_md()
        if diario:
            self._diario(rel)
        print(f"[geracoes] geração {g}: " + (f"PROMOVIDO {promovido['candidato']} -> campeão g{g:03d}"
                                             if promovido else "nenhum candidato aprovado; campeão mantido"), flush=True)

    def _historico_csv(self):
        caminho = os.path.join(self.pasta, "historico.csv")
        campos = ["geracao", "campeao", "candidato", "saldo_x_campeao", "ic_lo", "ic_hi", "x_template",
                  "ref_template", "x_ia", "ref_ia", "posse", "parada_deles", "aprovado", "promovido",
                  "minutos_treino", "passos", "motivos"]
        with open(caminho, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=campos)
            w.writeheader()
            for h in self.estado["historico"]:
                for r in h["resultados"]:
                    w.writerow(dict(geracao=h["geracao"], campeao=h["campeao"], candidato=r["candidato"],
                                    saldo_x_campeao=r["vs_campeao"]["saldo"], ic_lo=r["vs_campeao"]["ic_lo"],
                                    ic_hi=r["vs_campeao"]["ic_hi"], x_template=r["template"],
                                    ref_template=r["ref_template"], x_ia=r["ia"], ref_ia=r["ref_ia"],
                                    posse=r["posse"], parada_deles=r["parada_deles"], aprovado=r["aprovado"],
                                    promovido=(h.get("promovido") == r["candidato"]),
                                    minutos_treino=r["minutos_treino"], passos=r["passos"],
                                    motivos="; ".join(r["motivos"])))

    def _relatorio_md(self):
        linhas = [f"# Ciclo de gerações `{self.nome}`", "",
                  f"Config: `{self.cfg.get('_arquivo', '')}`. Portão no cuju: {self.cfg['promocao'].get('partidas', 64)} "
                  f"partidas por lado em cada confronto; checkpoint `{self.cfg['treino'].get('checkpoint', 'final')}` "
                  f"dos candidatos (sem viés de seleção).", "",
                  "## Campeões", "", "| geração | checkpoint | origem | promovido em |", "|---|---|---|---|"]
        for c in self.estado["campeoes"]:
            linhas.append(f"| g{c['geracao']:03d} | `{c['ckpt']}` | `{c['origem']}` | {c['promovido_em']} |")
        linhas += ["", "## Gerações", "",
                   "| geração | candidato | x campeão (IC 95%) | x template (campeão) | x IA (campeão) | min treino | decisão |",
                   "|---|---|---|---|---|---|---|"]
        for h in self.estado["historico"]:
            for r in h["resultados"]:
                v = r["vs_campeao"]
                dec = ("**promovido**" if h.get("promovido") == r["candidato"] else
                       ("aprovado" if r["aprovado"] else "reprovado: " + "; ".join(r["motivos"])))
                mt = f"{r['minutos_treino']:.1f}" if r.get("minutos_treino") is not None else ""
                linhas.append(f"| {h['geracao']} | {r['candidato']} | {v['saldo']:+.2f} [{v['ic_lo']:+.2f}, {v['ic_hi']:+.2f}] "
                              f"| {r['template']:+.2f} ({r['ref_template']:+.2f}) | {r['ia']:+.2f} ({r['ref_ia']:+.2f}) "
                              f"| {mt} | {dec} |")
        open(os.path.join(self.pasta, "RELATORIO.md"), "w", encoding="utf-8").write("\n".join(linhas) + "\n")

    def _diario(self, rel: dict):
        from baterias.diario import registra
        dec = (f"promovido `{rel['promovido']}` → campeão g{rel['geracao']:03d}" if rel["promovido"]
               else "nenhum aprovado; campeão mantido")
        txt = [f"Gerado por `baterias/geracoes.py`; histórico completo em `runs/geracoes/{self.nome}/RELATORIO.md`.", "",
               f"**Campeão de partida:** {rel['campeao']}. **Decisão:** {dec}.", ""]
        for r in rel["resultados"]:
            v = r["vs_campeao"]
            txt.append(f"- `{r['candidato']}`: x campeão {v['saldo']:+.2f} [IC {v['ic_lo']:+.2f}, {v['ic_hi']:+.2f}], "
                       f"x template {r['template']:+.2f} (campeão {r['ref_template']:+.2f}), x IA {r['ia']:+.2f} "
                       f"(campeão {r['ref_ia']:+.2f}), posse {r['posse']:.0%}"
                       + (f"; reprovado: {'; '.join(r['motivos'])}" if r["motivos"] else "; aprovado") + ".")
        registra(f"gerações `{self.nome}`, geração {rel['geracao']}", "\n".join(txt), dec + ".")

    # ------------------------------------------------------------------ laço
    def roda(self, gpus, por_gpu, cpu_paralelos, diario, so_portao=False):
        maxg = int(self.cfg.get("max_geracoes", 10))
        paciencia = int(self.cfg.get("parar_apos_sem_promocao", 3))
        while self.estado["geracao"] <= maxg and self.estado["sem_promocao"] < paciencia:
            g = self.estado["geracao"]
            if not so_portao:
                self.treina(g, gpus, por_gpu, cpu_paralelos)
            rel = self.portao(g)
            json.dump(rel, open(os.path.join("runs", "geracoes", self.nome, f"g{g:03d}", "portao.json"), "w", encoding="utf-8"),
                      indent=1, ensure_ascii=False)
            self.decide(rel, diario)
            if so_portao:
                break
        print(f"[geracoes] fim: campeão atual g{self.campeao['geracao']:03d} ({self.campeao['ckpt']}); "
              f"relatório em {os.path.join(self.pasta, 'RELATORIO.md')}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--gpus", nargs="*", default=["0"])
    p.add_argument("--por-gpu", type=int, default=2)
    p.add_argument("--cpu-paralelos", type=int, default=1)
    p.add_argument("--diario", action="store_true", help="registra cada geração no experimentos/DIARIO.md")
    p.add_argument("--so-portao", action="store_true", help="só reavalia a geração atual (treino já feito)")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    cfg["_arquivo"] = a.config
    Ciclo(cfg).roda(a.gpus, a.por_gpu, a.cpu_paralelos, a.diario, a.so_portao)


if __name__ == "__main__":
    main()
