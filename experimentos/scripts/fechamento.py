"""Fechamento de um job do LAB150: a última linha de toda fila (12/11, pedido do Fred: cada job termina com o
resultado completo e validado, sem passo no Mac e sem montar as linhas de avaliação à mão a cada rodada).

Descobre sozinho o que avaliar:
- o CAMPEÃO é o checkpoint de onde o my_team/ foi exportado (a 1ª linha do my_team/agent.py);
- os RUNS NOVOS são os terminados (com resumo.json e final.pt) em runs/ e nas pastas de outras contas (--contas,
  por exemplo a do Daniel), que ainda não passaram por um fechamento (registro em runs/fechamento/avaliados.json);
- um run é EXPLOITER quando treinou só contra redes fixas (frac_selfplay 1 e pool_p_fixos 1, sem GRF MARL nem
  template); os outros são CANDIDATOS a my_team.

E faz, na CPU, em runs/fechamento/<data-hora>/:
1. o torneio no cuju (experimentos/scripts/torneio_cuju.py) entre o campeão e os candidatos, com os reservados
   (vício) e o estilo, e o veredito do portão contra o campeão (torneio/portao.md);
2. a exportação conferida (treino/exportar.py: o agent.py contra a rede no probe) de cada candidato que PASSA, em
   teams/<nome>;
3. o confronto de cada exploiter contra o campeão (2 x --partidas-exploiter, os dois lados): ACHOU BURACO se o IC 95%
   ficar acima de zero;
4. um LEIA.md com tudo, também impresso no log do job.
No Mac fica só o arena.check de quem virar my_team.

    python experimentos/scripts/fechamento.py --contas /home/<outra conta>/anticuju/runs
    python experimentos/scripts/fechamento.py --so-marcar      # marca o que já existe como avaliado, sem avaliar
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import yaml

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, RAIZ)
RESERVADOS = {"liga_s1": "relatorio/dados/b3_selfplay/campeao_liga_s1.pt",
              "1para4_s3": "relatorio/dados/b2b_imitacao/campeao_1para4_s3.pt",
              "v2_s1": "relatorio/dados/b2_imitacao/campeao_v2_s1.pt"}
REGISTRO = "runs/fechamento/avaliados.json"


def campeao():
    linha = open(os.path.join(RAIZ, "my_team", "agent.py"), encoding="utf-8").readline()
    m = re.search(r"exportado de (\S+?\.pt)", linha)
    if not m or not os.path.exists(m.group(1)):
        raise SystemExit(f"não achei o checkpoint do my_team na 1ª linha do my_team/agent.py: {linha.strip()}")
    return m.group(1)


def runs_terminados(raizes):
    """{caminho do run: config} dos runs com resumo.json e final.pt (só treinos de verdade: 10M passos ou mais)."""
    out = {}
    for r in raizes:
        for resumo in glob.glob(os.path.join(r, "*", "*", "resumo.json")):
            pasta = os.path.dirname(resumo)
            if not os.path.exists(os.path.join(pasta, "final.pt")):
                continue
            try:
                if json.load(open(resumo)).get("passos", 0) < 10_000_000:
                    continue
                cfg = yaml.safe_load(open(os.path.join(pasta, "config.yml"), encoding="utf-8")) or {}
            except (OSError, ValueError, yaml.YAMLError):
                continue
            out[os.path.abspath(pasta)] = cfg
    return out


def sha(arq):
    return hashlib.sha256(open(arq, "rb").read()).hexdigest()


def eh_exploiter(cfg):
    return (float(cfg.get("frac_selfplay", 0)) >= 1.0 and float(cfg.get("pool_p_fixos", 0)) >= 1.0
            and not float(cfg.get("frac_grf", 0)) and not float(cfg.get("frac_template", 0)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--contas", nargs="*", default=[], help="pastas runs/ de outras contas do lab (só leitura)")
    p.add_argument("--desde-horas", type=float, default=24.0,
                   help="sem registro anterior: só runs terminados nas últimas N horas")
    p.add_argument("--so-marcar", action="store_true", help="marca os runs terminados como avaliados e sai")
    p.add_argument("--processos", type=int, default=6)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--partidas", type=int, default=32)
    p.add_argument("--partidas-exploiter", type=int, default=128)
    a = p.parse_args()
    os.chdir(RAIZ)
    os.makedirs("runs/fechamento", exist_ok=True)
    reg = json.load(open(REGISTRO)) if os.path.exists(REGISTRO) else {}
    todos = runs_terminados(["runs"] + a.contas)
    if a.so_marcar:
        reg.update({k: time.strftime("%F %T") for k in todos})
        json.dump(reg, open(REGISTRO, "w"), indent=1)
        print(f"[fechamento] {len(todos)} runs marcados como avaliados")
        return
    limite = time.time() - a.desde_horas * 3600
    novos = {k: c for k, c in todos.items() if k not in reg
             and (reg or os.path.getmtime(os.path.join(k, "resumo.json")) >= limite)}
    ck_campeao = campeao()
    h = sha(ck_campeao)            # o run que virou o my_team não é candidato contra ele mesmo
    novos = {k: c for k, c in novos.items() if sha(os.path.join(k, "final.pt")) != h}
    pasta = os.path.join("runs/fechamento", time.strftime("%Y%m%d_%H%M"))
    os.makedirs(pasta, exist_ok=True)
    nomes, cands, exps = {}, {}, {}
    for k, cfg in sorted(novos.items()):
        nome = os.path.basename(k)
        nome = nome if nome not in nomes.values() else f"{os.path.basename(os.path.dirname(k))}_{nome}"
        nomes[k] = nome
        (exps if eh_exploiter(cfg) else cands)[nome] = os.path.join(k, "final.pt")
    leia = [f"# Fechamento {time.strftime('%d/%m %H:%M')}", "", f"- campeão (my_team): `{ck_campeao}`",
            f"- candidatos: {', '.join(cands) or 'nenhum'}", f"- exploiters: {', '.join(exps) or 'nenhum'}", ""]
    print("\n".join(leia), flush=True)

    if cands:
        cmd = [sys.executable, "experimentos/scripts/torneio_cuju.py", "--saida", os.path.join(pasta, "torneio"),
               "--processos", str(a.processos), "--threads", str(a.threads), "--seeds", str(a.seeds),
               "--partidas", str(a.partidas), "--campeao", "campeao", "--candidato", f"campeao={ck_campeao}"]
        cmd += [x for n, ck in cands.items() for x in ("--candidato", f"{n}={ck}")]
        cmd += [x for n, ck in RESERVADOS.items() for x in ("--reservado", f"{n}={ck}")]
        subprocess.run(cmd, check=False)
        arq = os.path.join(pasta, "torneio", "portao.md")
        portao = open(arq, encoding="utf-8").read() if os.path.exists(arq) else "(o torneio não gravou o portão)"
        leia += ["## Candidatos: portão contra o campeão", "", portao, ""]
        for n in cands:
            if re.search(rf"### `{re.escape(n)}`: PASSA", portao):
                r = subprocess.run([sys.executable, "-m", "treino.exportar", cands[n], "--saida", f"teams/{n}"],
                                   capture_output=True, text=True)
                leia.append(f"- `{n}` PASSA: exportado em `teams/{n}` ({(r.stdout.strip().splitlines() or ['?'])[-1]})")
        leia.append("")

    if exps:
        from treino.avaliacao import confronto
        from treino.rede import carrega
        import torch
        torch.set_num_threads(a.processos * a.threads)
        m_c = carrega(ck_campeao).eval()
        leia += ["## Exploiters contra o campeão", "",
                 f"Confronto direto, {2 * a.partidas_exploiter} partidas (os dois lados), como no torneio "
                 "(determinísticos, anticongelamento do agent.py).", "",
                 "| exploiter | alvo no treino | saldo contra o campeão | V-E-D | veredito |", "|---|---|---|---|---|"]
        for n, ck in exps.items():
            cfg = novos[os.path.dirname(os.path.abspath(ck))]
            alvo = ", ".join(os.path.basename(os.path.dirname(x)) + "/" + os.path.basename(x)
                             for x in cfg.get("pool_fixos") or [])
            c = confronto(carrega(ck).eval(), m_c, partidas=a.partidas_exploiter, seed=4321,
                          threads=a.processos * a.threads, parado_max=30, parado_modo="template")
            json.dump(dict(exploiter=n, ckpt=ck, campeao=ck_campeao, **{k: v for k, v in c.items()
                                                                        if not isinstance(v, dict)}),
                      open(os.path.join(pasta, f"exploiter_{n}.json"), "w"), indent=1)
            ver = ("ACHOU BURACO" if c["ic_lo"] > 0 else "empata" if c["ic_hi"] >= 0 else "não acha buraco")
            leia.append(f"| `{n}` | {alvo} | {c['saldo']:+.2f} [{c['ic_lo']:+.2f}, {c['ic_hi']:+.2f}] | "
                        f"{c['vitorias']}-{c['empates']}-{c['derrotas']} | {ver} |")
            print(leia[-1], flush=True)
        leia.append("")

    open(os.path.join(pasta, "LEIA.md"), "w", encoding="utf-8").write("\n".join(leia) + "\n")
    reg.update({k: time.strftime("%F %T") for k in novos})
    json.dump(reg, open(REGISTRO, "w"), indent=1)
    print("\n".join(leia), flush=True)
    print(f"[fechamento] tudo em {pasta}/LEIA.md", flush=True)


if __name__ == "__main__":
    main()
