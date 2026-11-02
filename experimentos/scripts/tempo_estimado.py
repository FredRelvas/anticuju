"""Quanto tempo leva treinar? Lê os CSVs de um run do treino.ppo e responde em passos e em horas.

    python experimentos/scripts/tempo_estimado.py runs/cpu_A_ppo_zero runs/cpu_B_ppo_bc \
        --sps-4090 10000 22700 --sps-grf 260

Para cada run:
- vazão medida (passos de ambiente por segundo de computação, `perf_counter` — exclui sono do Mac);
- custo da avaliação periódica;
- primeiro ponto da avaliação (det. ou estoc.) em que o saldo contra a IA passou de cada marco
  (−1, −0,5, 0, +0,5, +1), em passos e em minutos de computação no M4;
- a mesma quantidade de passos convertida para a 4090 (faixa: vazão estimada do nosso treino e
  vazão crua do cuju) e para o GRF original (um processo).
"""
import argparse
import csv
import json
import os

MARCOS = [-1.0, -0.5, 0.0, 0.5, 1.0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--sps-4090", nargs=2, type=float, default=[10000, 22700],
                   help="faixa de passos/s na 4090: nosso treino estimado e o cuju cru (autor)")
    p.add_argument("--sps-grf", type=float, default=260, help="GRF original, 1 processo, 4 agentes")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    saida = {}
    for run in a.runs:
        prog = list(csv.DictReader(open(os.path.join(run, "progresso.csv"), encoding="utf-8")))
        aval = list(csv.DictReader(open(os.path.join(run, "avaliacao.csv"), encoding="utf-8")))
        resumo = json.load(open(os.path.join(run, "resumo.json"), encoding="utf-8")) if os.path.exists(os.path.join(run, "resumo.json")) else {}
        passos = int(prog[-1]["passos"])
        minutos = float(prog[-1]["minutos"])
        sps = passos / (minutos * 60)
        r = dict(passos=passos, minutos_computacao=minutos, sps_medio=sps,
                 minutos_avaliacao=resumo.get("minutos_avaliacao"), marcos={})
        for m in MARCOS:
            hit = next((l for l in aval if max(float(l["det_saldo"]), float(l["est_saldo"])) >= m), None)
            if hit:
                ps = int(hit["passos"])
                r["marcos"][m] = dict(passos_M=ps / 1e6, minutos_M4=float(hit["minutos"]),
                                      horas_4090=[ps / s / 3600 for s in a.sps_4090],
                                      horas_grf_1proc=ps / a.sps_grf / 3600)
        melhor = max(aval, key=lambda l: max(float(l["det_saldo"]), float(l["est_saldo"])))
        r["melhor"] = dict(passos_M=int(melhor["passos"]) / 1e6, det=float(melhor["det_saldo"]),
                           est=float(melhor["est_saldo"]))
        r["final"] = dict(det=float(aval[-1]["det_saldo"]), est=float(aval[-1]["est_saldo"]),
                          gols_pro=float(aval[-1]["det_gols_pro"]), gols_contra=float(aval[-1]["det_gols_contra"]))
        saida[os.path.basename(run.rstrip("/"))] = r
        print(f"\n== {run}: {passos / 1e6:.1f}M passos em {minutos:.1f} min de computação "
              f"({sps:.0f} passos/s); avaliação: {r['minutos_avaliacao'] or 0:.1f} min")
        print(f"   melhor saldo {max(r['melhor']['det'], r['melhor']['est']):+.2f} em {r['melhor']['passos_M']:.1f}M; "
              f"final det {r['final']['det']:+.2f} ({r['final']['gols_pro']:.2f}-{r['final']['gols_contra']:.2f})")
        for m, v in r["marcos"].items():
            print(f"   saldo >= {m:+.1f}: {v['passos_M']:.1f}M passos = {v['minutos_M4']:.0f} min no M4 | "
                  f"4090 {v['horas_4090'][1] * 60:.0f}-{v['horas_4090'][0] * 60:.0f} min | GRF 1 proc {v['horas_grf_1proc']:.1f} h")
    if a.json:
        json.dump(saida, open(a.json, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
