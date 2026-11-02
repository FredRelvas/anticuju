"""Empacota os resultados de uma bateria para mandar a quem centraliza a análise (máquina sem rsync,
ex.: o PC de um colaborador). Do outro lado: `python -m baterias.receber <arquivo>`.

    python -m baterias.empacotar runs/b2_imitacao             # leve: sem ckpt_*.pt nem retomada.pt
    python -m baterias.empacotar runs/b2_imitacao --completo  # tudo, inclusive os checkpoints periódicos

Gera `resultados/<bateria>__<máquina>__<data-hora>.tar.gz` com runs/<bateria>/ (configs, meta.json,
hipotese.json, CSVs, logs, melhor.pt, final.pt, bc.pt e as curvas offline do W&B). Os resultados NÃO
vão para o git: o arquivo é mandado por fora (Drive, WeTransfer...). Só um run terminado
(com resumo.json) vale para a análise; o pacote avisa quais ainda não terminaram.
"""
import argparse
import datetime
import os
import platform
import re
import tarfile

PESADOS = re.compile(r"^(ckpt_.*|retomada)\.pt$")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pasta", help="runs/<bateria>")
    p.add_argument("--completo", action="store_true", help="inclui ckpt_*.pt e retomada.pt")
    p.add_argument("--saida", default="resultados")
    a = p.parse_args()
    pasta = os.path.normpath(a.pasta)
    bateria = os.path.basename(pasta)
    if not os.path.isdir(pasta):
        raise SystemExit(f"{pasta} não existe")
    runs = sorted(d for d in os.listdir(pasta) if os.path.isdir(os.path.join(pasta, d)) and d != "logs")
    incompletos = [d for d in runs if not os.path.exists(os.path.join(pasta, d, "resumo.json"))]
    maquina = re.sub(r"[^A-Za-z0-9_-]", "-", platform.node().split(".")[0]) or "maquina"
    os.makedirs(a.saida, exist_ok=True)
    nome = os.path.join(a.saida, f"{bateria}__{maquina}__{datetime.datetime.now():%Y%m%d-%H%M}.tar.gz")

    def filtro(info):
        if info.issym() or info.islnk():      # ex.: wandb/latest-run; o receber recusa links
            return None
        if not a.completo and PESADOS.match(os.path.basename(info.name)):
            return None
        return info

    with tarfile.open(nome, "w:gz") as tar:
        tar.add(pasta, arcname=os.path.join("runs", bateria), filter=filtro)
    mb = os.path.getsize(nome) / 2**20
    print(f"{nome}: {len(runs)} runs, {mb:.1f} MB")
    if incompletos:
        print(f"atenção: {len(incompletos)} run(s) sem resumo.json (não terminaram): {', '.join(incompletos)}")
    print("Mande este arquivo para quem centraliza a análise; ele roda: python -m baterias.receber <arquivo>")


if __name__ == "__main__":
    main()
