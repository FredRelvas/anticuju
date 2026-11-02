"""Recebe um pacote de `baterias.empacotar` (resultados de outra máquina) para dentro de runs/.

    python -m baterias.receber resultados/b2_imitacao__pc-amigo__20261105-2210.tar.gz
    python -m baterias.receber <arquivo> --sem-wandb      # só extrai, não sobe as curvas

1. Extrai em runs/<bateria>/. Um run que já existe aqui NÃO é sobrescrito (duas máquinas rodando o
   mesmo run de uma bateria é erro de divisão do trabalho: use `--somente` no lançador).
2. Sobe as curvas offline do W&B de cada run novo (`wandb sync`) para o projeto do grupo, com a chave
   do `.env` desta máquina.
3. Lista o que chegou (GPU de cada run, pelo meta.json) e lembra o próximo passo: `baterias.resumir`.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from treino.meta import carrega_env  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arquivo")
    p.add_argument("--sem-wandb", action="store_true", help="não roda o wandb sync")
    p.add_argument("--destino", default="runs")
    a = p.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(a.arquivo) as tar:
            for m in tar.getmembers():   # só caminhos dentro de runs/<bateria>/
                if m.name.startswith("/") or ".." in m.name.split("/") or not m.name.startswith("runs/"):
                    raise SystemExit(f"pacote com caminho inesperado: {m.name}")
                if m.issym() or m.islnk():
                    raise SystemExit(f"pacote com link: {m.name}")
            tar.extractall(tmp, filter="data")
        baterias = os.listdir(os.path.join(tmp, "runs"))
        novos = []
        for bat in baterias:
            for run in sorted(os.listdir(os.path.join(tmp, "runs", bat))):
                origem = os.path.join(tmp, "runs", bat, run)
                destino = os.path.join(a.destino, bat, run)
                if run == "logs":
                    os.makedirs(destino, exist_ok=True)
                    for f in os.listdir(origem):
                        if not os.path.exists(os.path.join(destino, f)):
                            shutil.copy2(os.path.join(origem, f), destino)
                    continue
                if not os.path.isdir(origem):
                    continue
                if os.path.exists(destino):
                    aqui_ok = os.path.exists(os.path.join(destino, "resumo.json"))
                    chegou_ok = os.path.exists(os.path.join(origem, "resumo.json"))
                    if aqui_ok or not chegou_ok:
                        print(f"[pulado] {bat}/{run}: já existe em {a.destino}/ (não sobrescrevo)")
                        continue
                    print(f"[trocado] {bat}/{run}: o daqui estava incompleto e chegou terminado")
                    shutil.rmtree(destino)
                os.makedirs(os.path.dirname(destino), exist_ok=True)
                shutil.move(origem, destino)
                novos.append(destino)

    for d in novos:
        meta = os.path.join(d, "meta.json")
        gpu = json.load(open(meta, encoding="utf-8")).get("gpus") if os.path.exists(meta) else None
        fim = "terminado" if os.path.exists(os.path.join(d, "resumo.json")) else "INCOMPLETO"
        print(f"[novo] {d}  ({fim}; gpu: {gpu})")

    offline = sorted(glob.glob(os.path.join(a.destino, "*", "*", "wandb", "offline-run-*")))
    offline = [o for o in offline if any(o.startswith(d + os.sep) for d in novos)]
    if offline and not a.sem_wandb:
        carrega_env()
        if not os.environ.get("WANDB_API_KEY"):
            print("sem WANDB_API_KEY no .env: curvas não sincronizadas (rode de novo depois de configurar o .env)")
        else:
            ent = os.environ.get("WANDB_ENTITY", "fredrelvas-ceia")
            proj = os.environ.get("WANDB_PROJECT", "gfootball-projeto")
            for o in offline:
                r = subprocess.run([sys.executable, "-m", "wandb", "sync", "--entity", ent, "--project", proj, o],
                                   capture_output=True, text=True)
                print(f"[wandb] {'ok' if r.returncode == 0 else 'ERRO'} {o}")
    elif offline:
        print(f"{len(offline)} run(s) com curvas offline do W&B, não sincronizadas (--sem-wandb)")

    for bat in sorted({os.path.basename(os.path.dirname(d)) for d in novos}):
        print(f"próximo: python -m baterias.resumir {a.destino}/{bat} --diario")


if __name__ == "__main__":
    main()
