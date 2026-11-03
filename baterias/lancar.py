"""Lança uma bateria de experimentos (um YAML em baterias/) distribuindo os runs pelas GPUs.

    python -m baterias.lancar baterias/b1_ppo.yml --gpus 0 1 --por-gpu 2
    python -m baterias.lancar baterias/b1_ppo.yml --dry-run          # só mostra os comandos
    python -m baterias.lancar baterias/b1_ppo.yml --somente b1_ref b1_gamma997
    python -m baterias.lancar baterias/b0_infra.yml --gpus 1 --por-gpu 1 --rotulo 5070ti   # -> runs/b0_infra_5070ti

`--gpus` usa a numeração do `nvidia-smi` (ordem do barramento PCI). `--rotulo` separa os resultados de
uma bateria que depende da máquina (a `b0_infra` mede a vazão da placa): a pasta vira
runs/<bateria>_<rotulo>, e a mesma bateria rodada em outra máquina não sobrescreve esta.

Formato do YAML:
    bateria: b1_ppo
    descricao: ...
    base: configs/cuju/gpu_base.yml      # config base dos runs de treino.ppo
    seeds: [1, 2]                        # opcional: repete cada run por seed (sufixo _s<seed>)
    runs:
      - nome: b1_ref
        hipotese: "o que este run testa"
        set: {gamma: 0.997}              # overrides da config (treino.ppo)
      - nome: b2_idm
        modulo: treino.imitacao          # outro módulo: recebe `args` + --saida runs/<bateria>/<nome>
        args: [tudo, --envs-idm, "512"]
        gpu: false                       # roda na CPU (não ocupa vaga de GPU)
      - nome: b2_bc
        depende: [b2_idm]                # só começa quando runs/<bateria>/b2_idm/resumo.json existir
        set: {init: runs/b2_imitacao/b2_idm/bc.pt}
      - nome: b3_x
        requer: [runs/campeao.pt]        # espera um ARQUIVO existir (ex.: o campeão copiado à mão)

Cada run termina com runs/<bateria>/<nome>/resumo.json; um run com resumo é pulado. Um run de PPO
interrompido no meio continua do último runs/<bateria>/<nome>/retomada.pt (salvo a cada `ckpt_cada`).
Logs em runs/<bateria>/logs/<nome>.log; estado em runs/<bateria>/status.json.

Memória: cada PROCESSO reserva, uma vez, a memória local dos kernels do cuju, que cresce com os SMs
da placa (~8,9 GiB na 4090; ~5 GiB estimados na 5070 Ti), além do lote (~0,37 MiB/ambiente). Na
4090 (24 GB), com 4.096 ambientes cabem 2 processos por GPU; com 16.384, 1. Numa placa de 16 GB, 1.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import yaml


def _env_arquivo(caminho=".env") -> dict:
    """Lê o .env sem imprimir nada (a chave do W&B nunca vai para log)."""
    out = {}
    if os.path.exists(caminho):
        for linha in open(caminho, encoding="utf-8"):
            linha = linha.strip()
            if linha and not linha.startswith("#") and "=" in linha:
                k, v = linha.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def expande(bat: dict) -> list[dict]:
    """Repete cada run de PPO por seed (sufixo _s<seed>). Módulos que não são PPO rodam uma vez.
    Um run de PPO com seed s que depende de outro run de PPO passa a depender do mesmo seed."""
    seeds = bat.get("seeds") or [None]
    eh_ppo = {r["nome"]: r.get("modulo", "treino.ppo") == "treino.ppo" for r in bat["runs"]}
    runs = []
    for r in bat["runs"]:
        for s in (seeds if eh_ppo[r["nome"]] else [None]):
            rr = dict(r)
            rr["set"] = dict(r.get("set") or {})
            rr["depende"] = list(r.get("depende", []))
            if s is not None:
                rr["nome"] = f"{r['nome']}_s{s}"
                rr["set"]["seed"] = s
                rr["depende"] = [f"{d}_s{s}" if eh_ppo.get(d) else d for d in rr["depende"]]
            runs.append(rr)
    return runs


def nucleos() -> int:
    """Núcleos que este processo pode usar (respeita o limite de uma máquina compartilhada)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:                      # macOS/Windows
        return os.cpu_count() or 1


def agentes_do_init(init: str) -> int | None:
    """Jogadores do checkpoint `init` (o cfg gravado pelo ppo.py); None se ele ainda não existe."""
    if not init or not os.path.exists(init):
        return None
    from treino.rede import agentes_do_treino
    return agentes_do_treino(init)


def comando(bat: dict, r: dict) -> list[str]:
    saida = os.path.join("runs", bat["bateria"])
    mod = r.get("modulo", "treino.ppo")
    if mod == "treino.ppo":
        cmd = [sys.executable, "-m", "treino.ppo", "--saida", saida]
        base = r.get("base", bat.get("base"))
        if base:
            cmd += ["--config", base]
        # Runs simultâneos dividem a CPU: a avaliação dos runs de GPU roda na CPU (avaliar_na_cpu) e,
        # com todos os núcleos em cada um, 8 runs numa máquina de 4 GPUs disputariam a CPU entre si e
        # com o lançamento dos kernels do treino. O YAML ou o --set podem fixar outro valor.
        divide = {"threads": bat["_threads_run"], "torch_threads": bat["_threads_run"]} if bat.get("_threads_run") else {}
        sets = {"nome": r["nome"], "retomar": True,   # run interrompido continua do retomada.pt
                "bateria": bat["bateria"], "hipotese": " ".join(str(r.get("hipotese") or "").split()) or None,
                **divide, **r["set"], **bat.get("_set_global", {})}
        # Partindo de um checkpoint (init) sem `agentes` no YAML, o run controla os mesmos jogadores
        # que o checkpoint: a config base diz 4, e um campeão de 1 jogador viraria um run de 4 sem
        # ninguém perceber (DIARIO, 03/11). Quem quiser outro número escreve `agentes` no YAML.
        if "init" in sets and "agentes" not in r["set"] and "agentes" not in bat.get("_set_global", {}):
            ag = agentes_do_init(sets["init"])
            if ag is not None:
                sets["agentes"] = ag
        cmd += ["--set"] + [f"{k}={json.dumps(v)}" for k, v in sets.items()]
        return cmd
    return [sys.executable, "-m", mod, *[str(x) for x in r.get("args", [])], "--saida", os.path.join(saida, r["nome"])]


def registra_hipotese(bat: dict, r: dict, caminho_yml: str, gpu):
    """runs/<bateria>/<nome>/hipotese.json: o que o run testa, de que bateria veio e com que
    mudanças — fica junto dos resultados mesmo que o YAML mude depois."""
    import datetime
    pasta = os.path.join("runs", bat["bateria"], r["nome"])
    os.makedirs(pasta, exist_ok=True)
    with open(os.path.join(pasta, "hipotese.json"), "w", encoding="utf-8") as f:
        json.dump({"bateria": bat["bateria"], "descricao_bateria": " ".join(str(bat.get("descricao", "")).split()),
                   "nome": r["nome"], "hipotese": " ".join(str(r.get("hipotese") or "").split()),
                   "modulo": r.get("modulo", "treino.ppo"), "base": r.get("base", bat.get("base")),
                   "set": r.get("set") or {}, "args": r.get("args") or [], "depende": r.get("depende", []),
                   "set_global": bat.get("_set_global", {}), "yml": caminho_yml, "gpu": gpu,
                   "lancado_em": datetime.datetime.now().astimezone().isoformat(timespec="seconds")},
                  f, indent=1, ensure_ascii=False)


def feito(bat, nome) -> bool:
    return os.path.exists(os.path.join("runs", bat["bateria"], nome, "resumo.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bateria")
    p.add_argument("--gpus", nargs="*", default=["0"])
    p.add_argument("--por-gpu", type=int, default=2)
    p.add_argument("--cpu-paralelos", type=int, default=1, help="runs simultâneos marcados gpu: false")
    p.add_argument("--somente", nargs="*", default=None)
    p.add_argument("--rotulo", default=None, help="sufixo da pasta: runs/<bateria>_<rotulo> (bateria que depende da máquina)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--set", nargs="*", default=[], metavar="CHAVE=VALOR",
                   help="vale para todos os runs de PPO da bateria e por cima do YAML (ex.: n_envs=2048 numa "
                        "GPU com menos memória); fica gravado no hipotese.json")
    a = p.parse_args()
    bat = yaml.safe_load(open(a.bateria, encoding="utf-8"))
    if a.rotulo:
        bat["bateria"] = f"{bat['bateria']}_{a.rotulo}"
    bat["_set_global"] = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    vagas = len(a.gpus) * a.por_gpu
    bat["_threads_run"] = max(1, nucleos() // vagas) if vagas > 1 else None   # 1 run por vez: todos os núcleos
    runs = expande(bat)
    if a.somente:
        runs = [r for r in runs if any(r["nome"] == s or r["nome"].startswith(s + "_s") for s in a.somente)]
    pasta = os.path.join("runs", bat["bateria"])
    os.makedirs(os.path.join(pasta, "logs"), exist_ok=True)
    if a.dry_run:
        for r in runs:
            print(("[feito] " if feito(bat, r["nome"]) else "") + " ".join(comando(bat, r)))
        return

    env_base = {**os.environ, **_env_arquivo()}
    placa = {g: g for g in a.gpus}      # --gpus -> CUDA_VISIBLE_DEVICES de cada run
    visiveis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if os.environ.get("SLURM_JOB_ID") and visiveis:
        # job do SLURM (LAB150): o job só enxerga as placas que recebeu, e --gpus 0 é a primeira delas
        visiveis = visiveis.split(",")
        fora = [g for g in a.gpus if not g.isdigit() or int(g) >= len(visiveis)]
        if fora:
            raise SystemExit(f"[lancar] o job do SLURM tem {len(visiveis)} GPU(s) "
                             f"(CUDA_VISIBLE_DEVICES={','.join(visiveis)}); --gpus {' '.join(fora)} não existe")
        placa = {g: visiveis[int(g)] for g in a.gpus}
        print(f"[lancar] SLURM: --gpus {' '.join(a.gpus)} -> CUDA_VISIBLE_DEVICES "
              f"{' '.join(placa[g] for g in a.gpus)}", flush=True)
    elif visiveis:
        # máquina compartilhada que já restringe as GPUs da sessão: o lançador troca essa variável
        # pelo --gpus (numeração do nvidia-smi), então confira se as placas pedidas são as suas
        print(f"[lancar] AVISO: CUDA_VISIBLE_DEVICES={visiveis} no ambiente; cada run "
              f"usa a GPU do --gpus ({' '.join(a.gpus)}), na numeração do nvidia-smi.", flush=True)
    vagas_gpu = {g: a.por_gpu for g in a.gpus}
    vagas_cpu = a.cpu_paralelos
    pendentes = [r for r in runs if not feito(bat, r["nome"])]
    rodando = {}     # nome -> (proc, gpu ou None, inicio)
    status = {r["nome"]: ("feito" if feito(bat, r["nome"]) else "pendente") for r in runs}

    def grava():
        with open(os.path.join(pasta, "status.json"), "w", encoding="utf-8") as f:
            json.dump(status, f, indent=1)

    while pendentes or rodando:
        for nome, (proc, gpu, ini) in list(rodando.items()):
            if proc.poll() is not None:
                ok = proc.returncode == 0
                status[nome] = f"{'ok' if ok else 'ERRO ' + str(proc.returncode)} ({(time.time() - ini) / 60:.0f} min)"
                print(f"[lancar] {nome}: {status[nome]}", flush=True)
                if gpu is None:
                    vagas_cpu += 1
                else:
                    vagas_gpu[gpu] += 1
                del rodando[nome]
        for r in list(pendentes):
            deps = r.get("depende", [])
            if any(status.get(d, "").startswith("ERRO") for d in deps):
                status[r["nome"]] = "pulado (dependência falhou)"
                pendentes.remove(r)
                continue
            if not all(feito(bat, d) for d in deps) or not all(os.path.exists(f) for f in r.get("requer", [])):
                continue
            usa_gpu = r.get("gpu", True)
            if usa_gpu:
                gpu = next((g for g, v in vagas_gpu.items() if v > 0), None)
                if gpu is None:
                    continue
                vagas_gpu[gpu] -= 1
            else:
                if vagas_cpu <= 0:
                    continue
                gpu = None
                vagas_cpu -= 1
            env = dict(env_base)
            env["CUDA_VISIBLE_DEVICES"] = placa[gpu] if gpu is not None else ""
            env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")   # --gpus 1 = a GPU 1 do nvidia-smi
            env.setdefault("PYTHONUTF8", "1")      # Windows: acentos nos logs/YAML/JSON (no Linux/macOS já é UTF-8)
            registra_hipotese(bat, r, a.bateria, gpu)
            log = open(os.path.join(pasta, "logs", f"{r['nome']}.log"), "w", encoding="utf-8")
            cmd = comando(bat, r)
            log.write("# " + " ".join(cmd) + "\n"); log.flush()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            rodando[r["nome"]] = (proc, gpu, time.time())
            status[r["nome"]] = f"rodando (gpu {gpu})" if gpu is not None else "rodando (cpu)"
            print(f"[lancar] {r['nome']} -> {'gpu ' + gpu if gpu is not None else 'cpu'}", flush=True)
            pendentes.remove(r)
        grava()
        prontos = [r for r in pendentes if all(feito(bat, d) for d in r.get("depende", []))
                   and all(os.path.exists(f) for f in r.get("requer", []))]
        if pendentes and not rodando and not prontos:
            print("[lancar] runs pendentes esperando dependências/arquivos que não existem:",
                  {r["nome"]: r.get("depende", []) + r.get("requer", []) for r in pendentes})
            break
        time.sleep(10)
    grava()
    print("[lancar] fim da bateria", bat["bateria"])


if __name__ == "__main__":
    main()
