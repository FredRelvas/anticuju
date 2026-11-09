"""Vídeo de uma partida do seletor de estilo na arena, com o estilo em campo escrito na tela (08/11).

    docker compose run --rm arena sh -c "Xvfb :99 -screen 0 1280x1024x24 -nolisten tcp >/dev/null 2>&1 & sleep 2; \\
        DISPLAY=:99 python experimentos/scripts/video_seletor.py teams/seletor_v2 teams/grf_GKBug_v0 relatorio/video/seletor [--tentativas 3]"

Roda DENTRO do contêiner da arena (GRF original). O seletor joga à esquerda. Para saber quando a troca
acontece, joga uma cópia de depuração (teams/_video_<nome>/): o mesmo agent.py, que só escreve no stderr
o passo da troca. Com vídeo a partida diverge da mesma seed sem vídeo (DIARIO, 05/11), então o passo
tem de vir da própria partida gravada. Repete com seeds novas até haver troca (ou acabar as tentativas)
e grava, para cada partida, o mp4 cru e o mp4 com o rótulo (o vídeo da arena tem 10 quadros/s: quadro =
passo). O rótulo diz qual aluno joga e há quanto tempo.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

from arena.match import new_seed, play_specs

FONTE = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def copia_depuracao(pasta: str) -> str:
    dest = os.path.join("teams", "_video_" + os.path.basename(os.path.normpath(pasta)))
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(pasta, dest, ignore=shutil.ignore_patterns("__pycache__"))
    arq = os.path.join(dest, "agent.py")
    src = open(arq, encoding="utf-8").read()
    trocas = [
        ("import os\n", "import os\nimport sys\n"),
        ("        self.ativa = 0              # 0 = padrão, 1 = troca (não volta)\n",
         "        self.ativa = 0              # 0 = padrão, 1 = troca (não volta)\n        self.passo = 0\n"),
        ("        o0 = observations[0]\n", "        o0 = observations[0]\n        self.passo += 1\n"),
        ("                self.ativa = 1\n",
         "                self.ativa = 1\n                print(f'[seletor] troca no passo {self.passo}', file=sys.stderr, flush=True)\n"),
    ]
    for velho, novo in trocas:
        if src.count(velho) != 1:
            raise SystemExit(f"agent.py do seletor mudou; não achei: {velho!r}")
        src = src.replace(velho, novo)
    open(arq, "w", encoding="utf-8").write(src)
    return dest


def rotula(cru: str, saida: str, passo_troca: int | None, nome_padrao: str, nome_troca: str):
    t = None if passo_troca is None else passo_troca / 10.0
    # o estilo embaixo e o relógio em cima à direita, para não cobrir o placar do jogo; sem dois-pontos no texto (o drawtext os trata como separador)
    base = (f"fontfile={FONTE}:fontsize=24:fontcolor=white:box=1:boxborderw=10:x=20:y=h-th-24")
    relogio = (f"drawtext=fontfile={FONTE}:fontsize=26:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=8:"
               "x=w-tw-20:y=20:text='%{pts\\:gmtime\\:0\\:%M\\\\\\:%S}'")
    if t is None:
        filtros = [f"drawtext={base}:boxcolor=0xE69F00@0.85:text='Estilo - {nome_padrao} (sem troca)'"]
    else:
        quando = f"{int(t) // 60}m{int(t) % 60:02d}s"
        filtros = [
            f"drawtext={base}:boxcolor=0xE69F00@0.85:text='Estilo - {nome_padrao}':enable='lt(t,{t})'",
            f"drawtext={base}:boxcolor=0x0072B2@0.85:text='Estilo - {nome_troca} (desde {quando})':enable='gte(t,{t})'",
            f"drawtext=fontfile={FONTE}:fontsize=40:fontcolor=white:box=1:boxcolor=0xCC79A7@0.9:boxborderw=14:"
            f"x=(w-tw)/2:y=(h-th)/2:text='TROCA DE ESTILO':enable='between(t,{t},{t + 3})'",
        ]
    filtros.append(relogio)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", cru, "-vf", ",".join(filtros),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", saida], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("seletor")
    p.add_argument("adversario")
    p.add_argument("saida")
    p.add_argument("--tentativas", type=int, default=3)
    p.add_argument("--max-passos", type=int, default=None)
    p.add_argument("--padrao", default="aluno do GKBug")
    p.add_argument("--troca", default="aluno do passe")
    a = p.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    dep = copia_depuracao(a.seletor)
    adv = os.path.basename(os.path.normpath(a.adversario))
    try:
        for i in range(a.tentativas):
            seed = new_seed()
            cru = os.path.join(a.saida, f"cru_{adv}_{seed}.mp4")
            with tempfile.TemporaryFile("w+") as err:
                r = play_specs(dep, a.adversario, seed=seed, max_steps=a.max_passos, video_path=cru, agent_stderr=err)
                err.seek(0)
                log = err.read()
            m = re.search(r"\[seletor\] troca no passo (\d+)", log)
            passo = int(m.group(1)) if m else None
            print(f"[{i + 1}/{a.tentativas}] {r.summary()} | troca: "
                  f"{'passo ' + str(passo) + f' ({passo / 10:.0f} s)' if passo else 'não houve'}", flush=True)
            final = os.path.join(a.saida, f"seletor_x_{adv}_{seed}_{'troca' + str(passo) if passo else 'sem_troca'}.mp4")
            rotula(cru, final, passo, a.padrao, a.troca)
            os.remove(cru)
            print(f"   vídeo: {final}", flush=True)
            if passo:
                break
    finally:
        shutil.rmtree(dep, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
