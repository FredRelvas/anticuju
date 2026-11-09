"""Seletor de estilo (08/11): uma submissão com dois alunos e uma memória que escolhe qual joga.

    python -m treino.seletor gera --padrao runs/b4_destilacao/b4_dest_gkbug/final.pt \\
        --troca runs/b4_destilacao/b4_dest_passe/final.pt --saida teams/seletor_v2 [--limiar 50] [--somados]
    python -m treino.seletor avalia teams/seletor_v1 [--adversario teams/grf_GKBug_v0|ia|estatua|aleatorio|template|<.pt>]

Por quê (DIARIO, 08/11): no torneio contra o GRF MARL, o aluno do GKBug vence a maioria dos times (liga,
template, builtin, defense_v3, PassingMain, LongPass) e o aluno do passe vence a família GKBug. Escolher o
melhor dos dois contra cada adversário venceria os 9. Contra a família GKBug, e contra estátuas, o aluno do
GKBug trava: a bola fica parada nos pés do adversário em 30-84% dos passos (contra os outros times, no
máximo 3%). Esse é o sinal da memória.

O agente: o PADRÃO joga até o adversário ficar LIMIAR passos SEGUIDOS com a bola parada nos pés dele (v2,
padrão; o v1 somava os passos desde o início e disparava contra a IA em 16% das partidas); daí até o fim
da partida joga o da TROCA (a troca não volta: com o aluno do passe em campo o sinal some, porque ele
toma a bola). O anticongelamento é o do exportar.py (com a bola imóvel há 30 passos, joga como o template).

O probe é gravado pelo próprio agent.py, passo a passo (o arena.check chama reset() a cada episódio e
repete os passos em ordem), numa partida contra a IA e outra contra estátuas, onde a troca acontece. A
defesa contra erro de exportação é a conferência das redes numpy com as torch nesses passos.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pickle
import sys

import numpy as np
import torch
import cuju

from treino.exportar import _features_src
from treino.features import VERSAO_POR_DIM, obs_np, obs_torch
from treino.rede import carrega

AGENTE = '''"""Seletor de estilo gerado por treino/seletor.py — não editar à mão.
Padrão: {padrao}
Troca:  {troca} (quando o adversário tiver a bola parada nos pés dele por {limiar} passos{modo})"""
import os

import numpy as np

{features}

VERSAO = {versao}

# o template do professor (experimentos/adversarios/template/agent.py): corre para a bola; com a bola, conduz para o gol e chuta perto
_DIRECOES = [5, 4, 3, 2, 1, 8, 7, 6]   # right, top_right, top, top_left, left, bottom_left, bottom, bottom_right


def _template(obs):
    me = obs["active"]
    pos = np.asarray(obs["left_team"][me], dtype=np.float64)
    bola = np.asarray(obs["ball"][:2], dtype=np.float64)
    gol = np.array([1.0, 0.0])
    tem = obs["ball_owned_team"] == 0 and obs["ball_owned_player"] == me
    if tem and np.linalg.norm(gol - pos) < 0.3:
        return 12
    dx, dy = (gol if tem else bola) - pos
    return _DIRECOES[int(np.round(np.arctan2(-dy, dx) / (np.pi / 4))) % 8]


class _Rede:
    def __init__(self, arquivo):
        w = np.load(arquivo)
        self.normalizar = bool(w["normalizar"])
        self.media = w["media"].astype(np.float32)
        self.desvio = np.sqrt(w["var"].astype(np.float32) + np.float32(1e-8))
        self.clip = np.float32(w["clip"])
        n = int(w["n_camadas"])
        self.camadas = [(w[f"W{{i}}"].astype(np.float32), w[f"b{{i}}"].astype(np.float32)) for i in range(n)]
        self.ativacao = str(w["ativacao"])

    def logits(self, x):
        if self.normalizar:
            x = np.clip((x - self.media) / self.desvio, -self.clip, self.clip)
        h = x
        for i, (W, b) in enumerate(self.camadas):
            h = h @ W.T + b
            if i < len(self.camadas) - 1:
                h = np.tanh(h) if self.ativacao == "tanh" else np.maximum(h, 0.0)
        return h


class Agent:
    def __init__(self, path):
        self.redes = [_Rede(os.path.join(path, "weights", n)) for n in ("padrao.npz", "troca.npz")]
        self.limiar = {limiar}          # passos com a bola parada nos pés do adversário até trocar de rede
        self.seguidos = {seguidos}      # True: os passos têm de ser seguidos (uma sequência); False: soma desde o início
        self.parado_max = {parado_max}       # anticongelamento: com a bola imóvel há N passos, joga como o template
        self.reset()

    def reset(self):
        self.bola_ant = None
        self.parado = 0
        self.segura = 0             # memória: passos com a bola parada nos pés do adversário (seguidos ou somados)
        self.ativa = 0              # 0 = padrão, 1 = troca (não volta)

    def act(self, observations):
        o0 = observations[0]
        bola = np.asarray(o0["ball"][:2], dtype=np.float64)
        imovel = self.bola_ant is not None and float(np.hypot(*(bola - self.bola_ant))) < 1e-4
        self.parado = self.parado + 1 if imovel else 0
        self.bola_ant = bola
        if imovel and o0["ball_owned_team"] == 1:
            self.segura += 1
            if self.ativa == 0 and self.segura >= self.limiar:
                self.ativa = 1
        elif self.seguidos:
            self.segura = 0
        x = np.stack([obs_np(o, VERSAO) for o in observations]).astype(np.float32)
        h = self.redes[self.ativa].logits(x)
        if self.parado_max and self.parado >= self.parado_max:
            return [int(_template(o)) for o in observations]
        return [int(a) for a in h.argmax(-1)]
'''

MARCOS = (25, 50, 75, 100, 150, 200, 300)
MARCOS_SEQ = (20, 30, 50, 80, 120, 200, 300)
_INTEIROS = ("ball_owned_team", "ball_owned_player", "active", "designated", "steps_left", "game_mode")


def _salva_rede(modelo, arquivo):
    lineares = [m for m in modelo.ator if isinstance(m, torch.nn.Linear)]
    pesos = {f"W{i}": l.weight.detach().numpy() for i, l in enumerate(lineares)}
    pesos.update({f"b{i}": l.bias.detach().numpy() for i, l in enumerate(lineares)})
    np.savez(arquivo, n_camadas=len(lineares), normalizar=modelo.normalizar, media=modelo.norm.media.numpy(),
             var=modelo.norm.var.numpy(), clip=modelo.norm.clip, ativacao=modelo.config["ativacao"], **pesos)


def _classe_agente(pasta):
    sys.dont_write_bytecode = True      # não deixar __pycache__ dentro da pasta da submissão
    spec = importlib.util.spec_from_file_location(f"agente_{abs(hash(os.path.abspath(pasta)))}",
                                                  os.path.join(pasta, "agent.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Agent


def _dicts(raw_np, e, A):
    """As observações do GRF (dicts numpy) dos A jogadores da esquerda da partida e, a partir do raw já
    copiado para numpy neste passo (como treino.features.raw_para_dicts, mas sem copiar o lote a cada dict)."""
    out = []
    for a in range(A):
        d = {k: v[e, a].copy() for k, v in raw_np.items()}
        for k in _INTEIROS:
            d[k] = int(d[k])
        out.append(d)
    return out


@torch.no_grad()
def joga(pasta, adversario=None, partidas=32, seed=12345, threads=4, passos=3001, gravar=0):
    """Joga o agent.py de `pasta` (qualquer submissão de 4 jogadores) no cuju, uma instância por partida.
    `adversario`: None/"ia" (IA do jogo), "estatua", "aleatorio", "template", pasta teams/grf_* ou .pt.
    `gravar` > 0 guarda os primeiros `gravar` passos de cada partida no formato do probe."""
    Agent = _classe_agente(pasta)
    adv = None if adversario in (None, "ia") else adversario
    grf = rede = None
    if adv in ("estatua", "aleatorio"):
        R = 4
    elif adv == "template":
        R = 1
        from treino.imitacao import acao_template
    elif adv is not None and os.path.isdir(adv):
        from treino.grf_marl import PoliticaGRF
        grf, R = PoliticaGRF(adv), 4
    elif adv is not None:
        rede = carrega(adv).eval()
        v_rede = VERSAO_POR_DIM[rede.config["dim_obs"]]
        from treino.rede import agentes_do_treino
        R = agentes_do_treino(adv)
    else:
        R = 0
    b = cuju.BatchEnvironment(f"5_vs_5_l4_r{R}", environment_count=partidas, device="cpu", with_raw=True,
                              seed=seed, auto_reset=False, threads=threads)
    simple = b.reset()
    ags = [Agent(pasta) for _ in range(partidas)]
    rng = np.random.default_rng(seed)
    gp = np.zeros(partidas); gc = np.zeros(partidas)
    troca = np.full(partidas, -1)
    episodios = [[] for _ in range(partidas)]
    redes_ep = [[] for _ in range(partidas)]
    # o sinal da memória medido de fora, para qualquer agente: o primeiro passo em que o adversário soma
    # L passos com a bola parada nos pés dele, para cada limiar L de MARCOS (escolha do limiar sem rejogar)
    segura = np.zeros(partidas); marcos = np.full((partidas, len(MARCOS)), -1)
    # sequências: passos SEGUIDOS com a bola parada nos pés deles, e com a bola nos pés deles (parada ou não)
    seq_par = np.zeros(partidas); seq_pos = np.zeros(partidas)
    marcos_par = np.full((partidas, len(MARCOS_SEQ)), -1); marcos_pos = np.full((partidas, len(MARCOS_SEQ)), -1)
    bola_ant = None
    # passes e chutes do NOSSO jogador com a bola, com a regra do treino.avaliacao: o pedido (9, 10, 11)
    # fica pendente até a bola ter outro dono (companheiro = certo); se não sair do pé em 3 s, não conta
    pend = np.full(partidas, -1); pend_t = np.zeros(partidas)
    p_tent = np.zeros(partidas); p_certo = np.zeros(partidas); chutes = np.zeros(partidas)
    for t in range(passos):
        raw = b.raw()
        raw_np = {k: v.numpy().copy() for k, v in raw.items()}
        bola = raw_np["ball"][:, 0, :2].astype(np.float64)
        if bola_ant is not None:
            parada = (np.hypot(*(bola - bola_ant).T) < 1e-4) & (raw_np["ball_owned_team"][:, 0] == 1)
            segura += parada
            novo = (segura[:, None] >= np.asarray(MARCOS)[None]) & (marcos < 0)
            marcos[novo] = t
            seq_par = np.where(parada, seq_par + 1, 0)
            seq_pos = np.where(raw_np["ball_owned_team"][:, 0] == 1, seq_pos + 1, 0)
            for seq, mc in ((seq_par, marcos_par), (seq_pos, marcos_pos)):
                novo = (seq[:, None] >= np.asarray(MARCOS_SEQ)[None]) & (mc < 0)
                mc[novo] = t
        bola_ant = bola
        acoes = np.zeros((partidas, 4 + R), dtype=np.int32)
        for e in range(partidas):
            obs = _dicts(raw_np, e, 4)
            a = ags[e].act(obs)
            ativa = getattr(ags[e], "ativa", 0)
            if ativa and troca[e] < 0:
                troca[e] = t
            acoes[e, :4] = a
            if t < gravar:
                episodios[e].append({"obs": obs, "actions": [int(x) for x in a]})
                redes_ep[e].append(ativa)
        dono_t = raw_np["ball_owned_team"][:, 0]; dono_j = raw_np["ball_owned_player"][:, 0]
        com_passador = (pend >= 0) & (dono_t == 0) & (dono_j == pend)
        resolve = (pend >= 0) & (dono_t >= 0) & ~com_passador
        p_tent += resolve; p_certo += resolve & (dono_t == 0)
        pend_t += pend >= 0
        pend[resolve | (com_passador & (pend_t > 30))] = -1
        tem = (dono_t[:, None] == 0) & (raw_np["active"][:, :4] == dono_j[:, None])
        acao_dono = np.where(tem, acoes[:, :4], -1)
        chutes += (acao_dono == 12).any(1)
        novo = np.isin(acao_dono, (9, 10, 11)).any(1) & (pend < 0)
        pend[novo] = dono_j[novo]; pend_t[novo] = 0
        if adv == "aleatorio":
            acoes[:, 4:] = rng.integers(0, 19, size=(partidas, 4))
        elif adv == "template":
            acoes[:, 4] = acao_template({k: v[:, 4:5] for k, v in raw.items()})[:, 0].numpy()
        elif grf is not None:
            acoes[:, 4:] = grf.age({k: v[:, 4:8] for k, v in raw.items()}).numpy()
        elif rede is not None:
            acoes[:, 4:] = rede.logits(obs_torch(simple, raw, v_rede)[:, 4:]).argmax(-1).numpy()
        simple, _, done, info = b.step(torch.from_numpy(acoes))
        sr = info["score_reward"].numpy()
        gp += sr > 0; gc += sr < 0
        if bool(done.bool().all()):
            break
    b.close()
    s = gp - gc
    trocou = troca >= 0
    res = dict(agente=pasta, adversario=adversario or "ia", partidas=partidas, saldo=float(s.mean()),
               saldo_ep=float(s.std(ddof=1) / np.sqrt(partidas)) if partidas > 1 else 0.0,
               gols_pro=float(gp.mean()), gols_contra=float(gc.mean()),
               vitorias=int((s > 0).sum()), empates=int((s == 0).sum()), derrotas=int((s < 0).sum()),
               trocou=float(trocou.mean()), passes_tentados=float(p_tent.mean()),
               passes_certos=float(p_certo.sum() / max(p_tent.sum(), 1)), chutes=float(chutes.mean()),
               passo_troca_mediana=float(np.median(troca[trocou])) if trocou.any() else None,
               passo_troca=troca.tolist(), saldo_por_partida=s.tolist(),
               segura_total=segura.tolist(), marcos={str(L): marcos[:, i].tolist() for i, L in enumerate(MARCOS)},
               marcos_seq_parada={str(L): marcos_par[:, i].tolist() for i, L in enumerate(MARCOS_SEQ)},
               marcos_seq_posse={str(L): marcos_pos[:, i].tolist() for i, L in enumerate(MARCOS_SEQ)})
    if gravar:
        res["_episodios"], res["_redes"] = episodios, redes_ep
    return res


def gera(padrao, troca, saida, limiar=50, parado_max=30, nome=None, descricao="", probe_passos=600, seguidos=True):
    m_p, m_t = carrega(padrao).eval(), carrega(troca).eval()
    v = VERSAO_POR_DIM[m_p.config["dim_obs"]]
    if VERSAO_POR_DIM[m_t.config["dim_obs"]] != v:
        raise SystemExit("as duas redes precisam da mesma observação")
    os.makedirs(os.path.join(saida, "weights"), exist_ok=True)
    _salva_rede(m_p, os.path.join(saida, "weights", "padrao.npz"))
    _salva_rede(m_t, os.path.join(saida, "weights", "troca.npz"))
    with open(os.path.join(saida, "agent.py"), "w", encoding="utf-8") as f:
        f.write(AGENTE.format(padrao=padrao, troca=troca, limiar=int(limiar), parado_max=int(parado_max),
                              seguidos=bool(seguidos), modo=" seguidos" if seguidos else ", somados desde o início",
                              features=_features_src(), versao=v))
    nome = nome or os.path.basename(os.path.normpath(saida))
    with open(os.path.join(saida, "manifest.yml"), "w", encoding="utf-8") as f:
        f.write(f"team: {nome}\nmembers: []\ncontrolled_players: 4\ndeterministic: true\n"
                f"description: >\n  {descricao or f'Seletor de estilo: {padrao} e, contra quem segura a bola parada, {troca}'}\n")
    # probe: o próprio agent.py, passo a passo, contra a IA e contra estátuas (onde a troca acontece)
    eps, redes = [], []
    for adv, sd in (("ia", 99), ("estatua", 98)):
        r = joga(saida, adv, partidas=1, seed=sd, threads=1, passos=probe_passos, gravar=probe_passos)
        eps += r["_episodios"]; redes += r["_redes"]
        print(f"probe x {adv}: {len(r['_episodios'][0])} passos, troca no passo {r['passo_troca'][0]}")
    with open(os.path.join(saida, "probe.pkl"), "wb") as fp:
        pickle.dump({"format": 1, "controlled_players": 4, "episodes": eps}, fp, protocol=pickle.HIGHEST_PROTOCOL)
    # conferência: as redes numpy do agent.py contra as torch, nos passos do probe
    ag = _classe_agente(saida)(saida)
    certo = total = 0
    for ep, rs in zip(eps, redes):
        for passo, ativa in zip(ep, rs):
            x = np.stack([obs_np(o, v) for o in passo["obs"]]).astype(np.float32)
            a_np = ag.redes[ativa].logits(x).argmax(-1)
            a_t = (m_t if ativa else m_p).logits(torch.from_numpy(x)).argmax(-1).numpy()
            certo += int((a_np == a_t).sum()); total += len(a_t)
    print(f"gerado em {saida}: as redes numpy reproduzem {certo}/{total} = {certo / total:.1%} das ações das torch")
    return saida


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gera")
    g.add_argument("--padrao", required=True)
    g.add_argument("--troca", required=True)
    g.add_argument("--saida", required=True)
    g.add_argument("--limiar", type=int, default=50, help="passos com a bola parada nos pés do adversário até trocar")
    g.add_argument("--somados", action="store_true", help="contar os passos desde o início (v1), não seguidos (v2)")
    g.add_argument("--time", default=None)
    g.add_argument("--probe-passos", type=int, default=600)
    a_ = sub.add_parser("avalia")
    a_.add_argument("pasta")
    a_.add_argument("--adversario", nargs="+", default=["ia"])
    a_.add_argument("--partidas", type=int, default=32)
    a_.add_argument("--seed", type=int, default=12345)
    a_.add_argument("--threads", type=int, default=4)
    a_.add_argument("--json", default=None, help="grava a lista de resultados neste arquivo")
    a = p.parse_args()
    if a.cmd == "gera":
        gera(a.padrao, a.troca, a.saida, a.limiar, nome=a.time, probe_passos=a.probe_passos, seguidos=not a.somados)
        return
    res = []
    for adv in a.adversario:
        r = joga(a.pasta, adv, a.partidas, a.seed, a.threads)
        res.append(r)
        print(f"{os.path.basename(a.pasta.rstrip('/'))} x {os.path.basename(adv.rstrip('/'))}: saldo {r['saldo']:+.2f} "
              f"± {r['saldo_ep']:.2f} (V{r['vitorias']} E{r['empates']} D{r['derrotas']}) | trocou em "
              f"{r['trocou']:.0%} das partidas, passo mediano {r['passo_troca_mediana']} | passes {r['passes_tentados']:.1f} "
              f"({r['passes_certos']:.0%} certos), chutes {r['chutes']:.1f}", flush=True)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
