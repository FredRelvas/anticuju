"""O Omega Student (André Koraleski, de outra equipe) em lote no cuju, como adversário de treino e de avaliação.

O André permitiu treinarmos contra o modelo dele (10/11). Na arena ele é o 1º do nosso torneio contra o GRF MARL
(DIARIO, 10/11). O modelo NÃO vai para o git: a pasta `teams/omega_aluno` (o zip dele montado só com o aluno, ver
o diário) é copiada à mão em cada máquina.

O que roda aqui é o aluno dele (weights/student.pt, um MLP de 4 x 2048 com memória por defasagens), o mesmo que
joga a partida inteira na submissão dele. Nenhum código do André é executado: a rede é montada aqui com a mesma
forma (LayerNorm e blocos Linear-GELU-LayerNorm) e os pesos vêm com `weights_only=True`. As entradas são as do
`student_agent.py` dele, em torch e em lote (o `treino/testes.py` compara bit a bit com o numpy dele):
- o estado do time: os 10 jogadores (posição, velocidade, lado, goleiro, com a bola, cansaço, cartão), a bola e o
  contexto (modo, relógio, saldo), 108 números arredondados em float16;
- o estado agora e 1, 2, 4, ..., 128 passos atrás (o primeiro estado da partida antes disso): 972 números;
- a visão de cada jogador controlado, em ordem de `active`: camisa, papel, sticky actions e a posição relativa
  dos 10 jogadores e da bola, 46 números.
A ação sai sorteada à temperatura do decision.json dele (0,5), com `kick_offset` (0 hoje).

Interface igual à da `PoliticaGRF` (treino/grf_marl.py): `logits(raw)`, `age(raw)` e `reiniciar(mascara)`, com
`raw` o dict do cuju [E, 4, ...] na visão do time dele. O estado (a memória) é por partida do lote.
"""
from __future__ import annotations

import json
import os

import torch
from torch import nn

METROS = (54.4, 83.6)          # unidades do campo -> metros, por eixo
ESCALA = 50.0                  # metros por unidade de feature
MODOS = 7
CAMISAS, PAPEIS = 4, 10
ESTADO = 108                   # 10 jogadores x 9 + bola 9 + contexto 9
DEFASAGENS = (1, 2, 4, 8, 16, 32, 64, 128)
CHUTES = (9, 10, 11, 12, 16)   # os KICKS do agent.py dele (kick_offset)
_REDES: dict = {}


def eh_omega(pasta: str) -> bool:
    return os.path.exists(os.path.join(pasta, "weights", "student.pt"))


def _rede(pasta: str, device) -> nn.Sequential:
    """O aluno, montado aqui e carregado só com tensores (uma cópia por pasta e device, compartilhada)."""
    chave = (os.path.abspath(pasta), str(device))
    if chave not in _REDES:
        salvo = torch.load(os.path.join(pasta, "weights", "student.pt"), map_location="cpu", weights_only=True)
        f = salvo["shape"]
        if f["memory"] != "lags" or f["view"] != "basic" or f.get("trunk_layers"):
            raise ValueError(f"forma do aluno não suportada: {f}")
        camadas, d = [nn.LayerNorm(f["inputs"])], f["inputs"]
        for _ in range(f["layers"]):
            camadas += [nn.Linear(d, f["width"]), nn.GELU(), nn.LayerNorm(f["width"])]
            d = f["width"]
        rede = nn.Sequential(*camadas, nn.Linear(d, 19))
        rede.load_state_dict({k.removeprefix("network."): v.float() for k, v in salvo["model"].items()})
        _REDES[chave] = rede.eval().requires_grad_(False).to(device)
    return _REDES[chave]


def _meia(x):
    """Arredondado em float16, como os arquivos rotulados de que o aluno aprendeu."""
    return x.half().float()


def estado_time(raw):
    """[n, 108]: o estado do time (`team_state` dele), da coluna 0 do raw (os campos do time são iguais em todas)."""
    dev = raw["ball"].device
    m = torch.tensor(METROS, device=dev)
    dono = raw["ball_owned_team"][:, 0].long()
    portador = raw["ball_owned_player"][:, 0].long()
    n = dono.shape[0]
    linhas = []
    for lado, sinal, time in (("left_team", 1.0, 0), ("right_team", -1.0, 1)):
        pos = raw[lado][:, 0].float().reshape(n, 5, 2)
        vel = raw[f"{lado}_direction"][:, 0].float().reshape(n, 5, 2)
        papel = raw[f"{lado}_roles"][:, 0].reshape(n, 5)
        no_pe = (dono[:, None] == time) & (portador[:, None] == torch.arange(5, device=dev))
        linhas.append(torch.cat([
            pos * m / ESCALA, vel * m, torch.full((n, 5, 1), sinal, device=dev),
            (papel == 0).float()[..., None], no_pe.float()[..., None],
            raw[f"{lado}_tired_factor"][:, 0].float().reshape(n, 5, 1),
            raw[f"{lado}_yellow_card"][:, 0].float().reshape(n, 5, 1)], -1))
    bola = raw["ball"][:, 0].float()
    bd = raw["ball_direction"][:, 0].float()
    posse = torch.stack([dono == 0, dono == 1, dono < 0], -1).float()
    f_bola = torch.cat([bola[:, :2] * m / ESCALA, bola[:, 2:3] / 10.0,
                        bd * torch.tensor([*METROS, 1.0], device=dev), posse], -1)
    modo = torch.nn.functional.one_hot(raw["game_mode"][:, 0].long().clamp(0, MODOS - 1), MODOS).float()
    placar = raw["score"][:, 0].long()
    # no numpy dele o contexto passa por float64 antes de virar float32
    relogio = (raw["steps_left"][:, 0].double() / 3001.0).float()[:, None]
    saldo = ((placar[:, 0] - placar[:, 1]).clamp(-3, 3).double() / 3.0).float()[:, None]
    return torch.cat([torch.cat(linhas, 1).reshape(n, -1), f_bola, modo, relogio, saldo], -1)


def visoes(raw, ordem):
    """[n, 4, 46]: a visão de cada camisa (`shirt_views` dele); a camisa k é a coluna `ordem[:, k]`."""
    dev = raw["ball"].device
    m = torch.tensor(METROS, device=dev)
    n = ordem.shape[0]
    ativo = torch.gather(raw["active"][:, :CAMISAS].long(), 1, ordem)
    # Jogador expulso (cartão vermelho): o slot fica com active -1. O numpy do André indexa com -1, que pega o último
    # elemento: o papel do 5º jogador e, nas posições relativas, a bola (a última linha de `everyone`). O `%` do torch
    # tem o sinal do divisor (-1 % 5 = 4); para os índices válidos (0 a 4) nada muda.
    papeis = raw["left_team_roles"][:, 0].long().reshape(n, 5)
    papel = torch.gather(papeis, 1, ativo % 5)
    sticky = torch.gather(raw["sticky_actions"][:, :CAMISAS].float(), 1, ordem[..., None].expand(-1, -1, 10))
    todos = torch.cat([raw["left_team"][:, 0].float().reshape(n, 5, 2), raw["right_team"][:, 0].float().reshape(n, 5, 2),
                       raw["ball"][:, 0, None, :2].float()], 1)                      # [n, 11, 2]
    eu = torch.gather(todos, 1, (ativo % 11)[..., None].expand(-1, -1, 2))            # [n, 4, 2]; -1 -> a bola
    rel = ((todos[:, None] - eu[:, :, None]) * m / ESCALA).reshape(n, CAMISAS, 22)
    camisa = torch.eye(CAMISAS, device=dev).expand(n, -1, -1)
    return torch.cat([camisa, torch.nn.functional.one_hot(papel, PAPEIS).float(), sticky, rel], -1)


class PoliticaOmega:
    """O aluno do Omega em lote, com a memória (as defasagens) de cada partida."""

    externa = True      # adversário que lê o raw do cuju (como a PoliticaGRF), não a nossa observação

    def __init__(self, pasta: str, device: str = "cpu", seed: int = 0):
        with open(os.path.join(pasta, "decision.json"), encoding="utf-8") as f:
            decisao = json.load(f)
        self.pasta = pasta
        self.device = torch.device(device)
        self.temperatura = float(decisao.get("temperature", 0.0))
        self.rede = _rede(pasta, self.device)
        self.offset = torch.zeros(19, device=self.device)
        self.offset[list(CHUTES)] = float(decisao.get("kick_offset", 0.0))
        self.g = torch.Generator(device=self.device).manual_seed(seed)
        self.hist = None        # [n, 129, 108]: os últimos 129 estados de cada partida
        self.passo = None       # [n]: passos vistos na partida

    def reiniciar(self, mascara=None):
        """Partida nova nas partidas da máscara (todas, sem máscara)."""
        if self.passo is None:
            return
        if mascara is None:
            self.passo.zero_()
        else:
            self.passo[mascara.to(self.passo.device).bool()] = 0

    @torch.no_grad()
    def entradas(self, raw):
        """As entradas da rede, [n, 4, 1018] na ordem das camisas, e a ordem (camisa k = coluna ordem[:, k]).
        Anda um passo na memória: chame uma vez por passo do jogo."""
        n = raw["active"].shape[0]
        if self.passo is None or self.passo.shape[0] != n:
            self.hist = torch.zeros((n, 129, ESTADO), device=self.device)
            self.passo = torch.zeros(n, dtype=torch.long, device=self.device)
        i = torch.arange(n, device=self.device)
        s = _meia(estado_time(raw))
        self.hist[i, self.passo % 129] = s
        partes = [s] + [self.hist[i, (self.passo - d).clamp(min=0) % 129] for d in DEFASAGENS]
        time = torch.cat(partes, -1)
        ordem = raw["active"][:, :CAMISAS].long().argsort(-1)
        x = torch.cat([time[:, None].expand(-1, CAMISAS, -1), _meia(visoes(raw, ordem))], -1)
        self.passo += 1
        return x, ordem

    @torch.no_grad()
    def logits(self, raw):
        """[n, 4, 19] na ordem das colunas do raw."""
        x, ordem = self.entradas(raw)
        lg = self.rede(x) - self.offset
        return torch.empty_like(lg).scatter_(1, ordem[..., None].expand(-1, -1, 19), lg)

    @torch.no_grad()
    def age(self, raw):
        lg = self.logits(raw)
        if self.temperatura <= 0:
            return lg.argmax(-1)
        p = torch.softmax(lg / self.temperatura, -1)
        return torch.multinomial(p.reshape(-1, 19), 1, generator=self.g).reshape(lg.shape[:-1])
