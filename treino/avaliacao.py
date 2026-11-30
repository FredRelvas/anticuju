"""Avaliação no cuju: N partidas completas (3001 passos) contra a IA do jogo, o template ou outra rede.

Seeds fixas -> as mesmas partidas a cada avaliação, então diferenças entre checkpoints vêm da
política e não do sorteio. A medida oficial continua sendo a arena (GRF original), mas esta roda em
segundos e serve de sinal durante o treino.

Além do placar, mede COMPORTAMENTO — o que explica um placar (o impasse do v0 só apareceu no vídeo
porque o placar não mostrava; DIARIO, 01/11):
  posse_nossa / posse_deles     fração dos passos com a bola de cada time
  bola_livre                    fração sem dono, que se divide em:
    livre_em_voo                  passe/chute/lançamento: bola no alto (> 0,5 m) ou rápida (> 8 m/s)
    livre_disputada               a "dividida": bola no chão com um jogador de CADA time a < 2 m
    livre_solta                   o resto (bola rolando sem ninguém dos dois lados perto)
  disputa                       bola no chão com um jogador de cada time a < 2 m, TENHA OU NÃO dono —
                                o "jogo físico" de briga pela bola
  pressao_nossa / pressao_deles fração da posse de cada time com um adversário a < 2 m da bola
  trocas_posse                  trocas de posse entre os times por partida (ignora a bola sem dono)
  posse_media_s_nossa / _deles  duração média de cada posse, em segundos de jogo
  parada_deles / parada_nossa   fração dos passos com a bola IMÓVEL nos pés de cada time
  maior_impasse_s               maior trecho contínuo de bola imóvel (segundos de jogo, 10 passos = 1 s)
  territorio                    posição média da bola no nosso referencial (x > 0 = campo de ataque)
  chutes / passes               por partida, contando só ações do jogador que ESTÁ com a bola
  saldo_por_partida             lista (para intervalos de confiança — ver baterias/geracoes.py)

e JOGO DE TIME — papéis e enxame (bateria b6, DIARIO 02/11). Só jogadores de linha (o 0 é o goleiro):
  nossos_perto_bola / deles_    quantos jogadores de linha de cada time estão a < 10 m da bola, em média
                                (o "deles" contra a IA é a referência de um time que se espalha)
  enxame                        fração dos passos com 3 ou mais dos nossos a < 10 m da bola
  enxame_deles                  idem para o adversário (19/11: para comparar com o GRF MARL e o Omega)
  enxame_com_bola / _sem_bola   o enxame nosso só nos passos em que o último time com a bola foi o nosso / o
                                deles, como fração dos passos dessa fase (19/11: onde o enxame acontece, para
                                o shaping da b12)
  enxame_deles_com_bola / ...   idem para o adversário, com a fase vista do lado dele
  dist_companheiros_m           distância média entre os nossos jogadores de linha (metros);
  dist_adversarios_m            idem para o adversário (referência)
  x_j1 .. x_j4                  posição média de cada jogador nosso no comprimento do campo, de -1 (nosso
                                gol) a +1 (gol deles). Papéis do cenário 5_vs_5 (left_team_roles): j1 meia
                                direita, j2 centroavante, j3 lateral esquerdo, j4 zagueiro
  amplitude_papeis              maior menos menor x_j: perto de 0 = os 4 fazem a mesma coisa
  passes_tentados               passes que saíram do pé (a bola deixou o passador), por partida
  passes_certos                 fração deles que chegou a um companheiro (nan sem passe)
  linha_fundo                   por partida, bolas que NÓS mandamos pela linha de fundo deles (tiro de
                                meta para eles): o ataque que corre reto e perde a bola na linha
  escanteios                    por partida, escanteios a nosso favor
  passes_curtos                 por partida, bolas chutadas por um jogador de linha nosso, até 1 s depois de ele pedir
                                passe ou chute, que chegam a outro de linha nosso, sem o adversário tocar nem a bola sair
                                de jogo, a até 20 m (19/11, b13: o passe que a recompensa paga, sem o limite por posse e
                                sem a exigência de quem recebe estar livre)
  bolas_longas                  por partida, bolas que saem do pé de um jogador de linha nosso e andam mais de 25 m até o
                                próximo dono ou até sair de jogo (19/11, b13: o chutão que a penalidade de enxame ensinou)
  dribles                       por partida, adversários que o nosso jogador de linha com a bola deixa para trás sem
                                perdê-la (r8, 23/11): o adversário esteve à frente dele, a até 5 m no comprimento e 3 m
                                na largura, e depois fica mais de 1 m atrás, com a bola ainda no mesmo pé (classe Drible)
  cruzamentos, _deles           por partida, bolas que saem da ponta, a até 30 m da linha de fundo e fora da largura da
                                área, e chegam dentro da grande área, de nós e do adversário (27/11, classe Cruzamento)
  cruzamentos_certos, _deles    fração dos cruzamentos que chegam a um jogador de linha do mesmo time
  gols_de_cruzamento, _deles    fração dos gols numa posse com um cruzamento que chegou à área, ou de primeira
  gols_com_passe                fração dos nossos gols em que a posse teve pelo menos um passe completo, uma bola
                                chutada por um de linha nosso até 1 s depois do pedido que chega a outro de linha nosso
                                (r8, 23/11: o gol de jogada coletiva; nan sem gol)

e AÇÕES: acao_dominante é a fração da ação mais usada e acao_dominante_id diz qual é (0-18; 14 =
"solta a direção", a do congelamento contra a IA, DIARIO 03/11). O verificador da arena avisa acima de 90%.

    python -m treino.avaliacao runs/<exp>/melhor.pt --partidas 64 [--adversario template|estatua|<outro.pt>]
    python -m treino.avaliacao A.pt --adversario B.pt --confronto --json confronto.json   # os dois lados, IC 95%
    python -m treino.avaliacao A.pt --parado-max 30 --dificuldade 0.05 0.3 0.6 0.95 1.0    # baselines de dificuldade

Cada rede joga com o número de jogadores do próprio treino (o `cfg` do checkpoint), como na arena:
uma de 1 jogador contra uma de 4 é 1 contra 4. `--agentes` / `--agentes-adv` forçam outro valor.
"""
from __future__ import annotations

import argparse
import math
import os
import time

import torch
import cuju

from treino.features import obs_torch, VERSAO_POR_DIM
from treino.memoria import MemoriaLote, junta

PASSES = (9, 10, 11)
CHUTE = 12
ESCALA_M = (54.4, 83.6)     # unidades do campo -> metros (x, y); ver docs/observations.md do cuju
PERTO_M = 2.0               # "jogador perto da bola"
VOO_Z_M, VOO_VEL_MS = 0.5, 8.0
ENXAME_M = 10.0             # "perto da jogada", para contar quantos correm para a bola
PASSE_ESPERA = 30           # passos (3 s): passe pedido que não sai do pé nesse tempo não conta
PASSE_MAX_M = 20.0          # passe curto (b13): a bola anda até 20 m entre quem soltou e quem recebe
LONGA_M = 25.0              # bola longa (b13): anda mais de 25 m depois de sair do pé, o chutão do b12
JANELA_CHUTE = 10           # passos (1 s): a bola que sai do pé até 1 s depois de o dono pedir passe ou chute foi chutada;
                            # sem o pedido, foi desarme, que no GRF também solta a bola antes de o adversário pegá-la (b13)
DRIBLE_FRENTE_M = 5.0       # drible (r8): o adversário à frente do nosso com a bola, a até 5 m no comprimento do campo
DRIBLE_LADO_M = 3.0         # e a até 3 m na largura: o que fecha o caminho dele para o gol
DRIBLE_ATRAS_M = 1.0        # e depois mais de 1 m atrás dele, com a bola ainda no mesmo pé


class Drible:
    """Os dribles do nosso time, partida a partida (r8, 23/11). Uma condução é a bola nos pés do mesmo jogador de linha
    nosso, com a bola em jogo; a bola sem dono no meio (entre dois toques) não a interrompe. Durante a condução, cada
    adversário que esteve à frente do condutor (`DRIBLE_FRENTE_M` no comprimento, `DRIBLE_LADO_M` na largura) e
    passa a ficar mais de `DRIBLE_ATRAS_M` atrás dele é um drible. Cada adversário conta uma vez, até voltar à frente.
    O treino (treino/ambiente.py) e a avaliação usam esta mesma classe, sobre o raw do time da esquerda, que ataca
    para x > 0."""

    def __init__(self, E: int, dev):
        self.jog = torch.full((E,), -1, dtype=torch.long, device=dev)      # o condutor (índice no time, -1 nenhum)
        self.frente = torch.zeros((E, 5), dtype=torch.bool, device=dev)    # adversários que já estiveram à frente
        self.escala = torch.tensor(ESCALA_M, device=dev)

    def reinicia(self, m):
        self.jog = torch.where(m, torch.full_like(self.jog, -1), self.jog)
        self.frente = self.frente & ~m[:, None]

    def passo(self, raw, fim=None) -> torch.Tensor:
        """Adversários driblados neste passo, [E] (long). `fim` (bool [E]): partidas que acabaram neste passo."""
        dono = raw["ball_owned_team"][:, 0].long()
        jog = raw["ball_owned_player"][:, 0].long()
        modo = raw["game_mode"][:, 0].long()
        fim = torch.zeros_like(dono, dtype=torch.bool) if fim is None else fim.bool()
        tem = (dono == 0) & (jog >= 1) & (modo == 0) & ~fim                  # um de linha nosso com a bola em jogo
        mesmo = tem & (jog == self.jog)
        segue = mesmo | ((dono < 0) & (modo == 0) & ~fim)                    # a bola sem dono não acaba a condução
        self.jog = torch.where(tem, jog, torch.where(segue, self.jog, torch.full_like(self.jog, -1)))
        self.frente = self.frente & segue[:, None] & (mesmo | (dono < 0))[:, None]
        nos = raw["left_team"][:, 0] * self.escala                          # [E, 5, 2], em metros
        eles = raw["right_team"][:, 0] * self.escala
        p = nos.gather(1, jog.clamp(min=0)[:, None, None].expand(-1, 1, 2))[:, 0]
        dx = eles[..., 0] - p[:, None, 0]
        dy = (eles[..., 1] - p[:, None, 1]).abs()
        atras = dx < -DRIBLE_ATRAS_M
        passou = self.frente & atras & mesmo[:, None]
        na_frente = (dx > 0) & (dx <= DRIBLE_FRENTE_M) & (dy <= DRIBLE_LADO_M) & tem[:, None]
        self.frente = (self.frente | na_frente) & ~(atras & tem[:, None])
        return passou.sum(-1)


CRUZA_FUNDO_M = 30.0        # cruzamento (27/11): a bola sai do pé a até 30 m da linha de fundo de quem ataca,
AREA_FUNDO_M = 16.5         # pela ponta, fora da largura da área, e chega dentro da área: 16,5 m de fundo
AREA_LADO_M = 20.15         # e 20,15 m para cada lado do centro, a grande área do futebol
CRUZA_ANDA_M = 8.0          # e anda pelo menos 8 m, para não contar o toque de quem conduz para dentro da área


class Cruzamento:
    """Os cruzamentos de um time, partida a partida (27/11, pergunta do Fred: o b11 cruza na área como o Omega?). A
    bola sai do pé de um jogador de linha do time pela ponta, a até `CRUZA_FUNDO_M` da linha de fundo que ele ataca e
    fora da largura da área, e fecha, no próximo dono ou na saída de jogo, dentro da grande área, depois de andar pelo
    menos `CRUZA_ANDA_M`. Não conta se quem pega é quem soltou: aí é condução. Só pelo raw, sem o pedido de passe, para
    valer também para o adversário. `time` 0 é a esquerda, que ataca para x > 0, e 1 a direita, com x espelhado.
    Contadores: `total`, `certos` (chegou a um jogador de linha do time) e `gols` (gols do time numa posse que teve um
    cruzamento que chegou à área)."""

    def __init__(self, E: int, dev, time: int):
        self.t = time
        self.de = torch.full((E,), -1, dtype=torch.long, device=dev)       # quem soltou a bola (-1 ninguém)
        self.pos = torch.zeros((E, 2), device=dev)                         # de onde, em metros, na visão do time
        self.na_posse = torch.zeros(E, dtype=torch.long, device=dev)       # cruzamentos na posse corrente do time
        self.ultimo = torch.full((E,), -1, dtype=torch.long, device=dev)   # último time com a bola
        self.escala = torch.tensor(ESCALA_M, device=dev)
        self.ant = None
        self.total = torch.zeros((), device=dev); self.certos = torch.zeros((), device=dev)
        self.gols = torch.zeros((), device=dev)

    def passo(self, raw):
        """Chamado uma vez por passo, com o raw antes da ação."""
        dono = raw["ball_owned_team"][:, 0].long()
        jog = raw["ball_owned_player"][:, 0].long()
        modo = raw["game_mode"][:, 0].long()
        bola = raw["ball"][:, 0, :2] * self.escala
        if self.t == 1:
            bola = bola * torch.tensor([-1.0, 1.0], device=bola.device)
        if self.ant is not None:
            dono_a, jog_a, bola_a = self.ant
            saiu = (dono_a == self.t) & (jog_a >= 1) & ~((dono == self.t) & (jog == jog_a))
            self.de = torch.where(saiu, jog_a, self.de)
            self.pos = torch.where(saiu[:, None], bola_a, self.pos)
            fecha = (self.de >= 0) & ((dono >= 0) | (modo != 0))
            dest = torch.where((modo != 0)[:, None], bola_a, bola)    # saiu de jogo: vale onde estava antes
            fundo = ESCALA_M[0]
            ala = (self.pos[:, 0] > fundo - CRUZA_FUNDO_M) & (self.pos[:, 1].abs() > AREA_LADO_M)
            area = (dest[:, 0] > fundo - AREA_FUNDO_M) & (dest[:, 1].abs() < AREA_LADO_M)
            anda = (dest - self.pos).norm(dim=-1)
            proprio = (dono == self.t) & (jog == self.de)
            cruz = fecha & ala & area & (anda >= CRUZA_ANDA_M) & ~proprio
            self.total += cruz.sum()
            self.certos += (cruz & (dono == self.t) & (jog >= 1) & (modo == 0)).sum()
            self.ultimo = torch.where(dono >= 0, dono, self.ultimo)
            self.na_posse = torch.where(self.ultimo == self.t, self.na_posse + cruz.long(),
                                        torch.zeros_like(self.na_posse))
            self.de = torch.where(fecha, torch.full_like(self.de, -1), self.de)
        self.ant = (dono.clone(), jog.clone(), bola.clone())

    def gol(self, sr):
        """Chamado depois do passo, com o score_reward da esquerda. Vale também o gol de primeira, com a bola ainda
        no ar depois de sair da ponta, sem ninguém tê-la dominado."""
        marcou = (sr > 0) if self.t == 0 else (sr < 0)
        no_ar = ((self.de >= 0) & (self.pos[:, 0] > ESCALA_M[0] - CRUZA_FUNDO_M)
                 & (self.pos[:, 1].abs() > AREA_LADO_M))
        self.gols += (marcou & ((self.na_posse >= 1) | no_ar)).sum()
        self.na_posse = torch.where(sr != 0, torch.zeros_like(self.na_posse), self.na_posse)


class PoliticaFixa(torch.nn.Module):
    """Time de teste sem rede, nos dois lados da avaliação: "estatua" (ação 0 sempre: os jogadores não
    saem do lugar) ou "aleatorio" (uniforme nas 19 ações, gerador com seed; é o `random` da arena)."""

    def __init__(self, tipo: str, dim_obs: int, seed: int = 0):
        super().__init__()
        assert tipo in ("estatua", "aleatorio"), tipo
        self.tipo = tipo
        self.config = {"dim_obs": dim_obs}
        self._lugar = torch.nn.Parameter(torch.zeros(1), requires_grad=False)   # dá o device
        self.g = torch.Generator().manual_seed(seed)

    def logits(self, obs):
        z = torch.zeros(*obs.shape[:-1], 19, device=obs.device)
        if self.tipo == "estatua":
            z[..., 0] = 50.0
        return z

    @torch.no_grad()
    def age(self, obs, deterministico: bool = False):
        if self.tipo == "estatua":
            return torch.zeros(obs.shape[:-1], dtype=torch.long, device=obs.device)
        return torch.randint(0, 19, obs.shape[:-1], generator=self.g).to(obs.device)


@torch.no_grad()
def avaliar(modelo, partidas: int = 32, agentes: int = 4, seed: int = 12345, deterministico: bool = True,
            adversario=None, adv_deterministico: bool = True, threads: int = 0, cenario: str = "5_vs_5",
            dificuldade_ia: float | None = None, agentes_adv: int | None = None, parado_max: int = 0,
            parado_modo: str = "sorteio", referencias: dict | None = None) -> dict:
    """`modelo` joga a esquerda. `adversario=None` -> IA do jogo; "template" -> o agente scriptado do
    template (1 jogador + IA, o mais forte do torneio local); "estatua" -> os jogadores de linha deles
    parados (ação 0 sempre; o goleiro continua com a IA), para achar comportamento estranho contra um
    adversário que o treino nunca viu; "aleatorio" -> ações uniformes (o `random` da arena); os dois
    controlam 4 jogadores por padrão e também servem de `modelo` (PoliticaFixa); senão uma rede joga a direita, com
    `agentes_adv` jogadores (padrão: os mesmos `agentes`). Uma rede treinada com 1 jogador contra uma
    de 4 joga 1 contra 4, como na arena (cada pasta com o seu `controlled_players`). `parado_max` > 0
    liga o anticongelamento do agente exportado: determinístico, mas, nas partidas em que a bola está
    imóvel há `parado_max` passos seguidos, sorteia da política (`parado_modo="sorteio"`) ou joga como o
    template, que vai na bola (`"template"`, o anticongelamento v2). Vale também para a rede adversária.
    `referencias` ({nome: política externa}, GRF MARL ou Omega, com 4 jogadores) mede o ESTILO: em cada passo, a
    fração das ações do `modelo` iguais à ação mais provável da referência no mesmo estado (como o `acerto_prof` do
    treino). Sai em `estilo` ({nome: fração})."""
    if isinstance(adversario, str) and adversario in ("estatua", "aleatorio"):
        adversario = PoliticaFixa(adversario, modelo.config["dim_obs"], seed=seed + 1)
        agentes_adv = agentes_adv or 4
    tpl = isinstance(adversario, str) and adversario == "template"
    grf = getattr(adversario, "externa", False)       # GRF MARL ou Omega: lê o raw do cuju
    if grf:
        agentes_adv = 4
        adversario.reiniciar()
    r = 0 if adversario is None else (1 if tpl else (agentes_adv or agentes))
    dif = None if dificuldade_ia is None else [(None, dificuldade_ia)]
    dev = next(modelo.parameters()).device          # avalia no mesmo device da rede (CPU ou GPU)
    b = cuju.BatchEnvironment(f"{cenario}_l{agentes}_r{r}", environment_count=partidas, device=str(dev),
                              auto_reset=False, with_raw=True, seed=seed, threads=threads, difficulty=dif)
    simple = b.reset()
    E = partidas
    gp = torch.zeros(E, device=dev)
    gc = torch.zeros(E, device=dev)
    acoes = torch.zeros((E, b.agents), dtype=torch.int32, device=dev)
    hist = torch.zeros(19, device=dev)
    posse = torch.zeros(3, device=dev)              # [ninguém, nós, eles] em passos
    parada = torch.zeros(3, device=dev)             # idem, só com a bola imóvel
    corrida = torch.zeros(E, device=dev)            # passos seguidos de bola imóvel
    maior = torch.zeros(E, device=dev)
    territorio = torch.zeros((), device=dev)
    escala = torch.tensor(ESCALA_M, device=dev)
    livre_voo = torch.zeros((), device=dev); livre_disp = torch.zeros((), device=dev)
    disputa = torch.zeros((), device=dev); pressao = torch.zeros(2, device=dev)
    ultimo = torch.full((E,), -1, dtype=torch.long, device=dev)     # último time com a bola
    dur = torch.zeros(E, device=dev)                                 # duração da posse corrente
    posses_n = torch.zeros(2, device=dev); posses_s = torch.zeros(2, device=dev)
    trocas = torch.zeros((), device=dev)
    chutes = torch.zeros((), device=dev)
    passes = torch.zeros((), device=dev)
    n_perto = torch.zeros(2, device=dev)            # [nós, eles]: soma de jogadores de linha perto da bola
    enxame = torch.zeros((), device=dev)
    enxame_deles = torch.zeros((), device=dev)      # o mesmo para o adversário (19/11)
    enxame_fase = torch.zeros(2, 2, device=dev)     # [nós, eles] x [bola nossa, bola deles] (19/11)
    passos_fase = torch.zeros(2, device=dev)        # passos com o último time com a bola = nós / eles
    dist_time = torch.zeros(2, device=dev)          # [nós, eles]: soma da distância média entre companheiros
    x_jog = None                                    # soma do x de cada jogador de linha nosso
    pend = torch.full((E,), -1, dtype=torch.long, device=dev)   # passador com passe pendente (-1 nenhum)
    pend_t = torch.zeros(E, device=dev)
    p_tent = torch.zeros((), device=dev); p_certo = torch.zeros((), device=dev)
    linha_fundo = torch.zeros((), device=dev); escanteios = torch.zeros((), device=dev)
    pb_de = torch.full((E,), -1, dtype=torch.long, device=dev)  # b13: quem soltou a bola (-1 ninguém) e de onde
    pb_pos = torch.zeros((E, 2), device=dev)
    pb_ant = dono_ant = jog_ant = None
    pb_chute = torch.zeros(E, dtype=torch.bool, device=dev)
    pedido = torch.full((E,), 10 ** 6, dtype=torch.long, device=dev)   # passos desde o último pedido de passe ou chute
    p_curtos = torch.zeros((), device=dev); longas = torch.zeros((), device=dev)
    drib = Drible(E, dev); dribles = torch.zeros((), device=dev)                  # r8
    cruz = [Cruzamento(E, dev, 0), Cruzamento(E, dev, 1)]                         # 27/11: nós e eles
    completos = torch.zeros(E, dtype=torch.long, device=dev)    # r8: passes completos na posse corrente, nossa
    gols_passe = torch.zeros((), device=dev)
    modo_ant = None
    passos = 0
    bola_ant = None
    t0 = time.perf_counter()
    eval_mode = modelo.training
    modelo.eval()
    v_mod = VERSAO_POR_DIM[modelo.config["dim_obs"]]
    v_adv = VERSAO_POR_DIM[adversario.config["dim_obs"]] if (adversario is not None and not tpl and not grf) else v_mod
    # o sorteio do anticongelamento tem gerador próprio, com seed da avaliação: as mesmas partidas a cada
    # vez, como o resto da avaliação (com o gerador global, o saldo mudava entre execuções)
    g_sorteio = torch.Generator(device=dev).manual_seed(seed + 7919) if parado_max else None
    referencias = referencias or {}
    if referencias and agentes != 4:
        raise ValueError("as referências de estilo (GRF MARL, Omega) jogam com 4 jogadores")
    for ref in referencias.values():
        ref.reiniciar()
    iguais = {n: torch.zeros((), device=dev) for n in referencias}

    def sorteia(mod, obs):
        prob = torch.softmax(mod.logits(obs).float(), -1)
        return torch.multinomial(prob.reshape(-1, prob.shape[-1]), 1, generator=g_sorteio).reshape(prob.shape[:-1])

    from treino.imitacao import acao_template
    # memória da partida (treino/memoria.py) para cada rede que a usa, com os sinais da visão do time dela
    rede_adv = adversario is not None and not tpl and not grf
    mem_mod = MemoriaLote(E, dev) if modelo.config.get("dim_mem") else None
    mem_adv = MemoriaLote(E, dev) if rede_adv and adversario.config.get("dim_mem") else None

    def destrava(mod, obs, raw, lados):
        """A ação do anticongelamento para os jogadores `lados` (slice das colunas do raw)."""
        if parado_modo == "template":
            return acao_template({k: v[:, lados] for k, v in raw.items()}).to(obs.device)
        return sorteia(mod, obs)

    for _ in range(3001):
        raw = b.raw()
        # bola imóvel: medida antes da ação, porque o anticongelamento (parado_max) depende dela
        dono = raw["ball_owned_team"][:, 0].long()              # -1 ninguém, 0 nós, 1 eles
        bola = raw["ball"][:, 0, :2]
        if bola_ant is not None:
            imovel = (bola - bola_ant).norm(dim=-1) < 1e-4
            parada += torch.bincount((dono + 1)[imovel], minlength=3)[:3].float()
            corrida = torch.where(imovel, corrida + 1, torch.zeros_like(corrida))
            maior = torch.maximum(maior, corrida)
        bola_ant = bola.clone()
        # bola parada que recomeça do lado deles (x > 0): tiro de meta para eles = nós a mandamos pela
        # linha de fundo; escanteio = eles mandaram (game_mode do GRF: 2 tiro de meta, 4 escanteio)
        modo = raw["game_mode"][:, 0].long()
        if modo_ant is not None:
            entrou = (modo != modo_ant) & (bola[:, 0] > 0)
            linha_fundo += (entrou & (modo == 2)).sum()
            escanteios += (entrou & (modo == 4)).sum()
        modo_ant = modo.clone()

        f = obs_torch(simple, raw, v_mod)
        f_mod = f[:, :agentes]
        if mem_mod is not None:
            mem_mod.atualiza(raw, 0)
            f_mod = junta(f_mod, mem_mod.vetor())
        a = modelo.age(f_mod, deterministico)
        if deterministico and parado_max and not isinstance(modelo, PoliticaFixa):   # como o agent.py exportado
            parado = corrida >= parado_max
            if bool(parado.any()):
                a = torch.where(parado[:, None], destrava(modelo, f_mod, raw, slice(0, agentes)), a)
        acoes[:, :agentes] = a.to(torch.int32)
        hist += torch.bincount(a.flatten(), minlength=19)[:19].float()
        if referencias:             # a mesma visão que as referências teriam jogando no nosso lugar
            raw_nos = {k: v[:, :agentes] for k, v in raw.items()}
            for n, ref in referencias.items():
                iguais[n] += (ref.logits(raw_nos).argmax(-1).to(a.device) == a).sum()

        # comportamento (visão do agente 0 = o nosso time)
        posse += torch.bincount(dono + 1, minlength=3)[:3].float()
        territorio += bola[:, 0].sum()
        # disputa: distância (em metros) do jogador mais próximo de cada time até a bola
        z = raw["ball"][:, 0, 2]
        d_nos = ((raw["left_team"][:, 0] - bola[:, None]) * escala).norm(dim=-1).min(-1).values
        d_eles = ((raw["right_team"][:, 0] - bola[:, None]) * escala).norm(dim=-1).min(-1).values
        no_chao = z < VOO_Z_M
        disp = no_chao & (d_nos < PERTO_M) & (d_eles < PERTO_M)
        vel = (raw["ball_direction"][:, 0, :2] * escala).norm(dim=-1) * 10.0
        sem_dono = dono < 0
        livre_voo += (sem_dono & ((z >= VOO_Z_M) | (vel > VOO_VEL_MS))).sum()
        livre_disp += (sem_dono & disp & ~((z >= VOO_Z_M) | (vel > VOO_VEL_MS))).sum()
        disputa += disp.sum()
        pressao[0] += ((dono == 0) & (d_eles < PERTO_M)).sum()
        pressao[1] += ((dono == 1) & (d_nos < PERTO_M)).sum()
        # posses: sequência do "último time com a bola" (a bola sem dono não interrompe a posse)
        novo = torch.where(dono >= 0, dono, ultimo)
        mudou = (ultimo >= 0) & (novo != ultimo)
        trocas += mudou.sum()
        for t in (0, 1):
            fecha = mudou & (ultimo == t)
            posses_s[t] += dur[fecha].sum(); posses_n[t] += fecha.sum()
        dur = torch.where(mudou | (ultimo < 0), torch.ones_like(dur), dur + 1)
        ultimo = novo
        com_bola = (raw["ball_owned_team"][:, :agentes] == 0) & (raw["ball_owned_player"][:, :agentes] == raw["active"][:, :agentes])
        chutes += ((a == CHUTE) & com_bola).sum()
        pediu_passe = ((a == PASSES[0]) | (a == PASSES[1]) | (a == PASSES[2])) & com_bola
        passes += pediu_passe.sum()

        # jogo de time: só jogadores de linha (índice 0 = goleiro), em metros
        nos = raw["left_team"][:, 0, 1:] * escala
        eles = raw["right_team"][:, 0, 1:] * escala
        bola_m = (bola * escala)[:, None]
        perto_nos = ((nos - bola_m).norm(dim=-1) < ENXAME_M).sum(-1)
        n_perto[0] += perto_nos.sum()
        perto_eles = ((eles - bola_m).norm(dim=-1) < ENXAME_M).sum(-1)
        n_perto[1] += perto_eles.sum()
        enxame += (perto_nos >= 3).sum()
        enxame_deles += (perto_eles >= 3).sum()
        for fase in (0, 1):                         # fase: o último time com a bola (`ultimo`, já deste passo)
            na_fase = ultimo == fase
            passos_fase[fase] += na_fase.sum()
            enxame_fase[0, fase] += ((perto_nos >= 3) & na_fase).sum()
            enxame_fase[1, fase] += ((perto_eles >= 3) & na_fase).sum()
        pares = max(nos.shape[1] * (nos.shape[1] - 1), 1)
        dist_time[0] += torch.cdist(nos, nos).sum() / pares
        dist_time[1] += torch.cdist(eles, eles).sum() / pares
        xs = raw["left_team"][:, 0, 1:, 0].sum(0)
        x_jog = xs if x_jog is None else x_jog + xs
        # passes: pedido do dono da bola -> pendente até a bola ter outro dono (companheiro = certo).
        # Enquanto o passador ainda tem a bola, espera; se não soltar em PASSE_ESPERA passos, descarta.
        dono_jog = raw["ball_owned_player"][:, 0].long()
        com_passador = (pend >= 0) & (dono == 0) & (dono_jog == pend)
        resolve = (pend >= 0) & (dono >= 0) & ~com_passador
        p_tent += resolve.sum()
        p_certo += (resolve & (dono == 0)).sum()
        pend_t = pend_t + (pend >= 0).float()
        expira = com_passador & (pend_t > PASSE_ESPERA)
        pend = torch.where(resolve | expira, torch.full_like(pend, -1), pend)
        novo = pediu_passe.any(dim=1) & (pend < 0)
        pend = torch.where(novo, dono_jog, pend)
        pend_t = torch.where(novo, torch.zeros_like(pend_t), pend_t)
        # passes curtos e bolas longas pela bola, qualquer que seja a ação (b13): a bola sai do pé de um jogador de
        # linha nosso e anda até o próximo dono, ou até sair de jogo (aí vale onde ela estava no passo anterior)
        bola_mb = bola * escala
        if pb_ant is not None:
            saiu_b = (dono_ant == 0) & (jog_ant >= 1) & ~((dono == 0) & (dono_jog == jog_ant))
            pb_de = torch.where(saiu_b, jog_ant, pb_de)
            pb_pos = torch.where(saiu_b[:, None], pb_ant, pb_pos)
            pb_chute = torch.where(saiu_b, pedido <= JANELA_CHUTE, pb_chute)
            fecha_b = (pb_de >= 0) & ((dono >= 0) | (modo != 0))
            anda = torch.where(modo != 0, (pb_ant - pb_pos).norm(dim=-1), (bola_mb - pb_pos).norm(dim=-1))
            p_curtos += (fecha_b & pb_chute & (dono == 0) & (dono_jog >= 1) & (dono_jog != pb_de) & (modo == 0)
                         & (anda <= PASSE_MAX_M)).sum()
            longas += (fecha_b & (anda > LONGA_M)).sum()
            completo = fecha_b & pb_chute & (dono == 0) & (dono_jog >= 1) & (dono_jog != pb_de) & (modo == 0)
            completos = torch.where(ultimo == 0, completos + completo.long(), torch.zeros_like(completos))
            pb_de = torch.where(fecha_b, torch.full_like(pb_de, -1), pb_de)
        pb_ant, dono_ant, jog_ant = bola_mb.clone(), dono.clone(), dono_jog.clone()
        pediu_b = (com_bola & (a >= PASSES[0]) & (a <= CHUTE)).any(1)       # a ação deste passo solta a bola no próximo
        pedido = torch.where(pediu_b, torch.zeros_like(pedido), pedido + 1)
        dribles += drib.passo(raw).sum()
        for c in cruz:
            c.passo(raw)
        passos += 1

        if tpl:
            acoes[:, agentes] = acao_template({k: v[:, agentes:agentes + 1] for k, v in raw.items()})[:, 0].to(torch.int32)
        elif grf:               # política do GRF MARL: o raw da direita, na visão de cada jogador dela
            acoes[:, agentes:agentes + 4] = adversario.age({k: v[:, agentes:agentes + 4] for k, v in raw.items()}).to(torch.int32)
        elif adversario is not None:
            fa = (f if v_adv == v_mod else obs_torch(simple, raw, v_adv))[:, agentes:]
            if mem_adv is not None:
                mem_adv.atualiza(raw, agentes)
                fa = junta(fa, mem_adv.vetor())
            a_adv = adversario.age(fa, adv_deterministico)
            if adv_deterministico and parado_max and bool((corrida >= parado_max).any()) and not isinstance(adversario, PoliticaFixa):
                a_adv = torch.where((corrida >= parado_max)[:, None],
                                    destrava(adversario, fa, raw, slice(agentes, None)), a_adv)
            acoes[:, agentes:] = a_adv.to(torch.int32)
        simple, _, done, info = b.step(acoes)
        sr = info["score_reward"]
        gp += (sr > 0).float()
        gc += (sr < 0).float()
        gols_passe += ((sr > 0) & (completos >= 1)).sum()
        for c in cruz:
            c.gol(sr)
        completos = torch.where(sr != 0, torch.zeros_like(completos), completos)
        if bool(done.bool().all()):
            break
    for t in (0, 1):                                  # fecha as posses em aberto no apito final
        aberta = ultimo == t
        posses_s[t] += dur[aberta].sum(); posses_n[t] += aberta.sum()
    b.close()
    modelo.train(eval_mode)
    saldo = (gp - gc).cpu(); gp = gp.cpu(); gc = gc.cpu(); hist = hist.cpu()
    total = posse.sum().clamp(min=1).cpu()
    posse = posse.cpu(); parada = parada.cpu()
    xj = (x_jog.cpu() / total).tolist() if x_jog is not None else []
    tent = float(p_tent.cpu())
    return {
        "partidas": partidas,
        "gols_pro": float(gp.mean()), "gols_contra": float(gc.mean()), "saldo": float(saldo.mean()),
        "saldo_ep": float(saldo.std() / max(partidas, 1) ** 0.5) if partidas > 1 else float("nan"),
        "vitorias": int((saldo > 0).sum()), "empates": int((saldo == 0).sum()), "derrotas": int((saldo < 0).sum()),
        "posse_nossa": float(posse[1] / total), "posse_deles": float(posse[2] / total),
        "bola_livre": float(posse[0] / total),
        "livre_em_voo": float(livre_voo.cpu() / total), "livre_disputada": float(livre_disp.cpu() / total),
        "livre_solta": float((posse[0] - livre_voo.cpu() - livre_disp.cpu()) / total),
        "disputa": float(disputa.cpu() / total),
        "pressao_nossa": float(pressao[0].cpu() / max(float(posse[1]), 1.0)),
        "pressao_deles": float(pressao[1].cpu() / max(float(posse[2]), 1.0)),
        "trocas_posse": float(trocas.cpu()) / E,
        "posse_media_s_nossa": float(posses_s[0].cpu() / posses_n[0].clamp(min=1).cpu()) / 10.0,
        "posse_media_s_deles": float(posses_s[1].cpu() / posses_n[1].clamp(min=1).cpu()) / 10.0,
        "parada_nossa": float(parada[1] / total), "parada_deles": float(parada[2] / total),
        "maior_impasse_s": float(maior.max().cpu()) / 10.0,
        "territorio": float(territorio.cpu()) / max(passos * E, 1),
        "chutes": float(chutes.cpu()) / E, "passes": float(passes.cpu()) / E,
        "nossos_perto_bola": float(n_perto[0].cpu() / total), "deles_perto_bola": float(n_perto[1].cpu() / total),
        "enxame": float(enxame.cpu() / total), "enxame_deles": float(enxame_deles.cpu() / total),
        "enxame_com_bola": float(enxame_fase[0, 0].cpu() / passos_fase[0].clamp(min=1).cpu()),
        "enxame_sem_bola": float(enxame_fase[0, 1].cpu() / passos_fase[1].clamp(min=1).cpu()),
        "enxame_deles_com_bola": float(enxame_fase[1, 1].cpu() / passos_fase[1].clamp(min=1).cpu()),
        "enxame_deles_sem_bola": float(enxame_fase[1, 0].cpu() / passos_fase[0].clamp(min=1).cpu()),
        "frac_bola_nossa": float(passos_fase[0].cpu() / total),
        "dist_companheiros_m": float(dist_time[0].cpu() / total), "dist_adversarios_m": float(dist_time[1].cpu() / total),
        **{f"x_j{i + 1}": v for i, v in enumerate(xj)},
        "amplitude_papeis": (max(xj) - min(xj)) if xj else float("nan"),
        "passes_tentados": tent / E, "passes_certos": float(p_certo.cpu()) / tent if tent else float("nan"),
        "linha_fundo": float(linha_fundo.cpu()) / E, "escanteios": float(escanteios.cpu()) / E,
        "passes_curtos": float(p_curtos.cpu()) / E, "bolas_longas": float(longas.cpu()) / E,
        "dribles": float(dribles.cpu()) / E,
        "gols_com_passe": float(gols_passe.cpu()) / float(gp.sum()) if float(gp.sum()) else float("nan"),
        **{f"{k}{suf}": v for c, g, suf in ((cruz[0], gp, ""), (cruz[1], gc, "_deles")) for k, v in (
            ("cruzamentos", float(c.total.cpu()) / E),
            ("cruzamentos_certos", float(c.certos.cpu()) / float(c.total.cpu()) if float(c.total.cpu()) else float("nan")),
            ("gols_de_cruzamento", float(c.gols.cpu()) / float(g.sum()) if float(g.sum()) else float("nan")))},
        "acao_dominante": float(hist.max() / hist.sum()), "acao_dominante_id": int(hist.argmax()),
        "segundos": time.perf_counter() - t0,
        "hist_acoes": (hist / hist.sum()).tolist(),
        "saldo_por_partida": saldo.tolist(),
        "estilo": {n: float(v / max(passos * E * agentes, 1)) for n, v in iguais.items()},
    }


def ic95(valores) -> tuple[float, float, float]:
    """Média e intervalo de 95% (aproximação normal) de uma lista de saldos por partida."""
    n = len(valores)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    m = sum(valores) / n
    if n < 2:
        return m, float("nan"), float("nan")
    dp = math.sqrt(sum((v - m) ** 2 for v in valores) / (n - 1))
    meia = 1.96 * dp / math.sqrt(n)
    return m, m - meia, m + meia


@torch.no_grad()
def confronto(m1, m2, partidas: int = 32, seed: int = 4321, agentes: int = 4, threads: int = 0,
              agentes_adv: int | None = None, parado_max: int = 0, parado_modo: str = "sorteio") -> dict:
    """m1 x m2 em 2*partidas, trocando de lado (as seeds de cada metade são as mesmas, então cada
    situação inicial é jogada pelos dois lados). m2 pode ser uma rede, "template" ou None (IA).
    `agentes` são os jogadores de m1 e `agentes_adv` os de m2 (padrão: os mesmos).
    Saldo do ponto de vista de m1, com IC 95%."""
    a2 = agentes_adv or agentes
    ida = avaliar(m1, partidas, agentes, seed, True, m2, True, threads, agentes_adv=a2, parado_max=parado_max,
                  parado_modo=parado_modo)
    saldos = list(ida["saldo_por_partida"])
    volta = None
    if m2 is not None and not isinstance(m2, str):
        volta = avaliar(m2, partidas, a2, seed, True, m1, True, threads, agentes_adv=agentes, parado_max=parado_max,
                        parado_modo=parado_modo)
        saldos += [-s for s in volta["saldo_por_partida"]]
    media, lo, hi = ic95(saldos)
    return dict(saldo=media, ic_lo=lo, ic_hi=hi, partidas=len(saldos),
                vitorias=sum(s > 0 for s in saldos), empates=sum(s == 0 for s in saldos),
                derrotas=sum(s < 0 for s in saldos), agentes=agentes, agentes_adv=a2,
                ida=so_escalares(ida), volta=so_escalares(volta) if volta else None)


def so_escalares(d: dict) -> dict:
    """Para CSV/W&B: tira listas (hist_acoes, saldo_por_partida)."""
    return {k: v for k, v in d.items() if not isinstance(v, (list, tuple, dict))}


def main():
    import json
    from treino.rede import carrega, agentes_do_treino
    p = argparse.ArgumentParser()
    p.add_argument("modelo")
    p.add_argument("--adversario", default=None,
                   help="'template', 'estatua' (linha deles parada), 'aleatorio', outro .pt, ou vazio = IA do jogo")
    p.add_argument("--partidas", type=int, default=64)
    p.add_argument("--agentes", type=int, default=None, help="padrão: o do treino (cfg do checkpoint), ou 4")
    p.add_argument("--agentes-adv", type=int, default=None, help="idem, para o adversário .pt")
    p.add_argument("--confronto", action="store_true",
                   help="com adversário .pt: joga os dois lados (2 x --partidas) e dá o saldo com IC 95%%")
    p.add_argument("--json", default=None, help="grava o resultado neste arquivo")
    p.add_argument("--estocastico", action="store_true")
    p.add_argument("--seed", type=int, default=None, help="padrão: 12345 (4321 no --confronto)")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--parado-max", type=int, default=0, help="anticongelamento, como no exportar (0 = desligado)")
    p.add_argument("--parado-modo", choices=["sorteio", "template"], default="sorteio",
                   help="com a bola parada: sortear da rede ou jogar como o template (v2)")
    p.add_argument("--espelho", action="store_true",
                   help="o modelo joga com o campo espelhado de cima para baixo (treino/espelho.py)")
    p.add_argument("--dificuldade", type=float, nargs="+", default=None,
                   help="dificuldade da IA do time adversário, de 0 a 1 (padrão: a do cenário, 0,05); os "
                        "nossos jogadores de IA ficam na do cenário. Com vários valores, faz a varredura")
    a = p.parse_args()
    m = carrega(a.modelo)
    if a.espelho:
        from treino.espelho import Espelhado
        m = Espelhado(m)
    ag = a.agentes or agentes_do_treino(a.modelo)
    grf_adv = a.adversario is not None and os.path.isdir(a.adversario)    # pasta do GRF MARL (teams/grf_*)
    rede_adv = a.adversario not in (None, "template", "estatua", "aleatorio") and not grf_adv
    if grf_adv:
        from treino.grf_marl import politica_externa
        adv = politica_externa(a.adversario)
    else:
        adv = carrega(a.adversario) if rede_adv else a.adversario
    ag_adv = (a.agentes_adv or agentes_do_treino(a.adversario)) if rede_adv else None
    print(f"jogadores: {ag}" + (f" x {ag_adv}" if rede_adv else ""))
    if a.confronto:
        if not rede_adv:
            raise SystemExit("--confronto pede um adversário .pt")
        if a.dificuldade:
            raise SystemExit("--dificuldade vale para a avaliação de um lado só, não para o --confronto")
        res = confronto(m, adv, a.partidas, 4321 if a.seed is None else a.seed, ag, a.threads, ag_adv,
                        parado_max=a.parado_max, parado_modo=a.parado_modo)
        print(f"saldo de {a.modelo}: {res['saldo']:+.3f} (IC 95% {res['ic_lo']:+.3f} a {res['ic_hi']:+.3f}), "
              f"{res['vitorias']}V {res['empates']}E {res['derrotas']}D em {res['partidas']} partidas")
    else:
        difs = a.dificuldade or [None]
        aval = lambda d: so_escalares(avaliar(m, a.partidas, ag, 12345 if a.seed is None else a.seed,
                                              not a.estocastico, adv, threads=a.threads, agentes_adv=ag_adv,
                                              parado_max=a.parado_max, parado_modo=a.parado_modo, dificuldade_ia=d))
        if len(difs) == 1:
            res = aval(difs[0])
            for k, v in res.items():
                print(f"{k:>18}: {v:.3f}" if isinstance(v, float) else f"{k:>18}: {v}")
        else:                                   # varredura: a tabela de "baselines de dificuldade"
            res = {"varredura": []}
            for d in difs:
                r = aval(d)
                res["varredura"].append(dict(dificuldade=d, **r))
                print(f"dificuldade {d:4.2f}: saldo {r['saldo']:+.2f} ± {r['saldo_ep']:.2f} | gols "
                      f"{r['gols_pro']:.2f}-{r['gols_contra']:.2f} | {r['vitorias']}V {r['empates']}E "
                      f"{r['derrotas']}D", flush=True)
    if a.json:
        json.dump(dict(modelo=a.modelo, adversario=a.adversario, **res), open(a.json, "w", encoding="utf-8"),
                  indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
