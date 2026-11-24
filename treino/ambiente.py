"""Ambiente de treino: um lote do cuju visto pelo nosso time (os agentes da esquerda).

Responsabilidades:
- montar o lote (contra a IA do jogo, self-play, ou os dois misturados no mesmo lote);
- converter observações para obs_v1 (treino/features.py);
- calcular a recompensa de treino (gol, checkpoints e shaping opcional);
- jogar o lado adversário quando ele é uma rede (self-play / liga);
- contabilizar gols por partida para o log.

Fim de partida: em 5_vs_5 todo `done` é o fim do relógio (`steps_left == 0`). Como a obs_v1
carrega o relógio, tratamos o fim como TERMINAL de um MDP com tempo no estado (Pardo et al.,
2018). A opção `fim='bootstrap'` existe para comparação: aí o alvo usa V(obs final).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch
import cuju

from treino.features import obs_torch, VERSAO_POR_DIM
from treino.espelho import espelhar_obs, ACAO_ESPELHO
from treino.memoria import MemoriaLote, junta
from treino.avaliacao import ESCALA_M, ENXAME_M, JANELA_CHUTE, PASSE_MAX_M, Drible   # a mesma régua do enxame, do passe
                                                                                       # e do drible da avaliação


@dataclass
class ConfigRecompensa:
    gol: float = 1.0
    gol_contra: float | None = None   # peso do gol SOFRIDO; None = igual a `gol` (simétrico)
    checkpoints: float = 1.0      # escala do checkpoint do GRF (0 desliga)
    posse: float = 0.0            # +w por passo com a bola no nosso time, -w no deles
    avanco: float = 0.0           # w * dx da bola (no nosso referencial) com posse nossa
    perda_bola: float = 0.0       # -w quando a posse passa de nós para eles
    enxame: float = 0.0           # -w por passo para cada jogador de linha nosso além do 2º a < 10 m da bola (b12,
                                  # 19/11): dois na bola não pagam nada; o 3º e o 4º pagam
    enxame_fase: str = "sempre"   # "sempre", ou "ataque": só paga quando o último time com a bola foi o nosso, para
                                  # não tirar ninguém da defesa
    # b13, 19/11: no b12 o `sempre` aprendeu a mandar a bola para longe quando 3 estavam perto dela, o jeito mais rápido
    # de parar de pagar o enxame (DIARIO). Os três termos abaixo tiram esse atalho e pagam o passe curto certo
    passe_errado: float = 0.0     # -w quando a bola sai do pé de um jogador de linha nosso e o próximo dono é o adversário,
                                  # com a bola em jogo: o passe interceptado e o chutão que ele recolhe. O desarme não conta:
                                  # só vale a bola que sai até 1 s depois de o dono pedir passe ou chute.
                                  # Uma perda de posse qualquer pesaria em toda bola recuperada, porque toda posse acaba,
                                  # e o chutão é ~2,5 das ~40 perdas por partida contra o r4 (DIARIO)
    espaco: float = 0.0         # -w por passo para cada par de jogadores de linha nossos a < 10 m um do outro, além do
                                  # 1º par: o enxame medido sem olhar a bola, para que mandar a bola embora não alivie
    passe: float = 0.0            # +w por passe curto completo: a bola sai do pé de um jogador de linha nosso e o próximo a
                                  # tê-la é outro de linha nosso, sem o adversário tocar nem a bola sair de jogo, a até 20 m
                                  # de onde saiu, para quem estava livre, sem adversário a 4 m, quando ela saiu. Só a bola
                                  # que sai até 1 s depois de o dono pedir passe ou chute. No máximo 3 pagos por posse,
                                  # contra o toca-para-o-lado
    # r8, 23/11: o drible e a jogada coletiva, por cima do passe da b15
    drible: float = 0.0           # +w por adversário deixado para trás pelo nosso jogador de linha com a bola, sem perdê-la
                                  # (a classe Drible do treino/avaliacao.py). No máximo 2 pagos por posse, contra o vai e
                                  # volta em volta do mesmo marcador
    gol_jogada: float = 0.0       # +w a mais no gol marcado numa posse com pelo menos um passe completo: a bola chutada
                                  # por um de linha nosso até 1 s depois do pedido que chega a outro de linha nosso, a
                                  # qualquer distância. Só paga com gol, então não há como ganhar sem marcar


ESPACO_M = 10.0         # par de companheiros "colados" (b13)
LIVRE_M = 4.0           # quem recebe estava livre: nenhum adversário a menos de 4 m quando a bola saiu (b13)
PASSES_POR_POSSE = 3    # passes pagos por posse (b13)
DRIBLES_POR_POSSE = 2   # dribles pagos por posse (r8)


@dataclass
class ConfigAmbiente:
    cenario: str = "5_vs_5"
    agentes: int = 4                      # jogadores de linha que controlamos (1..4)
    n_envs: int = 160
    threads: int = 0                      # 0 = todos os núcleos
    device: str = "cpu"
    seed: int = 0
    frac_selfplay: float = 0.0            # fração do lote em self-play (o resto contra a IA)
    frac_template: float = 0.0            # fração do lote contra o agente scriptado do template (1 jogador
                                          # dele + IA; no torneio local ele venceu todos os nossos agentes)
    frac_estatua: float = 0.0             # fração contra um time PARADO (os 4 de linha com a ação 0): ensina a
                                          # ir buscar a bola no pé de quem não se mexe (DIARIO, 03/11)
    frac_aleatorio: float = 0.0           # fração contra um time de ações aleatórias (o `random` da arena)
    frac_grf: float = 0.0                 # fração contra políticas pré-treinadas do GRF MARL (4 jogadores deles)
    adversarios_grf: list = field(default_factory=list)   # pastas teams/grf_<nome>; o lote se divide entre elas
    dificuldade_ia: float | list | None = None   # None = a do cenário (0,05 em 5_vs_5); lista = mistura no lote
    action_set: str = "default"
    obs_versao: int = 1                   # 1 = obs_v1 (127); 2 = obs_v2 com features egocêntricas (141); 3 = obs_v3,
                                          # mais a posição relativa dos 10 jogadores (171)
    frac_espelho: float = 0.0             # fração das partidas (de todos os tipos) em que o NOSSO time vê o campo
                                          # espelhado de cima para baixo e a ação volta espelhada: o mundo
                                          # refletido, de graça. Sem isto a s3 decorou um flanco da IA (DIARIO, 07/11)
    memoria: bool = False                 # a obs do nosso time leva a memória da partida no fim (treino/memoria.py)
    recompensa: ConfigRecompensa = field(default_factory=ConfigRecompensa)


class Ambiente:
    def __init__(self, cfg: ConfigAmbiente):
        self.cfg = cfg
        A, E = cfg.agentes, cfg.n_envs
        n_sp = int(round(E * cfg.frac_selfplay))
        n_tp = int(round(E * cfg.frac_template))
        n_es = int(round(E * cfg.frac_estatua))
        n_al = int(round(E * cfg.frac_aleatorio))
        n_gr = int(round(E * cfg.frac_grf)) if cfg.adversarios_grf else 0
        if cfg.frac_grf > 0 and not cfg.adversarios_grf:
            raise ValueError("frac_grf > 0 pede adversarios_grf (pastas teams/grf_<nome>)")
        bundles, assignment, dif = [], [], []
        classes, rotulo = [], []          # contra quem é cada partida (a cabeça auxiliar adivinha); -1 = self-play
        def rotula(nome, n):
            if nome not in classes:
                classes.append(nome)
            rotulo.extend([classes.index(nome)] * n)
        # ordem no lote: IA, estátuas, aleatório, GRF MARL, template, self-play (as máscaras abaixo seguem esta ordem)
        if E - n_sp - n_tp - n_es - n_al - n_gr > 0:
            difs = cfg.dificuldade_ia if isinstance(cfg.dificuldade_ia, (list, tuple)) else [cfg.dificuldade_ia]
            n_ia = E - n_sp - n_tp - n_es - n_al - n_gr
            for i, dv in enumerate(difs):     # divide os ambientes contra a IA entre as dificuldades
                n_i = n_ia // len(difs) + (1 if i < n_ia % len(difs) else 0)
                if n_i == 0:
                    continue
                bundles.append(f"{cfg.cenario}_l{A}_r0")
                assignment += [len(bundles) - 1] * n_i
                dif.append((None, dv))
                rotula(f"ia_{dv}", n_i)
        for n_x, tipo in ((n_es, "estatua"), (n_al, "aleatorio"), (n_gr, "grf")):   # estátuas, aleatório e GRF
            if n_x > 0:                                                               # MARL: os 4 de linha deles
                bundles.append(f"{cfg.cenario}_l{A}_r4")                              # controlados por nós
                assignment += [len(bundles) - 1] * n_x
                dif.append((None, None))
                if tipo != "grf":
                    rotula(tipo, n_x)
                else:                         # a mesma divisão do lote entre as pastas que está mais abaixo
                    for i, pasta in enumerate(cfg.adversarios_grf):
                        rotula(os.path.basename(str(pasta).rstrip("/")),
                               n_x // len(cfg.adversarios_grf) + (1 if i < n_x % len(cfg.adversarios_grf) else 0))
        if n_tp > 0:
            bundles.append(f"{cfg.cenario}_l{A}_r1")
            assignment += [len(bundles) - 1] * n_tp
            dif.append((None, None))
            rotula("template", n_tp)
        if n_sp > 0:
            bundles.append(f"{cfg.cenario}_l{A}_r{A}")
            assignment += [len(bundles) - 1] * n_sp
            dif.append((None, None))
            rotulo.extend([-1] * n_sp)    # o adversário do self-play muda a cada update, no meio da partida
        rc = cfg.recompensa
        self.b = cuju.BatchEnvironment(
            bundles, environment_count=E, assignment=torch.tensor(assignment), difficulty=dif,
            rewards="scoring,checkpoints" if rc.checkpoints else "scoring",
            with_raw=True, seed=cfg.seed, threads=cfg.threads, device=cfg.device,
            action_set=cfg.action_set,
        )
        self.E, self.A = E, A
        self.dev = self.b.torch_device
        self.classes_adv = classes
        self.rotulo_adv = torch.tensor(rotulo, dtype=torch.long, device=self.dev)
        # memória da partida: a do nosso time (com `memoria`) e a do lado direito do self-play (a rede adversária
        # pode ser um snapshot com memória). Os sinais não mudam com o espelho, então valem nas partidas espelhadas.
        self.mem_esq = MemoriaLote(E, self.dev) if cfg.memoria else None
        self.mem_dir = MemoriaLote(E, self.dev) if n_sp > 0 else None
        self.selfplay = torch.zeros(E, dtype=torch.bool, device=self.dev)
        self.selfplay[E - n_sp:] = n_sp > 0
        self.n_selfplay = n_sp
        self.template = torch.zeros(E, dtype=torch.bool, device=self.dev)
        self.template[E - n_sp - n_tp:E - n_sp] = n_tp > 0
        self.n_template = n_tp
        fim_gr = E - n_sp - n_tp
        self.grf = torch.zeros(E, dtype=torch.bool, device=self.dev)
        self.grf[fim_gr - n_gr:fim_gr] = n_gr > 0
        self.n_grf = n_gr
        self.grupos_grf = []            # (início, fim, PoliticaGRF): o trecho do lote de cada política
        if n_gr:
            from treino.grf_marl import politica_externa
            pastas = list(cfg.adversarios_grf)
            ini = fim_gr - n_gr
            for i, pasta in enumerate(pastas):
                n_i = n_gr // len(pastas) + (1 if i < n_gr % len(pastas) else 0)
                if n_i:
                    self.grupos_grf.append((ini, ini + n_i, politica_externa(pasta, device=str(self.dev), seed=cfg.seed + i)))
                    ini += n_i
        fim_al = fim_gr - n_gr
        self.aleatorio = torch.zeros(E, dtype=torch.bool, device=self.dev)
        self.aleatorio[fim_al - n_al:fim_al] = n_al > 0
        self.estatua = torch.zeros(E, dtype=torch.bool, device=self.dev)
        self.estatua[fim_al - n_al - n_es:fim_al - n_al] = n_es > 0
        self.n_estatua, self.n_aleatorio = n_es, n_al
        self._g_aleatorio = torch.Generator(device=self.dev).manual_seed(cfg.seed + 104729)
        self.acoes = torch.zeros((E, self.b.agents), dtype=torch.int32, device=self.dev)
        self.adversario = None          # rede (AtorCritico) que joga o lado direito no self-play
        self.adv_deterministico = False
        self.adv_parado_max = 0         # anticongelamento do adversário determinístico (como no agent.py exportado)
        self._corrida = torch.zeros(E, dtype=torch.long, device=self.dev)   # passos seguidos com a bola imóvel
        self._ultimo_dono = torch.full((E,), -1, dtype=torch.long, device=self.dev)   # último time com a bola
        self._escala = torch.tensor(ESCALA_M, device=self.dev)
        # b13: a posse, que zera no gol, e o passe em andamento: quem soltou a bola (índice no time, -1 nenhum), de onde,
        # quem estava livre e quantos passes a posse já pagou
        self._posse = torch.full((E,), -1, dtype=torch.long, device=self.dev)
        self._passe_de = torch.full((E,), -1, dtype=torch.long, device=self.dev)
        self._passe_pos = torch.zeros((E, 2), device=self.dev)
        self._passe_livre = None
        self._passe_chute = torch.zeros(E, dtype=torch.bool, device=self.dev)     # a bola saiu num chute, não num desarme
        self._pedido_t = torch.full((E,), 10 ** 6, dtype=torch.long, device=self.dev)   # passos desde o último pedido
        self._passes_posse = torch.zeros(E, dtype=torch.long, device=self.dev)
        self._drible = Drible(E, self.dev)                                          # r8
        self._dribles_posse = torch.zeros(E, dtype=torch.long, device=self.dev)
        self._completos = torch.zeros(E, dtype=torch.long, device=self.dev)       # passes completos na posse nossa
        if rc.enxame_fase not in ("sempre", "ataque"):
            raise ValueError(f"enxame_fase {rc.enxame_fase!r}: use 'sempre' ou 'ataque'")
        self.gols_pro = torch.zeros(E, device=self.dev)
        self.gols_contra = torch.zeros(E, device=self.dev)
        self.partidas = []              # (gols_pro, gols_contra, selfplay?) das partidas encerradas
        self._obs_esq = None
        self._obs_dir = None
        # espelho: espalhado pelo lote (não em bloco), para cair em todos os tipos de adversário
        i = torch.arange(E, device=self.dev, dtype=torch.float64)
        self.espelho = (torch.floor((i + 1) * cfg.frac_espelho) > torch.floor(i * cfg.frac_espelho))
        self.n_espelho = int(self.espelho.sum())
        self._acao_espelho = torch.tensor(ACAO_ESPELHO, dtype=torch.int32, device=self.dev)

    # -- observações ------------------------------------------------------------------------
    def _obs(self, simple, raw, reiniciar=None, so=None):
        """`reiniciar` (bool [E]): partidas que acabaram de recomeçar (a memória delas zera); `so`: só essas
        partidas andam um passo na memória (o reinício parcial do `escalonar`)."""
        f = obs_torch(simple, raw, self.cfg.obs_versao)
        A = self.A
        self._obs_esq = f[:, :A]
        if self.n_espelho:
            self._obs_esq = torch.where(self.espelho[:, None, None], espelhar_obs(f[:, :A]), f[:, :A])
        self._obs_dir = f[:, A:2 * A] if self.b.agents >= 2 * A else None
        for mem, c in ((self.mem_esq, 0), (self.mem_dir, A)):
            if mem is not None:
                if reiniciar is not None:
                    mem.reinicia(reiniciar)
                mem.atualiza(raw, c, so)
        if self.mem_esq is not None:
            self._obs_esq = junta(self._obs_esq, self.mem_esq.vetor())
        self._raw = raw
        self._simple = simple          # buffers do cuju: valem até o próximo b.step (usados antes dele)
        self._raw_bola = raw["ball"][:, 0, :2].clone()
        self._raw_dono = raw["ball_owned_team"][:, 0].clone()
        self._raw_jog = raw["ball_owned_player"][:, 0].clone().long()     # índice no time de quem tem a bola
        self._raw_modo = raw["game_mode"][:, 0].clone().long()            # 0 = bola em jogo
        # o último time com a bola, como no treino/avaliacao.py: a bola sem dono não muda a fase
        if reiniciar is not None:
            self._ultimo_dono = torch.where(reiniciar, torch.full_like(self._ultimo_dono, -1), self._ultimo_dono)
            self._posse = torch.where(reiniciar, torch.full_like(self._posse, -1), self._posse)
            self._passe_de = torch.where(reiniciar, torch.full_like(self._passe_de, -1), self._passe_de)
            self._pedido_t = torch.where(reiniciar, torch.full_like(self._pedido_t, 10 ** 6), self._pedido_t)
            self._passes_posse = torch.where(reiniciar, torch.zeros_like(self._passes_posse), self._passes_posse)
            self._drible.reinicia(reiniciar)
            self._dribles_posse = torch.where(reiniciar, torch.zeros_like(self._dribles_posse), self._dribles_posse)
            self._completos = torch.where(reiniciar, torch.zeros_like(self._completos), self._completos)
        dono = self._raw_dono.long()
        self._ultimo_dono = torch.where(dono >= 0, dono, self._ultimo_dono)
        return self._obs_esq

    def reset(self):
        simple = self.b.reset()
        return self._obs(simple, self.b.raw(), reiniciar=torch.ones(self.E, dtype=torch.bool, device=self.dev)).clone()

    def escalonar(self, grupos: int = 16, politica=None):
        """Desencontra as partidas do lote: sem isto todas começam e terminam juntas, e cada
        rollout do PPO veria uma única fase do jogo (só saída de bola, só fim de partida...).
        Joga uma partida inteira (com `politica`, ou parado) e reinicia o grupo g no passo
        g * 3001 / grupos. Custa ~3001 passos de lote, antes do treino."""
        obs = self.reset()
        grupo = torch.arange(self.E, device=self.dev) % grupos
        alvo = {int(g * 3001 / grupos): g for g in range(1, grupos)}
        for t in range(3001):
            a = (torch.zeros((self.E, self.A), dtype=torch.int32, device=self.dev) if politica is None
                 else politica.age(obs).to(torch.int32))
            obs, _, _, _ = self.step(a)
            if t in alvo:
                m = grupo == alvo[t]
                simple = self.b.reset(mask=m)
                obs = self._obs(simple, self.b.raw(), reiniciar=m, so=m).clone()
                self.gols_pro[grupo == alvo[t]] = 0
                self.gols_contra[grupo == alvo[t]] = 0
        self.partidas.clear()
        return obs

    def set_adversario(self, rede, deterministico: bool = False, parado_max: int = 0):
        """`deterministico=True` com `parado_max=30` faz a rede jogar como o agent.py exportado (e como ela
        joga a avaliação e o torneio): ação mais provável e, com a bola imóvel há `parado_max` passos, o
        template. Sorteando da rede (o padrão), o aluno do PassingMain_v2 é bem mais fraco: o próprio
        aluno determinístico vence essa versão por +1,31 (DIARIO, 09/11)."""
        self.adversario = rede
        self.adv_deterministico = deterministico
        self.adv_parado_max = parado_max if deterministico else 0

    # -- passo ------------------------------------------------------------------------------
    def step(self, acoes_esq: torch.Tensor):
        A = self.A
        acoes_esq = acoes_esq.to(torch.int32)
        if self.n_espelho:      # a rede decidiu no mundo espelhado: a ação volta espelhada
            acoes_esq = torch.where(self.espelho[:, None], self._acao_espelho[acoes_esq.long()], acoes_esq)
        self.acoes[:, :A] = acoes_esq
        rc = self.cfg.recompensa
        segue_passe = bool(rc.passe or rc.passe_errado or rc.gol_jogada)
        if segue_passe:                     # o dono da bola, um dos nossos, pediu passe ou chute (9 a 12)? (b13)
            R = self._raw
            com_bola = (R["ball_owned_team"][:, :A] == 0) & (R["ball_owned_player"][:, :A] == R["active"][:, :A])
            pediu = (com_bola & (acoes_esq >= 9) & (acoes_esq <= 12)).any(1)
            self._pedido_t = torch.where(pediu, torch.zeros_like(self._pedido_t), self._pedido_t + 1)
        if self.n_selfplay and self._obs_dir is not None:
            if self.adversario is None:
                adv = torch.zeros((self.E, A), dtype=torch.int32, device=self.dev)
            else:
                o_adv = self._obs_dir
                dim_adv = self.adversario.config["dim_obs"]
                if dim_adv != o_adv.shape[-1]:   # adversário de outro run, com outra versão de observação
                    o_adv = obs_torch(self._simple, self._raw, VERSAO_POR_DIM[dim_adv])[:, A:2 * A]
                if self.adversario.config.get("dim_mem"):    # snapshot com memória: a do lado direito
                    o_adv = junta(o_adv, self.mem_dir.vetor())
                adv = self.adversario.age(o_adv, self.adv_deterministico).to(torch.int32)
                if self.adv_parado_max:
                    parado = self._corrida >= self.adv_parado_max
                    if bool(parado.any()):
                        from treino.imitacao import acao_template
                        tpl = acao_template({k: v[:, A:2 * A] for k, v in self._raw.items()}).to(torch.int32)
                        adv = torch.where(parado[:, None], tpl.to(adv.device), adv)
            self.acoes[:, A:2 * A] = torch.where(self.selfplay[:, None], adv, torch.zeros_like(adv))
        if self.n_template:
            from treino.imitacao import acao_template
            sl = {k: v[:, A:A + 1] for k, v in self._raw.items()}      # o agente da direita (visão espelhada)
            tpl = acao_template(sl)[:, 0].to(torch.int32)
            self.acoes[:, A] = torch.where(self.template, tpl, self.acoes[:, A])
        if self.n_estatua or self.n_aleatorio:
            # os 4 de linha do adversário ficam nas colunas A..A+3 nesses ambientes (cenário _l{A}_r4)
            cols = slice(A, A + 4)
            sorteio = torch.randint(0, 19, (self.E, 4), generator=self._g_aleatorio, device=self.dev, dtype=torch.int32)
            atual = self.acoes[:, cols]
            novo = torch.where(self.aleatorio[:, None], sorteio, atual)
            self.acoes[:, cols] = torch.where(self.estatua[:, None], torch.zeros_like(novo), novo)
        for i0, i1, pol in self.grupos_grf:     # GRF MARL: o raw dos 4 da direita, na visão de cada um
            sub = {k: v[i0:i1, A:A + 4] for k, v in self._raw.items()}
            self.acoes[i0:i1, A:A + 4] = pol.age(sub).to(torch.int32)
        bola_antes, dono_antes, jog_antes = self._raw_bola, self._raw_dono, self._raw_jog

        simple, r_cuju, done, info = self.b.step(self.acoes)
        raw = self.b.raw()
        gol = info["score_reward"].float()                      # visão do time da esquerda
        r_gol = gol[:, None].expand(-1, A)
        r_ck = r_cuju[:, :A] - r_gol                            # o resto é checkpoint
        peso_contra = rc.gol if rc.gol_contra is None else rc.gol_contra
        r = torch.where(r_gol < 0, peso_contra * r_gol, rc.gol * r_gol) + rc.checkpoints * r_ck

        obs = self._obs(simple, raw, reiniciar=done.bool())
        # bola imóvel desde o passo anterior (como no treino/avaliacao.py: medida antes da próxima ação)
        imovel = (self._raw_bola - bola_antes).norm(dim=-1) < 1e-4
        self._corrida = torch.where(imovel & (done == 0), self._corrida + 1, torch.zeros_like(self._corrida))
        vivo = (done == 0).float()
        if rc.posse or rc.avanco or rc.perda_bola:
            dono = self._raw_dono
            if rc.posse:
                r = r + rc.posse * ((dono == 0).float() - (dono == 1).float())[:, None] * vivo[:, None]
            if rc.avanco:
                # Num gol a bola "teletransporta" para o centro: depois de SOFRER um gol nós saímos
                # com a bola de x≈-1 para 0, e sem esta máscara isso pagaria +avanço por levar gol.
                # O clamp tira outros saltos (reposições); a bola não anda > 0,05 por passo em jogo.
                sem_gol = (gol == 0).float()
                dx = (self._raw_bola[:, 0] - bola_antes[:, 0]).clamp(-0.05, 0.05)
                dx = dx * (dono == 0).float() * vivo * sem_gol
                r = r + rc.avanco * dx[:, None]
            if rc.perda_bola:
                perdeu = ((dono_antes == 0) & (dono == 1)).float() * vivo
                r = r - rc.perda_bola * perdeu[:, None]
        if rc.enxame:
            nos = raw["left_team"][:, 0, 1:] * self._escala                 # só os de linha (0 = goleiro), em metros
            perto = ((nos - (self._raw_bola * self._escala)[:, None]).norm(dim=-1) < ENXAME_M).sum(-1)
            extra = (perto - 2).clamp(min=0).float() * vivo
            if rc.enxame_fase == "ataque":
                extra = extra * (self._ultimo_dono == 0).float()
            r = r - rc.enxame * extra[:, None]
        if rc.espaco:
            nos = raw["left_team"][:, 0, 1:] * self._escala
            i, j = torch.triu_indices(nos.shape[1], nos.shape[1], 1, device=self.dev)
            pares = ((nos[:, i] - nos[:, j]).norm(dim=-1) < ESPACO_M).sum(-1)
            r = r - rc.espaco * ((pares - 1).clamp(min=0).float() * vivo)[:, None]
        if segue_passe or rc.drible:
            # a posse, para os limites por posse: o último time com a bola, que zera no gol e no fim da partida
            dono = self._raw_dono.long()
            posse = torch.where(dono >= 0, dono, self._posse)
            if rc.gol_jogada:       # r8: antes de a posse zerar no gol
                r = r + rc.gol_jogada * ((gol > 0) & (self._completos >= 1)).float()[:, None]
            self._posse = torch.where((gol != 0) | (done != 0), torch.full_like(posse, -1), posse)
            if segue_passe:
                certo, errado, completo = self._passe(raw, dono_antes, jog_antes, bola_antes, gol, done)
                r = r + (rc.passe * certo - rc.passe_errado * errado)[:, None]
                self._completos = torch.where(self._posse == 0, self._completos + completo.long(),
                                              torch.zeros_like(self._completos))
            if rc.drible:           # r8
                n = self._drible.passo(raw, done.bool())
                self._dribles_posse = torch.where(self._posse == 0, self._dribles_posse,
                                                  torch.zeros_like(self._dribles_posse))
                paga = torch.minimum(n, (DRIBLES_POR_POSSE - self._dribles_posse).clamp(min=0))
                self._dribles_posse = self._dribles_posse + paga
                r = r + rc.drible * paga.float()[:, None]

        self.gols_pro += (gol > 0).float()
        self.gols_contra += (gol < 0).float()
        d = done.bool()
        if bool(d.any()):
            for e in torch.nonzero(d).flatten().tolist():
                # o 3º campo tira a partida das estatísticas de gols do treino (self-play, estátuas e
                # aleatório não são o adversário que medimos ali)
                fora = bool(self.selfplay[e] or self.estatua[e] or self.aleatorio[e] or self.grf[e])
                self.partidas.append((float(self.gols_pro[e]), float(self.gols_contra[e]), fora))
            self.gols_pro[d] = 0
            self.gols_contra[d] = 0
            for i0, i1, pol in self.grupos_grf:  # partida nova: o impedimento deles recomeça
                pol.reiniciar(d[i0:i1])
        return obs.clone(), r, done.clone(), info

    def _passe(self, raw, dono_antes, jog_antes, bola_antes, gol, done):
        """Os passes certos pagos, as bolas entregues ao adversário e os passes completos (r8: chutados e recebidos por
        outro de linha nosso, a qualquer distância e livre ou não) neste passo, três [E] (b13). Segue a bola de quem
        a soltou até o próximo dono."""
        dono, jog, modo = self._raw_dono.long(), self._raw_jog, self._raw_modo
        nos = raw["left_team"][:, 0] * self._escala                       # [E, 5], com o goleiro, em metros
        eles = raw["right_team"][:, 0] * self._escala
        livre = torch.cdist(nos, eles).min(-1).values > LIVRE_M
        if self._passe_livre is None:
            self._passe_livre = torch.zeros_like(livre)
        vivo = done == 0
        # a bola saiu do pé de um jogador de linha nosso (o 0 é o goleiro, da IA): era dele e não é mais
        saiu = (dono_antes.long() == 0) & (jog_antes >= 1) & ~((dono == 0) & (jog == jog_antes)) & vivo
        self._passe_de = torch.where(saiu, jog_antes, self._passe_de)
        self._passe_pos = torch.where(saiu[:, None], bola_antes * self._escala, self._passe_pos)
        self._passe_livre = torch.where(saiu[:, None], livre, self._passe_livre)
        self._passe_chute = torch.where(saiu, self._pedido_t <= JANELA_CHUTE, self._passe_chute)
        # o passe acaba quando alguém tem a bola, quando ela sai de jogo ou num gol
        fecha = (self._passe_de >= 0) & ((dono >= 0) | (modo != 0) | (gol != 0) | ~vivo)
        chegou = fecha & (dono == 0) & (jog >= 1) & (jog != self._passe_de) & (modo == 0) & (gol == 0) & vivo
        curto = (self._raw_bola * self._escala - self._passe_pos).norm(dim=-1) <= PASSE_MAX_M
        estava_livre = self._passe_livre.gather(1, jog.clamp(min=0)[:, None])[:, 0]
        self._passes_posse = torch.where(self._posse == 0, self._passes_posse, torch.zeros_like(self._passes_posse))
        paga = chegou & curto & estava_livre & self._passe_chute & (self._passes_posse < PASSES_POR_POSSE)
        self._passes_posse = self._passes_posse + paga.long()
        errado = fecha & (dono == 1) & (modo == 0) & (gol == 0) & vivo & self._passe_chute
        completo = chegou & self._passe_chute
        self._passe_de = torch.where(fecha, torch.full_like(self._passe_de, -1), self._passe_de)
        return paga.float(), errado.float(), completo

    def obs_final(self, info):
        """obs_v1 da última observação de cada partida encerrada (para fim='bootstrap')."""
        if self.mem_esq is not None:
            raise NotImplementedError("fim='bootstrap' com memória: a memória já foi zerada para a partida nova")
        f = obs_torch(info["final_observation"], self.b.final_raw(), self.cfg.obs_versao)[:, :self.A]
        return torch.where(self.espelho[:, None, None], espelhar_obs(f), f) if self.n_espelho else f

    def close(self):
        self.b.close()
