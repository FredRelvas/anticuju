"""PPO sobre o cuju, política compartilhada entre os jogadores que controlamos.

    python -m treino.ppo --config configs/cuju/ppo_base.yml [--set chave=valor ...]

Estrutura de um update:
  rollout de T passos x E ambientes x A agentes  ->  GAE(γ, λ)  ->  K épocas de PPO-clip em minibatches.

O que existe além do PPO "de livro", cada coisa ligada por config (default = desligada):
- `init`: começa de pesos salvos (ex.: o BC da imitação);
- `kl_ref` / `kl_passos`: penalidade KL(π_ref || π) contra uma política fixa (o BC), decaindo
  linearmente até zero — evita que o PPO "desaprenda" a imitação nas primeiras atualizações;
- `aquecer_critico`: N updates só do crítico no começo (crítico novo + ator bom = gradiente ruim);
- `frac_selfplay` + `pool_*`: parte do lote joga contra snapshots antigos da própria rede e/ou
  contra redes FIXAS de outros runs (`pool_fixos`: especialistas, campeões anteriores). Com
  `pool_fixos_det`, as fixas jogam como no torneio; sem ele, sorteiam da rede, uma versão mais fraca delas;
- `frac_template`: parte do lote contra o agente scriptado do template;
- `frac_estatua` / `frac_aleatorio`: parte do lote contra um time parado / de ações aleatórias (os
  agentes treinados só contra a IA 0,05 não iam buscar a bola no pé de quem não se mexe; DIARIO, 03/11);
- `frac_espelho`: parte das partidas em que o nosso time vê o campo espelhado de cima para baixo (a
  ação volta espelhada): a s3 tinha decorado um flanco da IA (DIARIO, 07/11);
- `avaliar_contra`: redes de outros runs contra as quais avaliar a cada avaliação;
- `memoria`: a observação leva a memória da partida (treino/memoria.py: médias de sinais do adversário em 6
  escalas de tempo). Com `init` sem memória, a rede é ampliada com pesos zero nas entradas novas (começa idêntica);
- `aux_adv`: peso da cabeça auxiliar que adivinha contra quem é a partida (cross-entropy; o self-play fica de
  fora, porque o adversário dele muda a cada update). Força a rede a guardar na memória quem é o adversário;
- `bateria` / `hipotese`: o que este run testa (o lançador preenche) — vai para meta.json e W&B;
- `fim`: 'terminal' (relógio no estado, ver ambiente.py) ou 'bootstrap'.

Saídas em runs/<nome>/: config.yml, progresso.csv (por update), avaliacao.csv (periódica),
ckpt_*.pt, melhor.pt (pelo saldo na avaliação), final.pt, retomada.pt (estado completo a cada
`ckpt_cada` updates: pesos, otimizador, pool, contadores — com `retomar=True` o run continua dali;
o lote do cuju é reescalonado, então a retomada não é bit a bit).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import time
from dataclasses import asdict

import torch
import torch.nn.functional as F
import yaml

from treino.ambiente import Ambiente, ConfigAmbiente, ConfigRecompensa
from treino.avaliacao import avaliar, so_escalares
from treino.features import DIM_POR_VERSAO
from treino.meta import carrega_env, grava as grava_meta
from treino.memoria import DIM_MEM
from treino.rede import AtorCritico, agentes_do_treino, amplia, carrega, salva

PADRAO = dict(
    nome="ppo_base", seed=1,
    # ambiente
    agentes=4, n_envs=160, threads=0, device="cpu", frac_selfplay=0.0, frac_template=0.0, frac_estatua=0.0, frac_aleatorio=0.0, dificuldade_ia=None, obs_versao=1,
    frac_espelho=0.0, frac_grf=0.0, adversarios_grf=[], escalonar=True,
    memoria=False, aux_adv=0.0,        # memória da partida na observação; peso da cabeça que adivinha o adversário
    # recompensa
    r_gol=1.0, r_gol_contra=None, r_checkpoints=1.0, r_posse=0.0, r_avanco=0.0, r_perda_bola=0.0,
    r_enxame=0.0, r_enxame_fase="sempre",   # penalidade do 3º e do 4º jogador perto da bola (b12, 19/11)
    r_passe_errado=0.0, r_espaco=0.0, r_passe=0.0,   # bola entregue ao adversário, pares colados, passe curto (b13)
    r_drible=0.0, r_gol_jogada=0.0,     # adversário deixado para trás com a bola; gol numa posse com passe (r8, 23/11)
    # rede
    ocultas=[256, 256], ativacao="tanh", normalizar=True, init=None,
    # PPO
    passos_totais=20_000_000, T=128, gamma=0.993, lam=0.95, lr=3e-4, lr_final=0.0,
    epocas=4, minibatches=4, clip=0.2, clip_valor=0.2, ent=0.005, ent_final=None, vf=0.5,
    max_grad=0.5, alvo_kl=None, fim="terminal",
    kl_ref=0.0, kl_passos=0, aquecer_critico=0,
    # professor do GRF MARL (pasta teams/grf_<nome>): destilação e KL para ele (DIARIO, 07/11)
    professor=None, destilar_passos=0, dagger_ini=0.5, kl_prof=0.0, kl_prof_passos=0,
    medir_prof=False,  # True: com kl_prof 0, ainda mede o acerto e o KL para o professor (estilo), fora da loss
    # self-play: snapshots próprios + redes fixas de outros runs
    pool_cada=20, pool_max=20, pool_p_ultimo=0.5,
    pool_fixos=[], pool_p_fixos=0.0,   # .pt de outros runs; prob. de, a cada update, jogar contra um deles
    pool_fixos_det=False,              # True: as redes fixas jogam como no torneio (ação mais provável e
                                       # anticongelamento de 30 passos); False: sorteiam da rede (DIARIO, 09/11)
    # avaliação / registro
    avaliar_cada=25, partidas_avaliacao=32, avaliar_template=True, avaliar_contra=[],
    avaliar_grf=[],                    # pastas teams/grf_<nome>: saldo contra cada uma a cada avaliação
    avaliar_na_cpu=True,               # treino na GPU: a avaliação (lote pequeno) roda numa cópia da rede na CPU
    criterio_melhor="ia",              # melhor.pt por: "ia" (saldo x IA), "template", "soma" (ia + template) ou
                                       # "grf" (saldo médio contra os avaliar_grf)
    ckpt_cada=50, torch_threads=0, wandb=False,
    bateria=None, hipotese=None,       # registro: de que bateria é o run e o que ele testa
    limite_minutos=None,
    retomar=False,   # True: se runs/<nome>/retomada.pt existir, continua dali (o lançador liga isto)
)


def _wandb_tem_chave() -> bool:
    """Há chave do W&B nesta máquina (no .env/ambiente ou de um `wandb login`, no ~/.netrc)?"""
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        return "api.wandb.ai" in open(os.path.expanduser("~/.netrc"), encoding="utf-8").read()
    except OSError:
        return False


def carrega_config(caminho, sets):
    cfg = dict(PADRAO)
    if caminho:
        with open(caminho, encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f) or {})
    for s in sets or []:
        k, v = s.split("=", 1)
        try:  # o lançador passa json.dumps(valor); o YAML lê "3e-05" (sem ponto) como texto
            cfg[k] = json.loads(v)
        except ValueError:
            cfg[k] = yaml.safe_load(v)
    desconhecidas = set(cfg) - set(PADRAO)
    if desconhecidas:
        raise SystemExit(f"chaves desconhecidas na config: {sorted(desconhecidas)}")
    return cfg


class ProfessorRede:
    """Uma rede nossa (.pt) como professor: os logits dela na observação do mundo real (sem espelho) dos nossos
    jogadores, no passo atual do ambiente. O `raw` que o PPO passa é ignorado (a rede usa a observação dela)."""

    def __init__(self, caminho, amb, A, device):
        from treino.features import VERSAO_POR_DIM
        self.rede = carrega(caminho).to(device).eval().requires_grad_(False)
        if self.rede.config.get("dim_mem"):
            raise SystemExit("professor com memória ainda não é suportado")
        self.versao = VERSAO_POR_DIM[self.rede.config["dim_obs"]]
        self.amb, self.A = amb, A

    @torch.no_grad()
    def logits(self, raw=None):
        from treino.features import obs_torch
        return self.rede.logits(obs_torch(self.amb._simple, self.amb._raw, self.versao)[:, :self.A])

    def reiniciar(self, mascara=None):
        pass


def gae(recompensas, valores, dones, v_ultimo, gamma, lam, v_final=None):
    """recompensas/valores: [T, E, A]; dones: [T, E] (1 = a partida acabou NESTE passo).
    Com v_final (bootstrap), o passo final usa V(obs final) em vez de zero."""
    T = recompensas.shape[0]
    vant = torch.zeros_like(recompensas)
    ultimo = torch.zeros_like(recompensas[0])
    for t in reversed(range(T)):
        nao_fim = 1.0 - dones[t].float()[:, None]
        v_prox = v_ultimo if t == T - 1 else valores[t + 1]
        alvo_prox = v_prox * nao_fim
        if v_final is not None:
            alvo_prox = alvo_prox + v_final[t] * (1.0 - nao_fim)
        delta = recompensas[t] + gamma * alvo_prox - valores[t]
        ultimo = delta + gamma * lam * nao_fim * ultimo
        vant[t] = ultimo
    return vant, vant + valores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--saida", default="runs")
    a = p.parse_args()
    cfg = carrega_config(a.config, a.set)

    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"])
    if cfg["torch_threads"]:
        torch.set_num_threads(cfg["torch_threads"])
    pasta = os.path.join(a.saida, cfg["nome"])
    os.makedirs(pasta, exist_ok=True)
    with open(os.path.join(pasta, "config.yml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    meta = grava_meta(pasta, device=cfg["device"], bateria=cfg["bateria"], hipotese=cfg["hipotese"])

    wb = None
    if cfg["wandb"]:
        carrega_env()
        if not os.environ.get("WANDB_MODE") and not _wandb_tem_chave():
            # Máquina sem a chave do grupo (ex.: o PC de um colaborador): grava offline, dentro da pasta
            # do run; quem recebe o pacote sobe as curvas com `python -m baterias.receber`.
            os.environ["WANDB_MODE"] = "offline"
        print(f"[{cfg['nome']}] wandb ({os.environ.get('WANDB_MODE', 'online')}): "
              f"{os.environ.get('WANDB_ENTITY')}/{os.environ.get('WANDB_PROJECT', 'gfootball-projeto')}", flush=True)
        try:
            import wandb
            wb = wandb.init(project=os.environ.get("WANDB_PROJECT", "gfootball-projeto"), dir=pasta,
                            entity=os.environ.get("WANDB_ENTITY"), name=cfg["nome"],
                            group=cfg["bateria"], tags=[cfg["bateria"]] if cfg["bateria"] else None,
                            notes=cfg["hipotese"],
                            config={**cfg, "meta": {k: meta[k] for k in ("git_commit", "git_sujo", "maquina", "gpus")}})
        except Exception as e:  # sem rede na máquina remota: segue só com CSV
            print("wandb indisponível:", e)

    rc = ConfigRecompensa(gol=cfg["r_gol"], gol_contra=cfg["r_gol_contra"], checkpoints=cfg["r_checkpoints"], posse=cfg["r_posse"],
                          avanco=cfg["r_avanco"], perda_bola=cfg["r_perda_bola"],
                          enxame=cfg["r_enxame"], enxame_fase=cfg["r_enxame_fase"],
                          passe_errado=cfg["r_passe_errado"], espaco=cfg["r_espaco"], passe=cfg["r_passe"],
                          drible=cfg["r_drible"], gol_jogada=cfg["r_gol_jogada"])
    amb = Ambiente(ConfigAmbiente(agentes=cfg["agentes"], n_envs=cfg["n_envs"], threads=cfg["threads"],
                                  device=cfg["device"], seed=cfg["seed"], frac_selfplay=cfg["frac_selfplay"],
                                  frac_template=cfg["frac_template"], frac_estatua=cfg["frac_estatua"],
                                  frac_aleatorio=cfg["frac_aleatorio"],
                                  dificuldade_ia=cfg["dificuldade_ia"], obs_versao=cfg["obs_versao"],
                                  frac_espelho=cfg["frac_espelho"], frac_grf=cfg["frac_grf"],
                                  adversarios_grf=cfg["adversarios_grf"], memoria=cfg["memoria"], recompensa=rc))
    dev = amb.dev
    if cfg["memoria"] and cfg["fim"] == "bootstrap":
        raise SystemExit("memoria com fim=bootstrap não está implementado")
    usa_aux = cfg["aux_adv"] > 0
    n_aux = len(amb.classes_adv) if usa_aux else 0
    mem_nova = False                     # rede ampliada agora: a normalização da memória sai do primeiro rollout
    if cfg["init"]:
        modelo = carrega(cfg["init"]).to(dev)
        c0 = modelo.config
        quer_mem = DIM_MEM if cfg["memoria"] else 0
        if c0.get("dim_mem", 0) not in (0, quer_mem):
            raise SystemExit(f"init com dim_mem={c0.get('dim_mem')} e esta memória tem {quer_mem}")
        if c0.get("dim_mem", 0) and not cfg["memoria"]:
            raise SystemExit("o init tem memória: use memoria=true")
        if (cfg["memoria"] and not c0.get("dim_mem")) or (usa_aux and c0.get("classes_aux") != amb.classes_adv):
            mem_nova = cfg["memoria"] and not c0.get("dim_mem")
            modelo = amplia(modelo, quer_mem, n_aux, amb.classes_adv if usa_aux else None)
            print(f"[{cfg['nome']}] rede ampliada: memória {quer_mem} entradas (pesos zero), cabeça auxiliar "
                  f"{n_aux} classes {amb.classes_adv if usa_aux else ''}", flush=True)
        ag_init = (torch.load(cfg["init"], map_location="cpu", weights_only=False).get("cfg") or {}).get("agentes")
        if ag_init is not None and ag_init != cfg["agentes"]:
            print(f"[{cfg['nome']}] AVISO: o init foi treinado com agentes={ag_init} e este run usa "
                  f"agentes={cfg['agentes']}", flush=True)
    else:
        modelo = AtorCritico(dim_obs=DIM_POR_VERSAO[cfg["obs_versao"]], ocultas=cfg["ocultas"],
                             ativacao=cfg["ativacao"], normalizar=cfg["normalizar"],
                             dim_mem=DIM_MEM if cfg["memoria"] else 0, n_aux=n_aux,
                             classes_aux=amb.classes_adv if usa_aux else None).to(dev)
    if modelo.config["dim_obs"] != DIM_POR_VERSAO[cfg["obs_versao"]]:
        raise SystemExit(f"init com dim_obs={modelo.config['dim_obs']} mas obs_versao={cfg['obs_versao']}")
    ref = copy.deepcopy(modelo).requires_grad_(False) if cfg["kl_ref"] > 0 else None
    # Professor (GRF MARL): nos primeiros `destilar_passos`, a loss é só KL(professor || aluno) nos estados que
    # o ALUNO visita (DAgger, Ross et al. 2011: com prob. beta_dagger, que cai a zero na metade da fase, a
    # partida joga a ação do professor), mais o crítico; depois, PPO com `kl_prof` decaindo em `kl_prof_passos`.
    # Nas partidas espelhadas o alvo é a distribuição do professor no mundo real, refletida para o aluno.
    # O professor pode ser também uma rede NOSSA (.pt): uma rede maior ou com outra observação aprende a jogar como
    # o campeão antes do PPO (DIARIO, 10/11).
    prof = None
    if cfg["professor"]:
        from treino.espelho import ACAO_ESPELHO
        if str(cfg["professor"]).endswith(".pt"):
            prof = ProfessorRede(cfg["professor"], amb, A=cfg["agentes"], device=dev)
        else:
            from treino.grf_marl import PoliticaGRF
            prof = PoliticaGRF(cfg["professor"], device=str(dev))
        perm_esp = torch.tensor(ACAO_ESPELHO, device=dev)
    opt = torch.optim.Adam(modelo.parameters(), lr=cfg["lr"], eps=1e-5)

    E, A, T = cfg["n_envs"], cfg["agentes"], cfg["T"]
    por_update = E * T
    n_updates = max(1, cfg["passos_totais"] // por_update)
    pool = []
    adv_proprio = None
    if cfg["frac_selfplay"] > 0:
        pool.append(copy.deepcopy(modelo.state_dict()))
        adv_proprio = copy.deepcopy(modelo).requires_grad_(False)
        amb.set_adversario(adv_proprio)
    nome_de = lambda c: f"{os.path.basename(os.path.dirname(os.path.abspath(c)))}/{os.path.splitext(os.path.basename(c))[0]}"
    fixos = [(nome_de(c), carrega(c).to(dev).eval().requires_grad_(False)) for c in (cfg["pool_fixos"] or [])]
    if fixos and cfg["frac_selfplay"] <= 0:
        raise SystemExit("pool_fixos exige frac_selfplay > 0 (é a fração do lote que joga contra redes)")
    contra = [(nome_de(c).split("/")[0], carrega(c).to(dev).eval(), agentes_do_treino(c))   # cada rede com os
              for c in (cfg["avaliar_contra"] or [])]                                       # jogadores do treino dela
    if cfg["avaliar_grf"]:
        from treino.grf_marl import politica_externa

    u_ini, passos, melhor, t_treino, t_aval_total = 1, 0, -math.inf, 0.0, 0.0
    caminho_ret = os.path.join(pasta, "retomada.pt")
    retomando = bool(cfg["retomar"]) and os.path.exists(caminho_ret)
    if retomando:
        st = torch.load(caminho_ret, map_location=dev, weights_only=False)
        modelo.load_state_dict(st["modelo"]); opt.load_state_dict(st["opt"])
        u_ini, passos, melhor = st["u"] + 1, st["passos"], st["melhor"]
        t_treino, t_aval_total = st["t_treino"], st["t_aval_total"]
        if pool:
            pool[:] = st["pool"]
        # o retomada.pt é carregado no device do treino, e o estado do gerador do torch tem de voltar para a CPU (na GPU,
        # sem o .cpu(), a retomada quebrava: "RNG state must be a torch.ByteTensor", job 239)
        random.setstate(st["random"]); torch.set_rng_state(st["torch_rng"].cpu())
        mem_nova = False
        print(f"[{cfg['nome']}] retomando do update {st['u']} ({passos:,} passos)", flush=True)

    t_ini = time.perf_counter()
    obs = amb.escalonar(politica=None) if cfg["escalonar"] else amb.reset()
    t_escalonar = time.perf_counter() - t_ini
    if cfg["normalizar"] and not cfg["init"] and not retomando:
        modelo.norm.atualiza(obs)

    D = obs.shape[-1]
    b_obs = torch.zeros((T, E, A, D), device=dev)
    b_acao = torch.zeros((T, E, A), dtype=torch.long, device=dev)
    b_logp = torch.zeros((T, E, A), device=dev)
    b_val = torch.zeros((T, E, A), device=dev)
    b_rec = torch.zeros((T, E, A), device=dev)
    b_done = torch.zeros((T, E), dtype=torch.uint8, device=dev)
    b_vfin = torch.zeros((T, E, A), device=dev) if cfg["fim"] == "bootstrap" else None
    b_prof = torch.zeros((T, E, A, 19), device=dev) if prof is not None else None   # log-probs do professor

    modo = "a" if retomando else "w"
    f_prog = open(os.path.join(pasta, "progresso.csv"), modo, newline="", encoding="utf-8")
    w_prog = None
    f_aval = open(os.path.join(pasta, "avaliacao.csv"), modo, newline="", encoding="utf-8")
    w_aval = None
    print(f"[{cfg['nome']}] {n_updates} updates de {por_update:,} passos de ambiente "
          f"({por_update * A:,} amostras); escalonar levou {t_escalonar:.0f}s", flush=True)

    # Memória da GPU (a placa inteira, como o nvidia-smi: inclui o cuju, que não passa pelo alocador do
    # torch, e outros processos). No Windows/WSL2 o excedente transborda para a RAM sem erro e tudo fica
    # ~10× mais lento, então o pico vai para o resumo.json e o aviso sai no log.
    na_gpu = torch.device(dev).type == "cuda"
    mem_pico, mem_total, avisou_mem = 0.0, 0.0, False

    # Avaliação: 64 partidas é lote pequeno, e na GPU cada passo do cuju custa quase o mesmo com 64 ou
    # com 1.024 partidas (~0,1 s). As 3 avaliações (det, est, template) levavam ~10 min por vez na
    # 5070 Ti, 2/3 do tempo de um run de 100M (DIARIO, 02/11). Na CPU, o lote pequeno é rápido.
    dev_aval = torch.device("cpu") if na_gpu and cfg["avaliar_na_cpu"] else torch.device(dev)
    contra_aval = [(n, copy.deepcopy(m).to(dev_aval), ag) for n, m, ag in contra]
    grf_aval = [(os.path.basename(p.rstrip("/")), politica_externa(p, device=str(dev_aval))) for p in (cfg["avaliar_grf"] or [])]

    def mede_mem():
        nonlocal mem_pico, mem_total, avisou_mem
        if not na_gpu:
            return
        livre, total = torch.cuda.mem_get_info()
        mem_pico, mem_total = max(mem_pico, (total - livre) / 2**30), total / 2**30
        if livre < 0.03 * total and not avisou_mem:
            avisou_mem = True
            print(f"[{cfg['nome']}] AVISO: GPU com {mem_pico:.1f} de {mem_total:.1f} GiB ocupados. No Windows/WSL2 "
                  f"o excedente vai para a RAM e o treino fica ~10x mais lento: reduza n_envs.", flush=True)

    for u in range(u_ini, n_updates + 1):
        t0 = time.perf_counter()
        frac = (u - 1) / n_updates
        lr = cfg["lr"] + (cfg["lr_final"] - cfg["lr"]) * frac
        for g in opt.param_groups:
            g["lr"] = lr
        ent = cfg["ent"] if cfg["ent_final"] is None else cfg["ent"] + (cfg["ent_final"] - cfg["ent"]) * frac
        beta_kl = 0.0
        if ref is not None and cfg["kl_passos"] > 0:
            beta_kl = cfg["kl_ref"] * max(0.0, 1.0 - passos / cfg["kl_passos"])
        destilando = prof is not None and passos < cfg["destilar_passos"]
        beta_dagger = (cfg["dagger_ini"] * max(0.0, 1.0 - passos / (0.5 * cfg["destilar_passos"]))
                       if destilando else 0.0)
        beta_prof = (cfg["kl_prof"] * max(0.0, 1.0 - passos / cfg["kl_prof_passos"])
                     if prof is not None and not destilando and cfg["kl_prof_passos"] > 0 else 0.0)
        usa_prof = destilando or beta_prof > 0 or (prof is not None and bool(cfg["medir_prof"]))

        # adversário do self-play: uma rede fixa de outro run (prob. pool_p_fixos) ou um snapshot
        # próprio (o mais recente com prob. pool_p_ultimo, senão um antigo)
        adv_nome = None
        if fixos and random.random() < cfg["pool_p_fixos"]:
            adv_nome, m_adv = random.choice(fixos)
            amb.set_adversario(m_adv, deterministico=cfg["pool_fixos_det"], parado_max=30)
        elif pool:
            i_sd = len(pool) - 1 if random.random() < cfg["pool_p_ultimo"] else random.randrange(len(pool))
            adv_proprio.load_state_dict(pool[i_sd])
            amb.set_adversario(adv_proprio)
            adv_nome = f"proprio_{i_sd}"

        # ---------------- rollout
        n_partidas_antes = len(amb.partidas)
        r_soma = torch.zeros((), device=dev)
        modelo.eval()
        for t in range(T):
            with torch.no_grad():
                logits, v = modelo(obs)
                dist = torch.distributions.Categorical(logits=logits)
                acao = dist.sample()
                if usa_prof:
                    lg_p = prof.logits({k: x[:, :A] for k, x in amb._raw.items()})
                    if amb.n_espelho:       # o aluno vê o mundo espelhado: o alvo também
                        lg_p = torch.where(amb.espelho[:, None, None], lg_p[..., perm_esp], lg_p)
                    b_prof[t] = F.log_softmax(lg_p, -1)
                    if beta_dagger > 0:     # DAgger: parte das partidas joga a ação do professor
                        joga_prof = torch.rand(E, device=dev) < beta_dagger
                        acao = torch.where(joga_prof[:, None], lg_p.argmax(-1), acao)
                b_obs[t] = obs; b_acao[t] = acao; b_logp[t] = dist.log_prob(acao); b_val[t] = v
            obs, r, done, info = amb.step(acao)
            if usa_prof and bool(done.any()):
                prof.reiniciar(done.bool())
            b_rec[t] = r; b_done[t] = done
            r_soma += r.sum()
            if b_vfin is not None:
                if bool(done.any()):
                    with torch.no_grad():
                        b_vfin[t] = modelo.valor(amb.obs_final(info))
                else:
                    b_vfin[t].zero_()
        with torch.no_grad():
            v_ult = modelo.valor(obs)
        t_rollout = time.perf_counter() - t0
        if mem_nova:
            # Rede recém-ampliada: média e variância das entradas da memória vêm deste rollout. Os pesos delas
            # ainda são zero, então logp e valor do rollout não mudam. Depois, a NormCorrente segue como sempre.
            d0 = modelo.config["dim_obs"]
            xm = b_obs[..., d0:].reshape(-1, D - d0)
            modelo.norm.media[d0:] = xm.mean(0)
            modelo.norm.var[d0:] = xm.var(0, unbiased=False).clamp(min=1e-5)
            mem_nova = False

        vant, retornos = gae(b_rec, b_val, b_done, v_ult, cfg["gamma"], cfg["lam"], b_vfin)

        # ---------------- otimização
        modelo.train()
        X = b_obs.reshape(-1, D); Y = b_acao.reshape(-1); LP = b_logp.reshape(-1)
        LPP = b_prof.reshape(-1, 19) if usa_prof else None
        ADV = vant.reshape(-1); RET = retornos.reshape(-1); VAL = b_val.reshape(-1)
        ROT = amb.rotulo_adv[None, :, None].expand(T, E, A).reshape(-1) if usa_aux else None
        N = X.shape[0]
        mb = N // cfg["minibatches"]
        so_critico = u <= cfg["aquecer_critico"]
        stats = dict(pg=0.0, vf=0.0, ent=0.0, kl=0.0, clipfrac=0.0, kl_ref=0.0, grad_norm=0.0,
                     kl_prof=0.0, acerto_prof=0.0, aux_ce=0.0, aux_acerto=0.0)
        n_mb = 0
        parar = False
        for _ in range(cfg["epocas"]):
            perm = torch.randperm(N, device=dev)
            for i in range(0, N - mb + 1, mb):
                idx = perm[i:i + mb]
                if usa_aux:
                    logits, v, lg_aux = modelo.tudo(X[idx])
                else:
                    logits, v = modelo(X[idx])
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(Y[idx])
                razao = torch.exp(lp - LP[idx])
                adv = ADV[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                pg = -torch.min(razao * adv, razao.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * adv).mean()
                if cfg["clip_valor"]:
                    v_clip = VAL[idx] + (v - VAL[idx]).clamp(-cfg["clip_valor"], cfg["clip_valor"])
                    vf = 0.5 * torch.max((v - RET[idx]) ** 2, (v_clip - RET[idx]) ** 2).mean()
                else:
                    vf = 0.5 * ((v - RET[idx]) ** 2).mean()
                entropia = dist.entropy().mean()
                if usa_prof:
                    lpp = LPP[idx]
                    klp = (lpp.exp() * (lpp - F.log_softmax(logits, -1))).sum(-1).mean()
                    stats["kl_prof"] += float(klp.detach())
                    stats["acerto_prof"] += float((logits.argmax(-1) == lpp.argmax(-1)).float().mean())
                if destilando:
                    perda = klp + cfg["vf"] * vf
                elif so_critico:
                    perda = cfg["vf"] * vf
                else:
                    perda = pg + cfg["vf"] * vf - ent * entropia
                    if beta_kl > 0:
                        with torch.no_grad():
                            lr_ref = F.log_softmax(ref.logits(X[idx]), -1)
                        klr = (lr_ref.exp() * (lr_ref - F.log_softmax(logits, -1))).sum(-1).mean()
                        perda = perda + beta_kl * klr
                        stats["kl_ref"] += float(klr)
                    if beta_prof > 0:
                        perda = perda + beta_prof * klp
                if usa_aux:
                    rot = ROT[idx]
                    rotulado = rot >= 0
                    if bool(rotulado.any()):
                        ce_aux = F.cross_entropy(lg_aux[rotulado], rot[rotulado])
                        stats["aux_ce"] += float(ce_aux.detach())
                        stats["aux_acerto"] += float((lg_aux[rotulado].argmax(-1) == rot[rotulado]).float().mean())
                        if not so_critico:
                            perda = perda + cfg["aux_adv"] * ce_aux
                opt.zero_grad(set_to_none=True)
                perda.backward()
                # norma ANTES do corte em max_grad: picos mostram updates instáveis (ex.: a taxa de
                # aprendizado que volta a 3e-4 numa fase 2, ou a saída da imitação no PPO)
                stats["grad_norm"] += float(torch.nn.utils.clip_grad_norm_(modelo.parameters(), cfg["max_grad"]))
                opt.step()
                with torch.no_grad():
                    lr_ = lp - LP[idx]
                    kl = float(((razao - 1) - lr_).mean())
                stats["pg"] += pg.item(); stats["vf"] += vf.item(); stats["ent"] += entropia.item()
                stats["kl"] += kl; stats["clipfrac"] += float(((razao - 1).abs() > cfg["clip"]).float().mean())
                n_mb += 1
                if cfg["alvo_kl"] and kl > 1.5 * cfg["alvo_kl"]:
                    parar = True
                    break
            if parar:
                break
        if cfg["normalizar"]:
            modelo.norm.atualiza(b_obs)   # só depois do update: logp do rollout e do update usam a mesma norma

        passos += por_update
        dt = time.perf_counter() - t0
        t_treino += dt
        for k in stats:
            stats[k] /= max(n_mb, 1)
        var_y = RET.var()
        ev = float(1 - (RET - VAL).var() / (var_y + 1e-8))
        novas = amb.partidas[n_partidas_antes:]
        linha = dict(update=u, passos=passos, minutos=t_treino / 60, sps=por_update / dt,
                     sps_rollout=por_update / t_rollout, lr=lr, ent_coef=ent, beta_kl=beta_kl,
                     destilando=int(destilando), beta_dagger=beta_dagger, beta_prof=beta_prof,
                     recompensa_por_passo=float(r_soma) / (por_update * A), explained_var=ev,
                     partidas=len(novas), adversario_selfplay=adv_nome,
                     gols_pro=(sum(x[0] for x in novas if not x[2]) / max(1, sum(1 for x in novas if not x[2]))) if novas else float("nan"),
                     gols_contra=(sum(x[1] for x in novas if not x[2]) / max(1, sum(1 for x in novas if not x[2]))) if novas else float("nan"),
                     **stats)
        if w_prog is None:
            campos = list(linha)
            if f_prog.tell() > 0:   # run retomado: mantém o cabeçalho do CSV que já existe
                with open(os.path.join(pasta, "progresso.csv"), encoding="utf-8") as f_cab:
                    campos = next(csv.reader(f_cab), campos)
            w_prog = csv.DictWriter(f_prog, fieldnames=campos, extrasaction="ignore", restval="")
            if f_prog.tell() == 0:
                w_prog.writeheader()
        w_prog.writerow(linha); f_prog.flush()
        if wb:
            wb.log(linha, step=passos)
        mede_mem()
        if u % 5 == 0 or u == u_ini:
            print(f"[{cfg['nome']}] u{u}/{n_updates} {passos/1e6:.1f}M passos {t_treino/60:.1f}min "
                  f"sps={linha['sps']:.0f} r/passo={linha['recompensa_por_passo']:.4f} ent={stats['ent']:.2f} "
                  f"kl={stats['kl']:.4f} ev={ev:.2f} gols(IA)={linha['gols_pro']:.2f}-{linha['gols_contra']:.2f}"
                  + (f" kl_prof={stats['kl_prof']:.3f} acerto_prof={stats['acerto_prof']:.0%}" if usa_prof else "")
                  + (f" aux_ce={stats['aux_ce']:.3f} aux_acerto={stats['aux_acerto']:.0%}" if usa_aux else "")
                  + (f" gpu={mem_pico:.1f}/{mem_total:.0f}GiB" if na_gpu else ""), flush=True)

        # ---------------- self-play: snapshot no pool
        if pool and u % cfg["pool_cada"] == 0:
            pool.append(copy.deepcopy(modelo.state_dict()))
            pool[:] = pool[-cfg["pool_max"]:]

        # ---------------- avaliação e checkpoints
        if u % cfg["avaliar_cada"] == 0 or u == n_updates:
            ta = time.perf_counter()
            m_aval = copy.deepcopy(modelo).to(dev_aval) if dev_aval != torch.device(dev) else modelo
            res = avaliar(m_aval, cfg["partidas_avaliacao"], A, threads=cfg["threads"])
            res_e = avaliar(m_aval, cfg["partidas_avaliacao"], A, threads=cfg["threads"], deterministico=False)
            res_t = (avaliar(m_aval, cfg["partidas_avaliacao"], A, threads=cfg["threads"], adversario="template")
                     if cfg["avaliar_template"] else {})
            res_vs = {n: avaliar(m_aval, cfg["partidas_avaliacao"], A, threads=cfg["threads"], adversario=m,
                                 agentes_adv=ag) for n, m, ag in contra_aval}
            res_vs.update({n: avaliar(m_aval, cfg["partidas_avaliacao"], A, threads=cfg["threads"], adversario=pg_)
                           for n, pg_ in grf_aval})
            t_aval_total += time.perf_counter() - ta
            mede_mem()                            # a avaliação cria um segundo lote na mesma GPU
            la = dict(update=u, passos=passos, minutos=t_treino / 60,
                      **{f"det_{k}": v for k, v in so_escalares(res).items()},
                      **{f"est_{k}": v for k, v in so_escalares(res_e).items()},
                      **{f"tpl_{k}": v for k, v in so_escalares(res_t).items()},
                      **{f"vs_{n}_{k}": v for n, r in res_vs.items() for k, v in so_escalares(r).items()
                         if k in ("saldo", "gols_pro", "gols_contra", "posse_nossa", "enxame", "enxame_com_bola",
                                  "enxame_sem_bola", "dist_companheiros_m", "passes_curtos", "bolas_longas",
                                  "dribles", "gols_com_passe")})
            if w_aval is None:
                campos = list(la)
                if f_aval.tell() > 0:   # run retomado: mantém o cabeçalho do CSV que já existe
                    with open(os.path.join(pasta, "avaliacao.csv"), encoding="utf-8") as f_cab:
                        campos = next(csv.reader(f_cab), campos)
                w_aval = csv.DictWriter(f_aval, fieldnames=campos, extrasaction="ignore", restval="")
                if f_aval.tell() == 0:
                    w_aval.writeheader()
            w_aval.writerow(la); f_aval.flush()
            if wb:
                wb.log({f"aval/{k}": v for k, v in la.items()}, step=passos)
            print(f"[{cfg['nome']}] AVALIAÇÃO u{u}: det saldo={res['saldo']:+.2f} ({res['gols_pro']:.2f}-{res['gols_contra']:.2f}, "
                  f"V{res['vitorias']} E{res['empates']} D{res['derrotas']}) | est saldo={res_e['saldo']:+.2f} "
                  f"({res_e['gols_pro']:.2f}-{res_e['gols_contra']:.2f})"
                  + (f" | x template saldo={res_t['saldo']:+.2f}" if res_t else "")
                  + "".join(f" | x {n} {r['saldo']:+.2f}" for n, r in res_vs.items())
                  + f" | posse {res['posse_nossa']:.0%}x{res['posse_deles']:.0%} disputa {res['disputa']:.0%}"
                  + f" pressionamos {res['pressao_deles']:.0%} trocas {res['trocas_posse']:.0f}"
                  + f" parada-deles {res['parada_deles']:.0%}"
                  + f" | enxame {res['enxame']:.0%} papéis {res['amplitude_papeis']:.2f}"
                  + f" passes {res['passes_tentados']:.1f} ({res['passes_certos']:.0%} certos)", flush=True)
            s_ia = max(res["saldo"], res_e["saldo"])
            s_grf = (sum(res_vs[n]["saldo"] for n, _ in grf_aval) / len(grf_aval)) if grf_aval else s_ia
            criterio = {"ia": s_ia, "template": res_t.get("saldo", s_ia),
                        "soma": s_ia + res_t.get("saldo", 0.0), "grf": s_grf}[cfg["criterio_melhor"]]
            if criterio > melhor:
                melhor = criterio
                salva(modelo, os.path.join(pasta, "melhor.pt"), cfg=cfg, passos=passos, aval=la)
        if u % cfg["ckpt_cada"] == 0:
            salva(modelo, os.path.join(pasta, f"ckpt_{passos // 1_000_000:04d}M.pt"), cfg=cfg, passos=passos)
            torch.save(dict(modelo=modelo.state_dict(), opt=opt.state_dict(), u=u, passos=passos, melhor=melhor,
                            t_treino=t_treino, t_aval_total=t_aval_total, pool=pool, random=random.getstate(),
                            torch_rng=torch.get_rng_state()), caminho_ret + ".tmp")
            os.replace(caminho_ret + ".tmp", caminho_ret)   # escrita atômica: queda no meio não corrompe
        if cfg["limite_minutos"] and t_treino / 60 > cfg["limite_minutos"]:
            print(f"[{cfg['nome']}] limite de tempo atingido", flush=True)
            break

    salva(modelo, os.path.join(pasta, "final.pt"), cfg=cfg, passos=passos)
    resumo = dict(nome=cfg["nome"], passos=passos, minutos_treino=t_treino / 60,
                  minutos_avaliacao=t_aval_total / 60, segundos_escalonar=t_escalonar,
                  sps_medio=passos / max(t_treino, 1e-9), melhor_saldo=melhor,
                  **(dict(mem_gpu_pico_gib=round(mem_pico, 2), mem_gpu_total_gib=round(mem_total, 2)) if na_gpu else {}))
    with open(os.path.join(pasta, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2)
    print(f"[{cfg['nome']}] FIM {resumo}", flush=True)
    if wb:
        wb.summary.update(resumo)
        wb.finish()
    amb.close()


if __name__ == "__main__":
    main()
