"""Testes de consistência que protegem contra "funciona no treino, lixo no torneio".

    python -m treino.testes

1. obs_np (submissão, numpy, dict do GRF) == obs_torch (treino, cuju em lote), bit a bit,
   inclusive para agentes da direita (visão espelhada) e com ações aleatórias por ~600 passos.
2. obs_de_estado (o que o planejador do modelo de mundo reconstrói) == obs real.
3. Memória da partida: a do agent.py (numpy, um dict por passo) == a do treino (torch, em lote), bit a bit, dos
   dois lados; os sinais não mudam no espelho de cima para baixo; a rede ampliada com memória joga igual à original.
4. Omega Student em lote (treino/omega.py) == as entradas do numpy do André, bit a bit (só se teams/omega_aluno
   existir: o modelo dele fica fora do git).
5. Penalidade de enxame do ambiente (b12) == uma contagem à parte em numpy, com o último time com a bola seguido
   partida a partida, nas fases "sempre" e "ataque".
6. Os termos da b13 (passe errado, pares colados e passe curto certo) == uma contagem à parte em numpy, partida a partida.
7. Os termos do r8 (drible e gol de jogada) == uma contagem à parte em numpy, partida a partida, com o nosso time jogando
   como o template (que conduz e chuta) e 10% de ações aleatórias (que trazem os passes), contra estátuas.
"""
import numpy as np
import torch
import cuju

from treino.features import obs_np, obs_torch, raw_para_dicts, DIM_POR_VERSAO


def testa_features(passos: int = 600, E: int = 4, versao: int = 1):
    with cuju.BatchEnvironment("5_vs_5_l4_r4", environment_count=E, device="cpu", with_raw=True, seed=7) as b:
        b.reset()
        g = torch.Generator().manual_seed(0)
        piores = 0.0
        for t in range(passos):
            obs, _, _, _ = b.step(torch.randint(0, 19, (E, b.agents), dtype=torch.int32, generator=g))
            raw = b.raw()
            ft = obs_torch(obs, raw, versao)
            assert ft.shape[-1] == DIM_POR_VERSAO[versao]
            if t % 37 == 0:
                for e in range(E):
                    for a in range(b.agents):
                        fn = obs_np(raw_para_dicts(raw, e, a), versao)
                        dif = float(np.abs(fn - ft[e, a].numpy()).max())
                        piores = max(piores, dif)
        assert piores == 0.0, f"obs_np difere de obs_torch: {piores}"
    print(f"features v{versao} ok: obs_np == obs_torch bit a bit em {passos} passos, {E} envs x 8 agentes")


def testa_espelho_v3(passos: int = 200, E: int = 2):
    """Na obs_v3, espelhar a observação = a observação do jogo espelhado (y -> -y no dict bruto)."""
    from treino.espelho import espelhar_obs
    with cuju.BatchEnvironment("5_vs_5_l4_r4", environment_count=E, device="cpu", with_raw=True, seed=17) as b:
        b.reset()
        g = torch.Generator().manual_seed(5)
        pior = 0.0
        for t in range(passos):
            obs, _, _, _ = b.step(torch.randint(0, 19, (E, b.agents), dtype=torch.int32, generator=g))
            if t % 20:
                continue
            raw = b.raw()
            esp = {k: v.clone() for k, v in raw.items()}
            for k in ("left_team", "right_team", "left_team_direction", "right_team_direction", "ball",
                      "ball_direction"):
                esp[k][..., 1] = -esp[k][..., 1]
            f = obs_torch(obs, raw, 3)
            g3 = espelhar_obs(f)[..., 115:]                          # as partes fora do simple115 (que vem pronto)
            r3 = obs_torch(obs, esp, 3)[..., 115:]
            pior = max(pior, float((g3[..., 10:] - r3[..., 10:]).abs().max()))
        assert pior < 1e-6, f"obs_v3 espelhada difere do jogo espelhado: {pior}"
    print(f"espelho v3 ok: obs espelhada == obs do jogo espelhado (relógio, placar, ego e relativas) em {passos} passos")


def testa_obs_de_estado(passos: int = 200, E: int = 4):
    """A obs que o planejador monta a partir do estado global (treino/mundo.py) tem de ser a mesma
    que o simulador entrega — senão a política "imagina" num espaço diferente do que treinou."""
    from treino.mundo import estado, obs_de_estado
    with cuju.BatchEnvironment("5_vs_5_l4_r0", environment_count=E, device="cpu", with_raw=True, seed=11,
                               threads=1) as b:
        simple = b.reset()
        g = torch.Generator().manual_seed(1)
        pior = 0.0
        for _ in range(passos):
            simple, _, _, _ = b.step(torch.randint(0, 19, (E, 4), dtype=torch.int32, generator=g))
            raw = b.raw()
            real = obs_torch(simple, raw)
            c, d, m = estado(raw)
            placar = raw["score"][:, 0].float()
            rec = obs_de_estado(c, d, m, raw["active"].long(), real[..., 115:125], raw["steps_left"][:, 0],
                                placar[:, 0] - placar[:, 1])
            pior = max(pior, float((rec - real).abs().max()))
        assert pior == 0.0, f"obs_de_estado difere da obs real: {pior}"
    print(f"obs_de_estado ok: reconstrução == obs real em {passos} passos")


def testa_memoria(passos: int = 700, E: int = 3):
    from treino.memoria import MemoriaLote, alfas_np, sinais_np, sinais_torch
    alfas = alfas_np()
    with cuju.BatchEnvironment("5_vs_5_l4_r4", environment_count=E, device="cpu", with_raw=True, seed=5) as b:
        b.reset()
        g = torch.Generator().manual_seed(2)
        lotes = {c: MemoriaLote(E, "cpu") for c in (0, 4)}
        np_m = {(e, c): np.zeros((len(alfas), sinais_np(raw_para_dicts(b.raw(), 0, 0)).shape[0]), np.float32)
                for e in range(E) for c in (0, 4)}
        pior, pior_esp = 0.0, 0.0
        for t in range(passos):
            raw = b.raw()
            for c, mem in lotes.items():
                mem.atualiza(raw, c)
                for e in range(E):
                    a = np.maximum(alfas, np.float32(1.0) / np.float32(t + 1))
                    m = np_m[(e, c)]
                    np_m[(e, c)] = m + a[:, None] * (sinais_np(raw_para_dicts(raw, e, c))[None, :] - m)
                if t % 25 == 0:
                    for e in range(E):
                        pior = max(pior, float(np.abs(np_m[(e, c)].reshape(-1) - mem.vetor()[e].numpy()).max()))
            if t % 50 == 0:     # espelho: y -> -y em tudo o que tem y
                esp = {k: v.clone() for k, v in raw.items()}
                for k in ("ball", "ball_direction", "left_team", "right_team", "left_team_direction",
                          "right_team_direction"):
                    esp[k][..., 1] = -esp[k][..., 1]
                pior_esp = max(pior_esp, float((sinais_torch(esp, 0) - sinais_torch(raw, 0)).abs().max()))
            b.step(torch.randint(0, 19, (E, b.agents), dtype=torch.int32, generator=g))
        assert pior == 0.0, f"memória numpy difere da torch: {pior}"
        assert pior_esp == 0.0, f"os sinais mudam no espelho: {pior_esp}"
    print(f"memória ok: numpy == torch bit a bit em {passos} passos, {E} envs x 2 times; sinais iguais no espelho")


def testa_rede_ampliada():
    from treino.memoria import DIM_MEM
    from treino.rede import AtorCritico, amplia
    torch.manual_seed(0)
    base = AtorCritico(dim_obs=141)
    base.norm.atualiza(torch.randn(500, 141) * 3 + 1)
    nova = amplia(base, DIM_MEM, n_aux=5, classes_aux=list("abcde"))
    x = torch.randn(64, 141)
    xm = torch.cat([x, torch.randn(64, DIM_MEM) * 10], -1)
    with torch.no_grad():
        lg0, v0 = base(x)
        lg1, v1, aux = nova.tudo(xm)
    # Os pesos novos são zero, mas a camada mais larga muda a ordem das somas do matmul: no Mac sai bit a bit, no
    # x86 do LAB150 a diferença foi de 4e-9 nos logits e 2e-7 no valor (job 233). A política é a mesma.
    dif = max(float((lg0 - lg1).abs().max()), float((v0 - v1).abs().max()))
    assert dif < 1e-5 and torch.equal(lg0.argmax(-1), lg1.argmax(-1)) and aux.shape == (64, 5), \
        f"a rede ampliada mudou a política (diferença {dif:.1e})"
    print(f"rede ampliada ok: com memória e cabeça auxiliar, mesma ação e logits/valor iguais aos da original "
          f"(diferença máxima {dif:.1e})")


def testa_omega(pasta: str = "teams/omega_aluno", passos: int = 300, E: int = 2):
    import importlib.util
    import os
    if not os.path.exists(os.path.join(pasta, "student_agent.py")):
        print(f"omega: {pasta} não existe nesta máquina (fica fora do git), teste pulado")
        return
    from treino.omega import DEFASAGENS, PoliticaOmega
    spec = importlib.util.spec_from_file_location("omega_student_agent_ref", os.path.join(pasta, "student_agent.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)            # numpy puro (lido antes de rodar)
    with cuju.BatchEnvironment("5_vs_5_l4_r4", environment_count=E, device="cpu", with_raw=True, seed=13) as b:
        b.reset()
        g = torch.Generator().manual_seed(3)
        lados = {c: (PoliticaOmega(pasta), [[] for _ in range(E)]) for c in (0, 4)}
        pior = 0.0
        for t in range(passos):
            raw = b.raw()
            for c, (pol, estados) in lados.items():
                sub = {k: v[:, c:c + 4] for k, v in raw.items()}
                x, ordem = pol.entradas(sub)
                for e in range(E):
                    obs = [raw_para_dicts(raw, e, a) for a in range(c, c + 4)]
                    ordenadas = sorted(obs, key=lambda o: o["active"])
                    estados[e].append(ref.half(ref.team_state(ordenadas[0])))
                    passo = len(estados[e]) - 1
                    time = np.concatenate([estados[e][passo]] + [estados[e][max(passo - d, 0)] for d in DEFASAGENS])
                    camisas = ref.half(ref.shirt_views(ordenadas))
                    esperado = np.concatenate([np.broadcast_to(time, (4, len(time))), camisas], -1)
                    pior = max(pior, float(np.abs(esperado - x[e].numpy()).max()))
            b.step(torch.randint(0, 19, (E, b.agents), dtype=torch.int32, generator=g))
        assert pior == 0.0, f"entradas do Omega em lote diferem das do numpy dele: {pior}"
        # a ação volta para a coluna certa: logits por coluna == rede(entradas) da camisa daquela coluna
        pol = PoliticaOmega(pasta)
        sub = {k: v[:, 0:4] for k, v in b.raw().items()}
        x, ordem = PoliticaOmega(pasta).entradas(sub)
        lg = pol.logits(sub)
        for e in range(E):
            for k in range(4):
                assert torch.allclose(lg[e, ordem[e, k]], pol.rede(x[e, k]), atol=1e-5)
    print(f"omega ok: entradas em lote == numpy do André bit a bit em {passos} passos, {E} envs x 2 lados")


def testa_enxame(passos: int = 400, E: int = 6):
    from treino.ambiente import Ambiente, ConfigAmbiente, ConfigRecompensa
    from treino.avaliacao import ESCALA_M, ENXAME_M
    esc = np.array(ESCALA_M)
    for fase in ("sempre", "ataque"):
        amb = [Ambiente(ConfigAmbiente(agentes=4, n_envs=E, threads=1, seed=7, frac_aleatorio=0.5,
                                       recompensa=ConfigRecompensa(checkpoints=0.0, enxame=w, enxame_fase=fase)))
               for w in (0.0, 0.5)]
        for x in amb:
            x.reset()
        g = torch.Generator().manual_seed(1)
        ultimo, total = [-1] * E, 0.0
        for t in range(passos):
            acao = torch.randint(0, 19, (E, 4), generator=g)
            (_, r0, _, _), (_, r1, d, _) = (x.step(acao) for x in amb)
            raw = {k: v.cpu().numpy() for k, v in amb[1]._raw.items()}
            esperado = np.zeros(E)
            for e in range(E):
                if d[e]:
                    ultimo[e] = -1
                dono = int(raw["ball_owned_team"][e, 0])
                if dono >= 0:
                    ultimo[e] = dono
                if d[e]:
                    continue
                nos = raw["left_team"][e, 0, 1:] * esc
                perto = int((np.linalg.norm(nos - raw["ball"][e, 0, :2] * esc, axis=-1) < ENXAME_M).sum())
                if fase == "sempre" or ultimo[e] == 0:
                    esperado[e] = 0.5 * max(perto - 2, 0)
            assert np.allclose((r0 - r1).cpu().numpy(), esperado[:, None], atol=1e-6), (fase, t)
            total += esperado.sum()
        assert total > 0, f"enxame {fase}: nenhum passo penalizado, o teste não testou nada"
        for x in amb:
            x.close()
    print(f"enxame ok: penalidade do ambiente == contagem em numpy em {passos} passos, {E} envs, fases sempre e ataque")


def testa_b13(passos: int = 1500, E: int = 8):
    from treino.ambiente import (Ambiente, ConfigAmbiente, ConfigRecompensa, ESPACO_M, JANELA_CHUTE, LIVRE_M,
                                 PASSES_POR_POSSE)
    from treino.avaliacao import ESCALA_M, PASSE_MAX_M
    esc = np.array(ESCALA_M)
    contagem = {}
    for termo in ("passe_errado", "espaco", "passe"):
        amb = [Ambiente(ConfigAmbiente(agentes=4, n_envs=E, threads=1, seed=7, frac_aleatorio=0.5,
                                       recompensa=ConfigRecompensa(checkpoints=0.0, **{termo: w})))
               for w in (0.0, 0.5)]
        for x in amb:
            x.reset()
        copia = lambda: {k: v.cpu().numpy().copy() for k, v in amb[1]._raw.items()}
        raw = copia()
        posse, de, pos, livre, n_posse = [-1] * E, [-1] * E, [None] * E, [None] * E, [0] * E
        pedido, chute = [10 ** 6] * E, [False] * E
        g = torch.Generator().manual_seed(1)
        n = 0
        for t in range(passos):
            ant = raw
            acao = torch.randint(0, 19, (E, 4), generator=g)
            for e in range(E):      # o dono da bola, um dos nossos 4, pediu passe ou chute antes do passo?
                pediu = any(ant["ball_owned_team"][e, k] == 0 and ant["ball_owned_player"][e, k] == ant["active"][e, k]
                            and 9 <= int(acao[e, k]) <= 12 for k in range(4))
                pedido[e] = 0 if pediu else pedido[e] + 1
            (_, r0, _, _), (_, r1, d, info) = (x.step(acao) for x in amb)
            raw = copia()
            gol = info["score_reward"].cpu().numpy()
            esperado = np.zeros(E)
            for e in range(E):
                if d[e]:
                    posse[e], de[e], n_posse[e], pedido[e] = -1, -1, 0, 10 ** 6
                    continue
                dono, jog = int(raw["ball_owned_team"][e, 0]), int(raw["ball_owned_player"][e, 0])
                modo = int(raw["game_mode"][e, 0])
                if termo == "espaco":
                    nos = raw["left_team"][e, 0, 1:] * esc
                    pares = sum(np.linalg.norm(nos[i] - nos[j]) < ESPACO_M for i in range(4) for j in range(i + 1, 4))
                    esperado[e] = -0.5 * max(pares - 1, 0)
                    continue
                if dono >= 0:
                    posse[e] = dono
                if gol[e] != 0:
                    posse[e] = -1
                if posse[e] != 0:
                    n_posse[e] = 0
                d_ant, j_ant = int(ant["ball_owned_team"][e, 0]), int(ant["ball_owned_player"][e, 0])
                if d_ant == 0 and j_ant >= 1 and not (dono == 0 and jog == j_ant):
                    de[e], pos[e], chute[e] = j_ant, ant["ball"][e, 0, :2] * esc, pedido[e] <= JANELA_CHUTE
                    nos, eles = raw["left_team"][e, 0] * esc, raw["right_team"][e, 0] * esc
                    livre[e] = [min(np.linalg.norm(a - b) for b in eles) > LIVRE_M for a in nos]
                if de[e] >= 0 and (dono >= 0 or modo != 0 or gol[e] != 0):
                    if (dono == 0 and jog >= 1 and jog != de[e] and modo == 0 and gol[e] == 0
                            and np.linalg.norm(raw["ball"][e, 0, :2] * esc - pos[e]) <= PASSE_MAX_M
                            and livre[e][jog] and chute[e] and n_posse[e] < PASSES_POR_POSSE):
                        n_posse[e] += 1
                        esperado[e] = 0.5 if termo == "passe" else 0.0
                    if termo == "passe_errado" and dono == 1 and modo == 0 and gol[e] == 0 and chute[e]:
                        esperado[e] = -0.5
                    de[e] = -1
            assert np.allclose((r1 - r0).cpu().numpy(), esperado[:, None], atol=1e-5), (termo, t, (r1 - r0)[:, 0], esperado)
            n += int((esperado != 0).sum())
        assert n > 0, f"{termo}: nenhum passo pago, o teste não testou nada"
        contagem[termo] = n
        for x in amb:
            x.close()
    print(f"b13 ok: passe errado, pares colados e passe certo do ambiente == contagem em numpy em {passos} passos, {E} envs "
          f"(passos pagos: {contagem})")


def testa_r8(passos: int = 3000, E: int = 16):
    from treino.ambiente import Ambiente, ConfigAmbiente, ConfigRecompensa, DRIBLES_POR_POSSE, JANELA_CHUTE
    from treino.avaliacao import ESCALA_M, DRIBLE_ATRAS_M, DRIBLE_FRENTE_M, DRIBLE_LADO_M
    from treino.imitacao import acao_template
    esc = np.array(ESCALA_M)
    contagem = {}
    for termo in ("drible", "gol_jogada"):
        # contra estátuas, onde o template marca e o gol depois de um passe aparece
        amb = [Ambiente(ConfigAmbiente(agentes=4, n_envs=E, threads=1, seed=7, frac_estatua=1.0,
                                       recompensa=ConfigRecompensa(checkpoints=0.0, **{termo: w})))
               for w in (0.0, 0.5)]
        for x in amb:
            x.reset()
        copia = lambda: {k: v.cpu().numpy().copy() for k, v in amb[1]._raw.items()}
        raw = copia()
        posse, de, chute, pedido, completos = [-1] * E, [-1] * E, [False] * E, [10 ** 6] * E, [0] * E
        cond, frente, n_posse = [-1] * E, [set() for _ in range(E)], [0] * E
        g = torch.Generator().manual_seed(1)
        n = 0
        for t in range(passos):
            ant = raw
            tpl = acao_template({k: v[:, :4] for k, v in amb[1]._raw.items()}).long()
            sorteio = torch.randint(0, 19, (E, 4), generator=g)
            acao = torch.where(torch.rand((E, 4), generator=g) < 0.1, sorteio, tpl)
            for e in range(E):
                pediu = any(ant["ball_owned_team"][e, k] == 0 and ant["ball_owned_player"][e, k] == ant["active"][e, k]
                            and 9 <= int(acao[e, k]) <= 12 for k in range(4))
                pedido[e] = 0 if pediu else pedido[e] + 1
            (_, r0, _, _), (_, r1, d, info) = (x.step(acao) for x in amb)
            raw = copia()
            gol = info["score_reward"].cpu().numpy()
            esperado = np.zeros(E)
            for e in range(E):
                if d[e]:
                    posse[e], de[e], pedido[e], completos[e] = -1, -1, 10 ** 6, 0
                    cond[e], frente[e], n_posse[e] = -1, set(), 0
                    continue
                dono, jog = int(raw["ball_owned_team"][e, 0]), int(raw["ball_owned_player"][e, 0])
                modo = int(raw["game_mode"][e, 0])
                if termo == "gol_jogada" and gol[e] > 0 and completos[e] >= 1:
                    esperado[e] = 0.5
                if dono >= 0:
                    posse[e] = dono
                if gol[e] != 0:
                    posse[e] = -1
                # passe completo: a bola chutada por um de linha nosso chega a outro de linha nosso
                d_ant, j_ant = int(ant["ball_owned_team"][e, 0]), int(ant["ball_owned_player"][e, 0])
                if d_ant == 0 and j_ant >= 1 and not (dono == 0 and jog == j_ant):
                    de[e], chute[e] = j_ant, pedido[e] <= JANELA_CHUTE
                completo = 0
                if de[e] >= 0 and (dono >= 0 or modo != 0 or gol[e] != 0):
                    completo = int(dono == 0 and jog >= 1 and jog != de[e] and modo == 0 and gol[e] == 0 and chute[e])
                    de[e] = -1
                completos[e] = completos[e] + completo if posse[e] == 0 else 0
                # drible: a condução do mesmo jogador de linha nosso; a bola sem dono não a interrompe
                tem = dono == 0 and jog >= 1 and modo == 0
                mesmo = tem and jog == cond[e]
                if not (mesmo or (dono < 0 and modo == 0)):
                    frente[e] = set()
                    cond[e] = jog if tem else -1
                driblados = 0
                if tem:
                    p = raw["left_team"][e, 0, jog] * esc
                    for k in range(5):
                        q = raw["right_team"][e, 0, k] * esc
                        dx, dy = q[0] - p[0], abs(q[1] - p[1])
                        if dx < -DRIBLE_ATRAS_M:
                            if mesmo and k in frente[e]:
                                driblados += 1
                            frente[e].discard(k)
                        elif 0 < dx <= DRIBLE_FRENTE_M and dy <= DRIBLE_LADO_M:
                            frente[e].add(k)
                if posse[e] != 0:
                    n_posse[e] = 0
                paga = min(driblados, max(DRIBLES_POR_POSSE - n_posse[e], 0))
                n_posse[e] += paga
                if termo == "drible":
                    esperado[e] = 0.5 * paga
            assert np.allclose((r1 - r0).cpu().numpy(), esperado[:, None], atol=1e-5), (termo, t, (r1 - r0)[:, 0], esperado)
            n += int((esperado != 0).sum())
        assert n > 0, f"{termo}: nenhum passo pago, o teste não testou nada"
        contagem[termo] = n
        for x in amb:
            x.close()
    print(f"r8 ok: drible e gol de jogada do ambiente == contagem em numpy em {passos} passos, {E} envs "
          f"(passos pagos: {contagem})")


def testa_cruzamento():
    """A classe Cruzamento (treino/avaliacao.py, 27/11) em jogadas montadas à mão, sem o simulador. Partida 0: o 2 da
    esquerda cruza da ponta, o 3 domina na área e faz o gol. Partida 1: o 2 conduz da ponta para dentro da área, sem
    soltar para outro: não é cruzamento. Partida 2: a bola sai do meio, não da ponta. Partida 3: o 2 da direita cruza da
    ponta dele, com o x espelhado, e o 4 domina."""
    from treino.avaliacao import Cruzamento
    E = 4
    seq = [  # um passo por linha; em cada uma, (dono, jogador, (x, y) da bola) das partidas 0 a 3
        [(0, 2, (0.80, 0.35)), (0, 2, (0.80, 0.35)), (0, 2, (0.80, 0.00)), (1, 2, (-0.80, -0.35))],
        [(-1, -1, (0.82, 0.30)), (-1, -1, (0.80, 0.25)), (-1, -1, (0.82, 0.00)), (-1, -1, (-0.82, -0.20))],
        [(-1, -1, (0.84, 0.15)), (-1, -1, (0.80, 0.22)), (-1, -1, (0.84, 0.03)), (-1, -1, (-0.84, 0.00))],
        [(0, 3, (0.85, 0.05)), (0, 2, (0.80, 0.20)), (0, 3, (0.85, 0.05)), (1, 4, (-0.85, 0.05))],
    ]
    c = [Cruzamento(E, "cpu", 0), Cruzamento(E, "cpu", 1)]
    for passo in seq:
        dono = torch.tensor([d for d, _, _ in passo])[:, None]
        jog = torch.tensor([j for _, j, _ in passo])[:, None]
        bola = torch.tensor([[x, y, 0.0] for _, _, (x, y) in passo])[:, None]
        raw = {"ball_owned_team": dono, "ball_owned_player": jog, "game_mode": torch.zeros(E, 1, dtype=torch.long),
               "ball": bola}
        for k in c:
            k.passo(raw)
    sr = torch.tensor([1.0, 0.0, 0.0, 0.0])
    for k in c:
        k.gol(sr)
    got = [(float(k.total), float(k.certos), float(k.gols)) for k in c]
    assert got == [(1.0, 1.0, 1.0), (1.0, 1.0, 0.0)], got
    print(f"cruzamento ok: jogadas montadas à mão (nós: cruzamento, condução, bola do meio; eles: espelhado) -> {got}")


if __name__ == "__main__":
    testa_features(versao=1)
    testa_features(versao=2)
    testa_features(versao=3)
    testa_espelho_v3()
    testa_obs_de_estado()
    testa_memoria()
    testa_rede_ampliada()
    testa_omega()
    testa_enxame()
    testa_b13()
    testa_r8()
    testa_cruzamento()
