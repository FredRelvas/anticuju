# Dados versionados dos resultados

`runs/` fica fora do git. Aqui entra só o **mínimo** que sustenta uma figura ou tabela do relatório e
que o diário não substitui. Tentativas e números intermediários ficam registrados no
`experimentos/DIARIO.md`.

## `preparacao/` (Mac M4, 31/10/2026)

| Arquivo | Por que está aqui |
|---|---|
| `v0.pt` | o checkpoint do v0 (melhor do baseline B): o enunciado pede o agente final contra as versões anteriores dele |
| `A_ppo_zero_avaliacao.csv`, `B_bc_ppo_avaliacao.csv` | as curvas de "PPO do zero contra imitação + PPO" (saldo, gols e V/E/D a cada avaliação, contra a IA), para redesenhar a figura no relatório final |

Usar o v0 como adversário ou submissão: `python -m treino.exportar relatorio/dados/preparacao/v0.pt --saida teams/v0`.

## `b0_infra_5070ti/` (RTX 5070 Ti de um colaborador, 02/11/2026)

| Arquivo | Por que está aqui |
|---|---|
| `vazao.csv` | vazão crua do cuju e do treino PPO por `n_envs`, memória da GPU, custo do `escalonar` e da avaliação: a tabela de hardware e tempo do relatório |
| `paridade_avaliacao.csv` | a curva do PPO do zero com 4.096 × 64 na GPU, para comparar com `preparacao/A_ppo_zero_avaliacao.csv` (160 × 128 na CPU) |

## `b2_imitacao/` (LAB150 e Mac, 03–04/11/2026)

| Arquivo | Por que está aqui |
|---|---|
| `campeao_v2_s1.pt` | o campeão de 04/11 (até 05/11 no `my_team/`): imitar o template com `obs_v2` + 100M de PPO, 1 jogador, seed 1 (`b2_tpl_ppo1_v2_s1`). Vence o template por +3,02 ± 0,81 em 60 partidas na arena |
| `confronto_*.json`, `varredura_v1.json`, `analise_v2.json` | confrontos diretos e baselines de dificuldade no cuju (tabelas da seção 3) |
| `estatua_e_linha_fundo.json`, `v2_estatua_aleatorio.json` | os testes contra estátuas e time aleatório, e a tática estátua (DIARIO, 03/11) |

## `b2b_imitacao/` (LAB150, 05/11/2026)

| Arquivo | Por que está aqui |
|---|---|
| `campeao_1para4_s3.pt` | o campeão de 07/11 a 08/11: o 1→4 seed 3 (`b2b_v2_1para4_s3`), a mais robusta das 5 seeds contra a IA 1,0 (+5,39). Na arena, vence o template por +3,50 e o 1→4 s1 por +0,85 (20 partidas cada) |
| `campeao_1para4_s1.pt` | o campeão de 05/11 a 07/11: o `campeao_v2_s1` + 100M de PPO controlando os 4 jogadores (`b2b_v2_1para4_s1`). Na arena, vence o campeão anterior por +3,80 e o template por +2,90 por partida (20 partidas cada) |
| `confronto_1para4_x_fase2.json` | o confronto no cuju entre o 1→4 e o 1→1 (+100M com 1 jogador), que decidiu os 4 jogadores da liga |
| `varredura_*.json` | baselines de dificuldade (IA de 0,05 a 1,0, 64 partidas por ponto) das 5 seeds do 1→4, das 3 do 1→1, da liga, da receita v2 s1 e do `b1_gamma997` (DIARIO, 05/11) |

## `b3_selfplay/` (LAB150, 05/11/2026)

| Arquivo | Por que está aqui |
|---|---|
| `campeao_liga_s1.pt` | **o campeão** (08/11, no `my_team/`): a liga `b3_liga_s1`, que é a receita v2 s1 mais 100M de liga controlando os 4 jogadores (40% self-play, 25% template, 25% IA, 10% estátuas e aleatório). Na arena, vence a s3 por +8,65 e o template por +9,95 (20 partidas cada). Contra o GRF MARL, é a melhor das nossas: rating 1053, contra 880 da s3 (DIARIO, 07/11) |

## `b3b_adversarios/` e `b3c_espelho/` (LAB150, 07–08/11/2026)

| Arquivo | Por que está aqui |
|---|---|
| `varredura_<run>.json` | baselines de dificuldade (IA de 0,05 a 1,0, 64 partidas por ponto) das seeds 1 e 2 da `b3b` e dos 2 braços da `b3c` |
| `varredura_<run>_espelho.json` | a mesma varredura com o campo espelhado de cima para baixo (`--espelho`): mostra se o ganho contra a IA é um flanco decorado (DIARIO, 07/11 e 08/11). O `varredura_liga_espelho.json` é o da liga |

## `b4_destilacao/` (LAB150, 08/11/2026)

| Arquivo | Por que está aqui |
|---|---|
| `varredura_<run>[_espelho].json` | baselines de dificuldade, normal e espelhada, dos 2 alunos (seeds 1 e 2), dos 2 PPO e do `melhor.pt` do PPO do GKBug |
| `passes_<agente>.json` | os professores (GKBug_v0, PassingMain_v2) e os alunos jogados pelo próprio agent.py no cuju contra a IA, o template, o defense_v3 e a liga (`python -m treino.seletor avalia`, 32 partidas): saldo, passes tentados e certos e pedidos de chute. Mostra que o PassingMain_v2 passa pouco (7–16 por partida) e o aluno ainda menos contra times fracos (DIARIO, 08/11) |
| `campeao_dest_passe_s1.pt` | **o campeão** (noite de 08/11, no `my_team/`): o aluno do PassingMain_v2 (`b4_dest_passe`, destilação de 50M). No torneio contra o GRF MARL é o 1º de 32 (1342) e vence a liga 19V 1E 0D (DIARIO, 08/11) |
| `curva_<run>.csv` | o `avaliacao.csv` dos 4 runs: o saldo contra a IA, o template e 3 do GRF MARL ao longo do treino. Mostra a fase 2 (PPO) melhorando contra a IA e o template e piorando contra o GRF MARL (DIARIO, 08/11) |

## `b3_liga_seeds/` (LAB150, 08/11/2026)

| Arquivo | Por que está aqui |
|---|---|
| `varredura_b3_liga_s<N>[_espelho].json` | baselines de dificuldade, normal e espelhada, das seeds 2 e 3 da liga (a da s1 está em `b2b_imitacao/varredura_liga.json` e `b3b_adversarios/varredura_liga_espelho.json`). A s2 é a melhor das 3 contra a IA 1,0 e a pior na arena (DIARIO, 08/11) |

## `mpc_oraculo/` (Mac M4, 08/11/2026)

| Arquivo | Por que está aqui |
|---|---|
| `<aluno>_x_<adversario>.json` | o planejador com o simulador (MPC, H=16) contra a política pura nas mesmas 32 partidas, com o adversário do GRF MARL simulado (`python -m treino.mundo oraculo`). Mostra o planejamento virando as derrotas do aluno em vitórias (DIARIO, 08/11) |

## `seletor/` (Mac M4, 08/11/2026)

| Arquivo | Por que está aqui |
|---|---|
| `<agente>.json` | cada agent.py jogado de verdade no cuju (`python -m treino.seletor avalia`, 32 partidas por adversário): os 2 alunos da `b4` e os seletores v1 e v2. Cada resultado traz o passo da troca por partida e os `marcos` (o passo em que cada limiar seria atingido), que escolheram a regra da v2. O `gkbug_seq.json` é o aluno do GKBug com os marcos de sequência (DIARIO, 08/11) |

## `b4b_fase2/` e `b1c_um_jogador/` (LAB150, 08–09/11/2026)

| Arquivo | Por que está aqui |
|---|---|
| `b4b_fase2/varredura_<run>[_espelho].json` | baselines de dificuldade, normal e espelhada, dos braços da fase 2 (KL caindo × KL fixo, seeds 1 e 2, alunos do passe e do GKBug) e do principal. Mostra que com o KL caindo o aluno do passe para de passar (2–7 passes por partida, contra 13 com o KL fixo e 20–22 do aluno) (DIARIO, 09/11) |
| `b4b_fase2/campeao_kl_fixo_s2.pt` | **o campeão** (noite de 09/11, no `my_team/`): o aluno do passe s2 com 100M de PPO e KL 0,2 fixo para o PassingMain_v2 (`b4b_kl_fixo_s2`). No torneio contra o GRF MARL é o 1º de 37 (1360) e não perde de nenhum dos 9 (DIARIO, 09/11) |
| `b1c_um_jogador/varredura_<run>[_espelho].json` | baselines de dificuldade do 1→4 e do 4→4 (200M de PPO sem imitação). O 1→4 vence a IA por um flanco (+12,66, −0,19 espelhado) (DIARIO, 09/11) |

## Baterias

O `python -m baterias.resumir runs/<bateria> --diario` grava aqui `<bateria>/resumo.md` e
`resumo_bateria.csv` (a tabela comparativa). Os checkpoints dos campeões entram quando forem para o
relatório.

## `b4c_kl_fixo/` (LAB150, 10/11/2026)

| Arquivo | O que é |
|---|---|
| `b4c_kl_fixo/campeao_geracao2.pt` | a geração 2 (`b4c_geracao2`): 100M a partir do `my_team`, com o exploiter dele e os nossos melhores como adversários fixos. Vence o `my_team` por +0,75 em 20 partidas na arena (DIARIO, 10/11). É o principal de partida da liga (`baterias/b8_liga.yml`), e por isso está aqui: a bateria roda em qualquer conta só com o git |


## `b9_livre/` (LAB150, contas do Fred e do Daniel, 13–15/11/2026)

| Arquivo | O que é |
|---|---|
| `b9_livre/curvas.csv` | os dois treinos longos sem KL (2,5B passos a partir do `my_team`), a cada avaliação (~52M): o estilo (`acerto_prof`, ações iguais às do PassingMain_v2), a entropia e o saldo contra o template, r4, M2, a liga s1, o `cur3`, três do GRF MARL e o Omega (64 partidas cada). `b9_livre` com o template e a IA no lote; `b9_livre_organizado` sem eles (DIARIO, 15/11) |
| `b9_livre/portao_b9_livre.md`, `portao_b9_livre_organizado.md` | o portão de cada um contra o `my_team` (r4), do `fechamento.py`: nenhum passa |

## `perfil_estilo/` (Mac, 13/11/2026)

| Arquivo | O que é |
|---|---|
| `perfil_estilo/perfil_1511.md`, `perfil_1511.csv` | o mesmo perfil com os dois treinos longos sem KL (`b9_livre`, `b9_livre_organizado`) ao lado da liga s1, do aluno do passe, de M2, da rodada 3 e do r4 (DIARIO, 15/11) |
| `perfil_estilo/enxame_adversarios_1911.csv` | o enxame de cada adversário contra o mesmo time, o r4, em 64 partidas no cuju: a fração dos passos com 3 ou mais jogadores dele a menos de 10 m da bola, quantos ficam perto da bola e a distância entre eles, para o GRF MARL, o Omega, o template, a IA e os nossos times. Mostra que o r4, com 19%, fica perto do professor e do Omega, com 13% (DIARIO, 19/11) |
| `perfil_estilo/perfil_seeds_1811.csv` | 5 seeds de cada receita, PPO padrão (`b1_ref`), receita v2, 1→4 e destilação + KL fixo, pelo `final.pt`, com 64 partidas contra o template, o Omega e o PassingMain_v2, no LAB150, job 1783. Base da comparação com IQM e IC 95% por bootstrap (DIARIO, 19/11) |
| `perfil_estilo/perfil_2711.md`, `perfil_2711.csv` | o mesmo perfil do r4, do b11 s1, do r8 e do `r10_de_sopa`, no Mac, em 27/11: os quatro jogam o 2-2 espaçado, com 41% a 43% das ações iguais às do PassingMain_v2 (DIARIO, 27/11) |
| `perfil_estilo/perfil_3011.md`, `perfil_3011.csv` | o perfil do b11 s1, do r8 e do `r10_de_sopa` com o protocolo do `perfil_1311`, 64 partidas e a seed 5151 contra o template, o Omega e o PassingMain_v2, no Mac, em 30/11 (`runs/perfil_estilo/3011`). Entra nas figuras 1 e 2 e na tabela 5 do relatório, ao lado dos times de 13/11 (DIARIO, 30/11) |
| `perfil_estilo/cruzamentos_2711.csv` | cruzamentos por partida, a fração que chega a um companheiro e a fração dos gols numa posse com cruzamento, nossos e do adversário, de 8 times da linhagem, até o `r10_de_sopa`, contra o Omega, o PassingMain_v2 e o template, 64 partidas cada, no Mac, com a classe `Cruzamento` do `treino/avaliacao.py` (DIARIO, 27/11) |
| `perfil_estilo/acerto_prof_rodadas.csv` | as ações iguais às do PassingMain_v2 a cada update das rodadas 1 a 4 da liga (KL 0,1, 0,05, 0, 0,02), tiradas dos `progresso.csv` (figura 3 do relatório) |
| `perfil_estilo/perfil_1311.md`, `perfil_1311.csv` | como jogam os campeões de cada fase, do `v2_s1` (04/11) ao `my_team` (rodada 4), mais a rodada 3 sem KL (`experimentos/scripts/perfil_estilo.py`): 64 partidas no cuju contra o template, o Omega e o PassingMain_v2, com posse, chutes, passes, formato do time, enxame, pressão, a fração de cada ação e as ações iguais às das referências. Mostra três famílias de estilo (DIARIO, 13/11) |

## `torneio_cuju/` (LAB150, 11/11–25/11/2026)

| Arquivo | O que é |
|---|---|
| `torneio_cuju/resumo_2411.md`, `tabela_2411.csv`, `config_2411.json` | o torneio de 24–25/11, na conta do Fred: o b11 s1, o `r7_lr1e4`, o `b15_controle_lr1e4_s2`, o `b15_passe_lr3e5` e o `r8_jogada02`, 32 seeds, 2.048 partidas por par entre candidatos. O `r8_jogada02` e o `r7_lr1e4` empatam, +0,06 [−0,01, +0,13] (DIARIO, 25/11) |
| `torneio_cuju/resumo_1211_r4.md`, `portao_1211_r4.md`, `tabela_1211_r4.csv`, `config_1211_r4.json` | o torneio da rodada 4 (job 320, feito pelo `fechamento.py`): M2 e o principal da rodada 4 (KL 0,02). O principal da rodada 4 PASSA: +0,40 [+0,19, +0,60] contra M2, +1,50 contra o Omega (M2 +0,91), 39% das ações iguais às do PassingMain_v2 (DIARIO, 13/11) |
| `torneio_cuju/resumo_1211_r3.md`, `portao_1211_r3.md`, `tabela_1211_r3.csv`, `config_1211_r3.json` | o torneio da rodada 3 (job 280): M2, o principal da rodada 3 (sem KL) e M1. O principal da rodada 3 joga só 16% das ações iguais às do PassingMain_v2 (M2: 42%), mas NÃO PASSA: perde de M2 por −1,43 e piora contra o GRF MARL, o Omega e os reservados (DIARIO, 12/11) |
| `torneio_cuju/resumo_1211.md`, `portao_1211.md`, `tabela_1211.csv`, `config_1211.json` | o torneio da rodada 2 (job 270): M1, o principal da rodada 2, a geração 2 e o `my_team` de 09/11, com os reservados (vício) e as ações iguais às do GRF MARL e do Omega (estilo). O principal da rodada 2 PASSA no portão contra M1 (DIARIO, 12/11) |
| `torneio_cuju/resumo_1111.md`, `tabela_1111.csv`, `config_1111.json` | o torneio no cuju que escolheu o sucessor do `my_team` (`experimentos/scripts/torneio_cuju.py`, job 260): 5 candidatos contra os 9 do GRF MARL, o Omega e o template (128 partidas por par) e entre si (256). O principal da liga, rodada 1 (`b8_principal_r1`), é o 1º em tudo (DIARIO, 12/11) |

## `b8_liga/` (LAB150, conta do Daniel, 11/11/2026)

| Arquivo | O que é |
|---|---|
| `b8_liga/campeao_principal_r1.pt` | **o campeão** (desde 12/11, no `my_team/`): o principal da liga, rodada 1 (`b8_principal_r1`). 1º no torneio no cuju (`torneio_cuju/resumo_1111.md`) e +0,85 contra o `my_team` anterior na arena (DIARIO, 12/11). É o M1 das baterias `b8b_liga_r2` e `b8c_exploiters_r2` |

## `b8b_liga_r2/` (LAB150, conta do Fred, 12/11/2026)

| Arquivo | O que é |
|---|---|
| `b8b_liga_r2/campeao_principal_r2.pt` | o campeão de 12/11 à tarde a 13/11 (M2): o principal da liga, rodada 2 (`b8_principal_r2`). PASSA no portão contra M1 (`torneio_cuju/portao_1211.md`). É o M2 da `b8d_liga_r3` |

## `b8e_liga_r4/` (LAB150, conta do Fred, 12/11/2026)

| Arquivo | O que é |
|---|---|
| `b8e_liga_r4/campeao_principal_r4.pt` | o campeão de 13/11 a 20/11, no `my_team/`: o principal da liga, rodada 4 (`b8_principal_r4`, KL 0,02). PASSA no portão contra M2 (`torneio_cuju/portao_1211_r4.md`) |

## `b8c_exploiters_r2/` (LAB150, conta do Daniel, 12/11/2026)

| Arquivo | O que é |
|---|---|
| `b8c_exploiters_r2/exploiter_cur3.pt` | o exploiter do currículo do Daniel (`b8c_cur3`): 75M a partir do aluno do PassingMain_v2, com os alvos subindo (o `my_team` de 09/11, a geração 2, M1). Empata com M2 (−0,14 [−0,34, +0,05]) e com M1 em 256 partidas (DIARIO, 12/11). Está aqui porque entra no pool e nas avaliações da `b8e_liga_r4`. É o `final.pt` do Daniel, conferido com `weights_only=True` (sha256 `e0cffcef…`) |

## `b8d_liga_r3/` (LAB150, conta do Fred, 12/11/2026)

| Arquivo | O que é |
|---|---|
| `b8d_liga_r3/curva_principal_r3.csv` | a rodada 3 sem KL (`b8_principal_r3`), a cada avaliação (10M): o estilo (`acerto_prof`, ações iguais às do PassingMain_v2 no treino; `kl_prof`) e o saldo contra o template, M2, M1, a liga s1, três do GRF MARL e o Omega (64 partidas cada). O estilo cai de 0,36 para 0,15 e o saldo contra M2 fica negativo desde os 10M (DIARIO, 12/11) |
| `b8d_liga_r3/principal_r3.pt` | o `final.pt` da rodada 3 sem KL. Desde 19/11 é um dos **reservados de estilo** do portão (`experimentos/scripts/fechamento.py`): um híbrido de 16 m entre companheiros e 54 chutes por partida, fora do pool de todos os treinos |

## `agente_final/` (Mac, CPU, 16/11/2026)

| Arquivo | O que é |
|---|---|
| `agente_final/dificuldade_r4.json` | o `my_team` (`b8_principal_r4`) contra a IA do jogo em 0,05, 0,3, 0,6, 0,95 e 1,0, 64 partidas cada no cuju, determinístico e com o anticongelamento da submissão (`python -m treino.avaliacao relatorio/dados/b8e_liga_r4/campeao_principal_r4.pt --partidas 64 --parado-max 30 --parado-modo template --dificuldade 0.05 0.3 0.6 0.95 1.0`). Vence em todas, de +3,77 a +0,55 (tabela 7 do relatório) |
| `agente_final/dificuldade_r10.json` | a mesma varredura com o agente final do relatório, o `r10_de_sopa` (o `my_team` desde 29/11), em 30/11: `python -m treino.avaliacao relatorio/dados/r10_geracao/r10_de_sopa.pt --partidas 64 --parado-max 30 --parado-modo template --dificuldade 0.05 0.3 0.6 0.95 1.0`. Vence em todas, de +5,53 a +0,70; o estilo não muda com a dificuldade, e os chutes e a conversão caem (tabela 9 do relatório, DIARIO, 30/11) |
| `agente_final/estatua_r4.json`, `aleatorio_r4.json`, `espelho_r4.json` | as checagens do começo do projeto, refeitas no `my_team` em 19/11 com as mesmas opções: contra estátuas, 64V e +12,47; contra o aleatório, 64V e +13,06; com o campo espelhado de cima para baixo, +3,94 contra a IA 0,05 e +0,66 contra a 1,0, iguais ao campo normal (DIARIO, 19/11) |

## `b10_origem_enxame/` (LAB150, conta do Daniel, 17/11/2026)

| Arquivo | O que é |
|---|---|
| `b10_origem_enxame/b10_so_fixos.pt`, `b10_so_selfplay.pt` | os `final.pt` dos dois braços sem KL a partir do r4: só contra o GRF MARL e o Omega, que junta os jogadores a 14 m, e só self-play, que mantém ~23 m (DIARIO, 19/11). Desde 19/11 são **reservados de estilo** do portão: não estão no pool de nenhum treino |

## `b11_longo/` (LAB150, conta do Fred, 19–20/11/2026)

| Arquivo | O que é |
|---|---|
| `b11_longo/campeao_b11_gamma997_s1.pt` | o campeão de 20/11 a 25/11, no `my_team/`: o `final.pt` do `b11_longo_gamma997`, 1,5B passos a partir do r4 com KL 0,02 e γ = 0,997, seed 1. PASSA no portão contra o r4 com +1,05 [+0,84, +1,25] (DIARIO, 20/11) |
| `b11_longo/fechamento_2011.md` | o `LEIA.md` do fechamento de 20/11 no job 1864: o portão dos 11 candidatos contra o r4, com o `r5_longo` e a rodada 5 do Daniel, e as checagens do começo de quem passa |

## `r7_b11/` (LAB150, conta do Daniel, 21–24/11/2026)

| Arquivo | O que é |
|---|---|
| `r7_b11/r7_lr1e4.pt` | candidato a `my_team`: o `final.pt` do `r7_lr1e4`, o b11 s1 com mais 1,5B passos, lr de 1e-4 a 3e-5. PASSA no portão contra o b11 s1 com +0,21 [+0,03, +0,39] (DIARIO, 22/11) e confirma com +0,26 [+0,13, +0,39] em 512 partidas (DIARIO, 24/11). Empata com o `r8_jogada02` no torneio de 24–25/11 |
| `r7_b11/fechamento_2211.md` | o `LEIA.md` do fechamento de 22/11 no job 2027: o portão do `r7_lr1e4` contra o b11 s1 e as checagens do começo |
| `r7_b11/confronto_r7_lr1e4_x_b11s1_seed777.json` | a confirmação: 512 partidas contra o b11 s1 com a seed 777, 225V 144E 143D |

## `r8_jogada/` (LAB150, conta do Daniel, 23–25/11/2026)

| Arquivo | O que é |
|---|---|
| `r8_jogada/r8_jogada02.pt` | o campeão de 25/11 a 29/11, no `my_team/`: o `final.pt` do `r8_jogada02`, a receita do `b15_passe_lr3e5` com `r_gol_jogada` de 0,2, seed 1. PASSA no portão contra o b11 s1 com +0,25 [+0,02, +0,47] e é o melhor contra os 9 GRF MARL no torneio de 24–25/11, +3,07 (DIARIO, 25/11) |
| `r8_jogada/fechamento_2511.md` | o `LEIA.md` do fechamento de 25/11 no job 2073: o portão do `r8_jogada02` e as checagens do começo |
| `r8_jogada/jogada_medida.json` | saldo, passes curtos, bolas longas, dribles, enxame e fração de gols com passe do b11 s1, do `r7_lr1e4`, do `b15_passe_lr3e5` e do `r8_jogada02`, em 64 partidas contra a IA 0,05 e 64 contra o b11 s1 (DIARIO, 25/11) |
| `r8_jogada/confronto_*_seed777.json` | o `r8_jogada02` contra o `r7_lr1e4` e contra o b11 s1, 512 partidas cada, seed 777 (DIARIO, 25/11) |

## `r9_gamma999/` (LAB150, conta do Daniel, 24–25/11/2026)

| Arquivo | O que é |
|---|---|
| `r9_gamma999/fechamento_2511.md` | o `LEIA.md` do fechamento de 25/11 no job 2075: o b11 com γ = 0,999 NÃO PASSA contra o b11 s1, −0,25 [−0,45, −0,05] (DIARIO, 25/11) |

## `r10_geracao/` (LAB150, conta do Daniel, 25–27/11/2026)

| Arquivo | O que é |
|---|---|
| `r10_geracao/r10_de_sopa.pt` | **o campeão** (desde 29/11, no `my_team/`): o `final.pt` do `r10_de_sopa`, 1,5B passos a partir da `sopa_4` com a receita do `r8_jogada02`, lr de 1e-4 a 3e-5 e o pool com os mais fortes, seed 1. PASSA no portão contra o b11 s1 com +0,62 [+0,44, +0,81] e vence o `r8_jogada02` por +0,41 [+0,27, +0,55] em 512 partidas (DIARIO, 27/11) |
| `r10_geracao/r10_de_r8.pt` | o `final.pt` do `r10_de_r8`, a mesma receita a partir do `r8_jogada02`. PASSA no portão com +0,57 [+0,36, +0,77], vence o `r8_jogada02` por +0,29 [+0,15, +0,43] e empata com o `r10_de_sopa` (DIARIO, 27/11) |
| `r10_geracao/arena_2711.md` | o `r10_de_sopa` no GRF original, no Mac, 27/11: 60 partidas contra o r8 e contra o b11 e 20 contra o Omega |
| `r10_geracao/sopa_4.pt` | o ponto de partida do `r10_de_sopa`: a média dos pesos do `r7_lr1e4`, do `r8_jogada02`, do `b15_controle_lr1e4_s2` e do `b15_passe_lr3e5`, feita com `experimentos/scripts/sopa.py`. São os pesos usados no treino; o campo `sopa_de` traz os caminhos do lab |
| `r10_geracao/sopa_*.json` | a `sopa_4` e a sopa do `r7_lr1e4` com o `r8_jogada02`, sem treino, contra o `r8_jogada02` e o b11 s1, 256 partidas cada no notebook (DIARIO, 27/11) |
| `r10_geracao/fechamento_2611_r10_de_sopa.md`, `fechamento_2611_r10_de_r8.md` | os `LEIA.md` dos fechamentos de 26/11 nos jobs 2215 e 2214: o portão contra o b11 s1 e as checagens do começo |
| `r10_geracao/confronto_*_seed777.json` | os dois `r10` contra os times do projeto, 512 partidas cada, seed 777: 7 na fila dos jobs 2214 e 2215 e 15 no job 2344 (DIARIO, 27/11) |
