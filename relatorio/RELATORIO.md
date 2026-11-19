# anticuju: um time de 5 contra 5 no Google Research Football

**Equipe:** Daniel Rios Borges, Davi de Souza Andrade, Frederico Barbosa Relvas e Marcos Vinicius Moreira dos Anjos ·
**Disciplina:** Aprendizado por Reforço, profs. Bruno Brandão e Telma Woerle · novembro de 2026

> RASCUNHO de 17/11. Os números vêm do `experimentos/DIARIO.md` e de `relatorio/dados/`; as figuras, de
> `ferramentas/figuras_relatorio.py`. Falta o nome do time. Saldo = gols pró − gols contra, por
> partida. Os nomes em `código` são os runs.

## 1. Modelagem do MDP

Começamos pelo MDP que o Google Research Football [1] oferece no cenário do torneio. O professor também forneceu o
template, um agente scripted que corre para a bola e chuta. Ele foi a primeira referência a vencer e o primeiro time
que imitamos. Cada mudança a partir daí veio de um comportamento que observamos, e as modelagens que comparamos
aparecem junto de cada item, com o nome do run.

**Estados.** O GRF oferece a observação `simple115v2`, com 115 floats por jogador controlado. Ela não traz as ações
persistentes, o relógio nem o placar, e acrescentamos os três. As 10 ações persistentes são as 8 direções, o sprint e
o drible, que no GRF ficam ligados até serem soltos por uma ação própria. Elas mudam o efeito das outras ações. A ação
`idle` não para o jogador, que segue na direção ligada, e o passe e o chute saem nessa direção. Sem ver o que estava
ligado, a rede não tinha como saber se o jogador ia parar nem para onde ia o chute. Os passos restantes, divididos por
3001 para ficar entre 0 e 1, deixam o crítico prever quanto falta de partida, o que permite tratar o fim como
terminal. O saldo deixa a política jogar diferente ganhando ou perdendo. Ele entra como a tangente hiperbólica de
metade do saldo, que fica entre −1 e 1, separa bem 0, 1 e 2 gols de diferença e satura perto de ±1 numa goleada, em
vez de crescer sem limite.

Ainda faltava a posição do próprio jogador. No `simple115v2`, os nossos jogadores recebem a mesma observação do time,
com as posições dos cinco em ordem fixa, e ela só muda no one-hot que diz qual deles é o controlado. Para saber onde
está, a rede precisa cruzar esse one-hot com as posições, uma multiplicação que uma MLP aprende mal. Acrescentamos
então 14 features egocêntricas, medidas a partir do jogador controlado, com a posição e a velocidade dele, a posição
da bola, do gol adversário e do adversário mais próximo em relação a ele, as distâncias até os três e se ele tem a
bola. Com elas, uma rede treinada para imitar o template, que só olha para a posição do jogador, a bola e quem tem a
posse, passou de 85% para 93% de acerto nas ações dele. Essa observação, a `obs_v2`, com 141 floats, é a do agente
final.

**Ações.** Ficamos com as 19 ações discretas do jogo, de 0 a 18, sem mudar o conjunto, e cada jogador controlado
escolhe uma a cada passo, que dura 100 ms de jogo. São `idle`, 8 direções, três tipos de passe, chute, carrinho,
sprint, drible e as três ações que soltam a direção, o sprint e o drible.

**Recompensa.** Ficamos com a recompensa padrão do GRF, `scoring,checkpoints`. Ela dá ±1 por gol e marca 10 faixas de
distância até o gol adversário, do meio-campo até perto do gol. O jogador que leva a bola além de cada faixa ganha
+0,1 uma única vez na partida, e um gol paga as faixas que faltavam. Os primeiros ataques que chegam perto do gol
recolhem todas, e no resto dos 3000 passos o sinal é só o placar. Com 4 jogadores, a IA ficava com a bola parada no pé
32% do tempo sem que nenhum dos nossos fosse buscá-la. Testamos então no `b1_shaping` um shaping denso, que paga a
posse a cada passo e o avanço da bola com posse e pune a perda da bola. A bola parada caiu para 2% e a nossa posse
subiu de 23% para 42%, mas o saldo contra a IA e na arena ficou igual ao do `b1_ref`, a mesma configuração sem
shaping. Controlando 1 jogador, a bola parada já quase não acontecia, 1,4% do tempo, e o shaping saiu.

**Fim de episódio.** A partida tem 3000 passos, ou 5 minutos de jogo, e um gol não a encerra, então todo episódio
acaba pelo relógio. Com o relógio na observação, tratamos esse fim como terminal de um MDP com o tempo no estado, como
em Pardo et al. [2]. O `b1_bootstrap`, que tratou o fim como truncamento, com bootstrap pelo valor da última
observação, ficou em +0,38 contra a IA, ante +0,98 do `b1_ref`, uma diferença dentro do ruído de uma seed, e o fim
continuou terminal.

**Fator de desconto.** Começamos com γ = 0,993, um horizonte efetivo de ~140 passos, ou 14 s de jogo, e λ = 0,95. Com
γ = 0,997, um horizonte de 33 s, o `b1_gamma997` venceu a IA por mais, mas perdeu do template do mesmo jeito, como
mostra a tabela 3, e o desconto ficou em 0,993.

**Jogadores controlados.** A arena permite controlar de 1 a 4 jogadores de linha, e o goleiro é sempre da IA do jogo.
Quantos controlar foi a decisão mais demorada. Com 1 jogador, o PPO aprendeu a chutar aos ~20M passos, chegou a 52
chutes por partida e venceu a IA por mais que com 4, mas os outros 3 ficavam com a IA a 0,05, que quase não faz gol, e
isso limitava o time. Com 4, o PPO quase não chutava. Uma explicação compatível com os dados é que três em cada quatro
amostras vêm de jogadores sem a bola, e o crédito de um gol se dilui entre os 4. A saída foi começar com 1 e passar
para os 4, o que chamamos de 1→4. Partindo da mesma rede, o 1→4 venceu o time que continuou com 1 por +2,32 no cuju e
+2,85 na arena. O agente final controla os 4 de linha com uma rede compartilhada, e cada um recebe a própria
observação.

## 2. Pipeline de treino do agente final

Treinamos no cuju [3], o mesmo motor do Google Research Football rodando em lote, bit a bit igual ao original, a cerca
de 22 mil passos por segundo numa RTX 4090 do LAB150. As decisões finais passam pela arena, o GRF original com o
verificador do professor, onde o torneio é jogado. O agente final é o fim de uma linhagem de 6 fases, todas com o
mesmo PPO [4] e os hiperparâmetros da tabela 2. A fase 1 parte de uma rede nova, e cada fase seguinte parte do fim da
anterior. A rodada 3 da liga, sem KL, não passou no portão, então a rodada 4 parte da 2, como conta a seção 3.4.

**Tabela 1.** As fases do agente final. No lote, GRF são os 9 do GRF MARL, mais o Omega a partir da liga; SP é
self-play, contra cópias recentes e o pool fixo de gerações anteriores; T é o template; IA é a IA do jogo a 0,05.

| fase e run | o que muda e por quê | passos | treino na GPU | lote | o que decidiu a passagem |
|---|---|---|---|---|---|
| 1. destilação, `b4_dest_passe_s2` | DAgger do PassingMain_v2, porque os 9 do GRF MARL venciam os nossos por 0,5 a 8,5 gols | 50M | 36 min | 50% GRF, 50% IA a 0,05, 0,6 e 1,0 | as duas seeds ficam em 1º e 2º de 31 no torneio do GRF MARL na arena |
| 2. PPO + KL fixo, `b4b_kl_fixo_s2` | PPO com KL 0,2 para o professor, fixo | 100M | 73 min | 50% GRF, 30% SP, 10% T, 10% IA | 1º de 37 no GRF MARL, sem derrota contra os 9; com o KL caindo a zero, os alunos caem |
| 3. geração 2, `b4c_geracao2` | pool fixo com o campeão, a outra seed, o aluno do GKBug com KL e o exploiter do campeão | 100M | 75 min | idem | +0,75 contra o campeão na arena |
| 4. liga, rodada 1, `b8_principal_r1` | Omega no lote, porque vencia o campeão por +0,66; KL 0,1 | 100M | 75 min | 40% GRF+Ω, 45% SP, 10% T, 5% IA | +0,66 contra o campeão no torneio do cuju e 12-5-3 na arena |
| 5. liga, rodada 2, `b8_principal_r2` | defense_v3 e Omega com peso 3, os dois piores resultados da rodada 1, +0,06 e +0,45; KL 0,05 | 100M | 79 min | idem | +0,25 [+0,06, +0,43] no portão |
| 6. liga, rodada 4, `b8_principal_r4` | KL 0,02; no pool, o melhor exploiter, que empata com o campeão | 100M | 78 min | idem | +0,40 [+0,19, +0,60] no portão |

No total, foram 550M passos e 6,9 h de GPU de treino; as avaliações durante o treino somam mais ~5 h, na CPU.

**Professor, âncora e adversários.** Os 9 do GRF MARL, com o professor PassingMain_v2 entre eles, são as políticas
públicas 5 contra 5 do repositório GRF_MARL [5], convertidas para rodar em lote. O Omega Student é o aluno de outra
equipe da turma, usado com permissão. Na fase 1, de DAgger [6], a loss é KL(π_prof ‖ π) nos estados que o aluno
visita, mais a do crítico; no começo, metade das partidas joga a ação do professor, e essa fração cai a zero na
primeira metade da fase. Da fase 2 em diante, a loss do PPO ganha β·KL(π_prof ‖ π), nos mesmos estados do rollout. No
self-play da liga, a cada update o adversário é, com 60% de chance, uma rede do pool fixo jogando como no torneio;
senão, é um snapshot próprio, o mais recente com 30% de chance ou um dos 20 últimos, guardados a cada 20 updates.

**O portão.** Nas fases 5 e 6, um candidato só substitui o campeão se vencê-lo no confronto direto com IC 95% acima de
zero e não piorar com significância contra os 9 do GRF MARL, o Omega, o template e três redes reservadas, que nunca
entram no treino e servem para medir vício. São 128 partidas contra cada externo e 256 entre candidatos, no cuju.

**Tabela 2.** Hiperparâmetros, iguais em todas as fases, menos o KL e o lr da destilação, de 1e-3.

| | |
|---|---|
| ambientes × passos por rollout | 4.096 × 64, ou 262.144 amostras por update |
| épocas × minibatches | 4 × 64 |
| clip da política e do valor | 0,2 |
| lr | 3e-4 → 3e-5, linear |
| coeficiente de entropia | 0,005 |
| γ, λ | 0,993, 0,95 |
| rede | ator e crítico separados, MLP 2 × 256, tanh |
| observação | normalizada por média e variância correntes, guardadas na rede para ir junto na submissão |
| KL para o professor, β | 0,2 → 0,1 → 0,05 → 0,02, nas fases 2 a 6 |

**A submissão.** O `agent.py` é a rede em numpy, determinística, sempre com a ação mais provável, e com a mesma
conversão de observação do treino, testada bit a bit. Com a bola parada há 3 s, joga como o template, que vai na bola.
Sem isso, a política determinística repetia "pare" até o fim da partida, como conta a seção 3.1. Cada exportação
reproduz 800 de 800 ações do probe e passa no `arena.check`, com 0,14 ms por chamada de `act`.

## 3. Experimentos e resultados

O enunciado resume esta seção numa pergunta, por que não simplesmente usar um PPO padrão?

![Saldo de cada campeão contra três adversários](figuras/rel_fig1_saldo.png)

**Figura 1.** Os times que imitam o template ganham dele e perdem do Omega e do PassingMain_v2; da destilação em
diante, o saldo contra os três sobe junto até o r4. Saldo por partida em 64 partidas determinísticas no cuju, com IC
95%. O ponto vazado é a rodada 3, sem KL, que não passou no portão. Os dados estão em `perfil_estilo/perfil_1311.csv`.

### 3.1 O PPO padrão

Com 4 jogadores e 100M passos, o PPO quase não chuta, de 0 a 1,6 vezes por partida, ou 25 com γ = 0,997, e perde do
template por ~4 gols na arena, como mostra a tabela 3. Com 1 jogador, chuta 52 vezes por partida, faz +5,75 contra a
IA e quase empata com o template, −0,2 ± 0,5 em 46 partidas. Com 200M passos, na `b1c`, nenhuma variante passa do
template, e o 4→4, o melhor no rating, perde dele por −3,25.

**Tabela 3.** O PPO padrão na arena, no torneio da `b1c`, com 20 partidas por par. Rating Bradley–Terry na escala Elo,
com IC 95%; saldo por partida.

| agente e run | passos | rating | × template | × IA 0,05 |
|---|---|---|---|---|
| template, a referência | — | 1405 [1345, 1491] | — | +1,95 |
| 4 jogadores, `b1c_4para4` | 200M | 1194 [1144, 1245] | −3,25 | +1,65 |
| 1 → 4 jogadores, `b1c_1para4` | 200M | 1102 [1048, 1157] | −2,45 | +12,05 |
| 1 jogador, `b1_agentes1` | 100M | 1088 [1025, 1143] | −0,55 | +5,75 |
| 4 jogadores, `b1_ref` | 100M | 1076 [1036, 1134] | −4,20 | +1,15 |
| γ = 0,997, `b1_gamma997` | 100M | 1050 [997, 1097] | −3,90 | +2,35 |
| IA 0,05, `builtin` | — | 798 [742, 850] | −1,95 | — |

Três achados desta fase valeram para o resto do projeto. No `A0`, com 4 minibatches por época, o KL por update ficava
em 0,001 e a política não saía do aleatório; com 64, o PPO aprende. O PPO do zero, `cpu_A_ppo_zero`, estacionou em
−0,5 contra a IA, e o `cpu_B_ppo_bc`, que começou de uma imitação da IA, chegou a +1,00 no cuju, o que mostrou que a
inicialização importa. E a política determinística, com a bola parada no pé do adversário, repetia "pare" até o fim da
partida. Sortear da rede resolvia, mas sofria mais gols contra o template, −0,80 contra −0,12, e daí veio o
anticongelamento da submissão.

### 3.2 Imitar o template, e o enxame

Imitar o template por behavior cloning e depois fazer PPO, a receita v2, dá o primeiro time melhor que ele, com +2,6 a
+3,0 por partida na arena, em 3 seeds com 60 partidas cada, nos runs `b2_tpl_ppo1_v2_s1`, `b2b_ppo_v2_s2` e
`b2b_ppo_v2_s3`. O PPO do zero com a mesma observação fica em +0,28, então o ganho é da imitação. Controlar os 4 a
partir daí, no `b2b_v2_1para4`, soma +3,80 contra a receita v2, e as 5 seeds fazem de +2,9 a +5,0 contra o template.
Dois problemas apareceram. O 1→4 atacava 97% das vezes pelo lado de baixo, onde a IA deixa um só defensor, e com o
campo espelhado o saldo contra a IA 1,0 caía de +5,39 para −0,59. Espelhar metade das partidas no treino, no
`b3c_espelho`, corrigiu isso. Depois, 100M de self-play em liga, no `b3_liga_s1`, deram um time que vence todos os
nossos por ~8 gols, mas perde dos 9 do GRF MARL por 1,9 a 2,6 gols por partida. É o enxame da seção 3.3.

### 3.3 Destilar a estrutura que o PPO não acha

Diferente da imitação do template, que copia uma ação por estado num dataset gravado antes, a destilação usa a
distribuição inteira do professor, nos estados que o próprio aluno visita. Destilar o PassingMain_v2 com DAgger por
50M passos, no espírito da destilação de políticas de Rusu et al. [7], põe as duas seeds em 1º e 2º entre 31 times no
torneio do GRF MARL na arena. O PPO depois disso só melhora com o KL para o professor fixo em 0,2. Com o KL caindo a
zero, os dois alunos caem no torneio, para 1150 e 1053, contra 1344.

O perfil de estilo explica o salto, na figura 2 e na tabela 4. A nossa linhagem própria joga em enxame, com 2 a 3 dos
4 jogadores perto da bola, 7–9 m entre companheiros e quase nenhum passe. Ela massacra o template e a IA, que também
correm para a bola, e toma 5–6 gols por partida do Omega. O professor trouxe um 2-2 espaçado, com dois na frente e
dois atrás, 26 m entre companheiros e 30–40 passes por partida.

![Espaçamento do time e saldo contra o Omega](figuras/rel_fig2_estilo.png)

**Figura 2.** O enxame, com companheiros a 7–9 m, perde do Omega por 4 a 6 gols; todos os times com companheiros a 15
m ou mais ficam perto do empate ou acima. Sem KL, os times saem do 2-2, a 26 m, para o meio do caminho, a 15–17 m. O
eixo x é a média nos jogos contra os três adversários da figura 1; o v2 controla 1 jogador, e os outros 3 são da IA.
64 partidas por ponto, IC 95%. Os dados estão em `perfil_1311.csv` e `perfil_1511.csv`.

**Tabela 4.** Três famílias de estilo, em 64 partidas contra o template, o Omega e o PassingMain_v2.

| família | jogadores perto da bola, de 4 | distância entre companheiros | passes | × template | × Omega |
|---|---|---|---|---|---|
| enxame, do 1→4 e da liga | 1,9–2,7 | 7–9 m | 0–6 | +4,8 a +9,7 | −5,6 a −4,5 |
| 2-2, da destilação à rodada 2 | 1,4–1,5 | 26 m | 31–40 | +2,6 a +6,0 | −1,6 a +0,8 |
| agente final, r4 | 1,6 | 24 m | 27 | +8,2 | +1,1 |

### 3.4 Quanto KL na âncora

Na liga, cada rodada parte do campeão e reduz o KL, como mostra a tabela 5. Até 0,02, o time melhora a cada rodada e
o estilo fica onde estava, como no alto da figura 3; com 0, larga o estilo, de 42% para 16% de ações iguais às do
professor, se aproxima do enxame da figura 2 e piora contra tudo, menos o template.

**Tabela 5.** As rodadas da liga, em torneio no cuju com 128 a 256 partidas por par e IC 95%. Os runs são
`b8_principal_r2`, `_r3` e `_r4`, `b9_livre` e `b9_livre_organizado`. O estilo aqui é medido nos jogos contra os
reservados; no perfil da tabela 4, contra o template, o Omega e o PassingMain_v2, dá 2 a 4 pontos a mais.

| rodada | KL | × campeão anterior | × 9 GRF MARL | × Omega | × reservados | ações iguais ao PassingMain_v2 |
|---|---|---|---|---|---|---|
| r2 | 0,05 | +0,25 [+0,06, +0,43] | +1,64 | +0,91 | +7,68 | 42% |
| r3 | 0 | −1,43 [−1,65, −1,20] | +0,11 | +0,30 | +6,12 | 16% |
| r4 | 0,02 | +0,40 [+0,19, +0,60] | +1,55 | +1,50 | +8,06 | 39% |
| 2,5B sem KL, com template e IA | 0 | −0,79 [−1,02, −0,55] | +0,34 | +0,94 | +6,95 | 9% |
| 2,5B sem KL, sem template e IA | 0 | −0,69 [−0,90, −0,47] | −0,02 | +0,30 | +3,00 | 9% |

![Ações iguais às do PassingMain_v2 por rodada](figuras/rel_fig3a_kl_estilo.png)

![Saldo dos treinos longos contra o r4](figuras/rel_fig3b_longos.png)

**Figura 3.** No alto, com KL, as ações iguais às do PassingMain_v2 ficam onde a rodada começou, em 39–44%; sem KL,
caem de 38% para 15% em 100M passos. A curva é a média móvel de 15 updates do `acerto_prof`, nas amostras do treino.
Embaixo, nos treinos longos sem KL, o saldo contra o r4 cai para perto de −2 no primeiro bilhão de passos e volta a
subir devagar, sem passar de zero em 2,5B. Cada ponto tem 64 partidas, e a linha é a média móvel de 7 pontos. O
portão, com 256 partidas, mede −0,79 e −0,69 no fim, como na tabela 5. Os dados estão em
`perfil_estilo/acerto_prof_rodadas.csv` e `b9_livre/curvas.csv`.

Os dois treinos longos, com 25 vezes o maior treino anterior, respondem à pergunta-guia diretamente. Sem a âncora, o
PPO desmonta o 2-2 nos primeiros 0,3–0,5B passos e não alcança, em 2,5B, o que 100M com âncora fizeram. A curva ainda
sobe no fim, e com mais tempo o time solto talvez alcance o r4, mas a um custo 25 vezes maior. Tirar o template e a IA
do lote não segura a estrutura; só muda o que entra no lugar. Com eles, surge um atacante fixo que faz +15 contra o
template; sem eles, um bloco baixo com 18% de posse.

### 3.5 O que não entrou no agente final

**Tabela 6.** Experimentos descartados, todos comparados ao `my_team` da época.

| experimento | motivação | resultado |
|---|---|---|
| planejador com o simulador, um MPC de 16 passos, `mpc_oraculo` e `b4c_plano` | o aluno perdia do defense_v3 | −0,63 → +2,38, mas 75–112 ms por decisão, acima do limite de 20 ms; imitado pela rede, acertou 3% das jogadas trocadas e empatou |
| modelo de mundo aprendido no lugar do simulador, `treino/mundo.py` | MPC sem o simulador | piora, de +0,56 para −0,59 |
| seletor de estilo, `seletor_v2`, que troca de rede quando o adversário segura a bola | cada aluno perdia de times diferentes | melhor saldo médio contra os 9, +1,76, mas perde dos alunos |
| memória da partida, `b4c_memoria`, com médias de 22 sinais em 6 escalas | adaptar ao adversário | +0,16, empate |
| rede grande, `b5_grande`, 3 × 512 com `obs_v3` | capacidade | empata com a geração 2; +100M não melhoram |
| sortear a T = 0,3 ou usar a média de 3 redes, sem treino | sobe no cuju contra o GRF MARL, +0,42 | o ganho some na arena |
| exploiters de cada campeão, em `b4b`, `b4c`, `b8_liga` e `b8c_exploiters_r2` | achar buracos | nenhum vence o campeão; o melhor empata e vira adversário no pool |
| shaping de posse, avanço e perda de bola, `b1_shaping` | bola parada no pé do adversário | muda o comportamento, não o saldo |

### 3.6 O agente final contra baselines e versões anteriores

Contra a IA do jogo, o agente final vence em todas as dificuldades, mas a margem cai de +3,77 a 0,05 para +0,55 a
1,0, com 24 empates em 64 partidas, como mostra a tabela 7.

**Tabela 7.** O agente final, `b8_principal_r4`, contra a IA do jogo em 5 dificuldades, com 64 partidas cada no cuju,
determinístico e com o anticongelamento da submissão. Os dados estão em `agente_final/dificuldade_r4.json`.

| IA | V–E–D | saldo [IC 95%] | gols pró–contra |
|---|---|---|---|
| 0,05 | 62–2–0 | +3,77 [+3,36, +4,17] | 3,95–0,19 |
| 0,3 | 63–1–0 | +3,14 [+2,76, +3,52] | 3,28–0,14 |
| 0,6 | 55–7–2 | +2,02 [+1,67, +2,36] | 2,28–0,27 |
| 0,95 | 39–22–3 | +0,98 [+0,68, +1,29] | 1,30–0,31 |
| 1,0 | 30–24–10 | +0,55 [+0,27, +0,83] | 0,92–0,38 |

Na arena, num torneio com 20 partidas por par contra o `random`, o `builtin` e as 8 versões anteriores, o agente final
fica em 1º, com rating 1600 [1526, 1695], e não perde de nenhum, como mostra a tabela 8. Ele vence as 20 partidas
contra o `random`, o `builtin` e as versões que imitam o template. Contra a linhagem da destilação, a margem cai para
+0,3 a +1,5 gol por partida, e contra a rodada 1 o IC cruza o zero. Nas 1.100 partidas do torneio não houve derrota
por WO, e o agente levou 0,38 ms por chamada de `act`, em média.

**Tabela 8.** O agente final, `b8_principal_r4`, num torneio na arena com 20 partidas por par e os lados alternados.
Rating Bradley–Terry na escala Elo de cada time, e o resultado e o saldo por partida do agente final contra ele, com
IC 95%. Os runs estão na tabela 1 e na seção 3.2, e os dados em `relatorio/arena/final/torneio/`.

| time | rating | V–E–D | saldo |
|---|---|---|---|
| agente final, r4 | 1600 [1526, 1695] | — | — |
| rodada 2 | 1529 [1461, 1620] | 14–2–4 | +0,80 [+0,05, +1,55] |
| rodada 1 | 1488 [1420, 1577] | 9–5–6 | +0,30 [−0,43, +1,03] |
| KL fixo s2 | 1430 [1355, 1513] | 12–6–2 | +0,80 [+0,26, +1,34] |
| geração 2 | 1389 [1317, 1475] | 11–6–3 | +0,70 [+0,02, +1,38] |
| aluno do passe | 1335 [1260, 1436] | 13–5–2 | +1,45 [+0,73, +2,17] |
| liga s1 | 1022 [971, 1081] | 20–0–0 | +3,70 [+2,85, +4,55] |
| 1→4 s3 | 684 [611, 735] | 20–0–0 | +9,20 [+8,10, +10,30] |
| receita v2 | 517 [410, 619] | 20–0–0 | +8,20 [+7,16, +9,24] |
| `builtin` | 158 [−30, 317] | 20–0–0 | +3,60 [+2,96, +4,24] |
| `random` | −151 [−398, −22] | 20–0–0 | +9,60 [+8,55, +10,65] |

## 4. Discussão

**O que funcionou.** Trocar de onde o time aprende, imitando o template e depois destilando uma política pública,
rendeu mais que qualquer ajuste do PPO. O PPO entra como refinamento, com uma âncora de KL que segura a estrutura do
professor. Medir bem também foi decisivo, com torneios de centenas de partidas, IC 95%, um portão que exige vencer sem
piorar contra nada e redes reservadas para detectar vício.

**O que não funcionou, e por quê.** O PPO solto nunca achou a estrutura espaçada. Do zero ou da imitação, vira
enxame, que paga contra adversários que também correm para a bola, como o template, a IA e o próprio self-play, e
perde dos organizados. A partir do 2-2 e sem KL, junta os jogadores a 15–17 m e piora contra o campeão, mesmo com
2,5B passos. Ideias que melhoram no cuju podem não sobreviver à arena, como o sorteio a T = 0,3.

**Limitações do agente final.** Ele depende de um professor externo, e 39% das ações dele são iguais às do
PassingMain_v2. A conversão é de ~10 gols a cada 100 chutes em todos os nossos times, os passes certos ficam em ~66%,
e contra os times organizados ele cria só 20–27 chutes por partida, contra 50–90 diante do template. Contra a IA mais
forte, a 1,0, vence por pouco, +0,55, menos que o enxame do 1→4, que fazia +2,75. E quase todas as comparações da liga
usam 1 seed. O portão compara times, com centenas de partidas, e não receitas. A variação entre seeds só foi medida no
começo. Na receita v2, 3 seeds ficaram a até 0,47 gol uma da outra no cuju, e no 1→4, 5 seeds foram de +2,9 a +5,0
contra o template. Isso fica abaixo das 5 seeds por variante, com IQM e IC por bootstrap, que as boas práticas da
disciplina pedem, seguindo Agarwal et al. [8].

**O que testaríamos em seguida.** Atacar esses três números diretamente, com cenários próprios de contra-ataque e
saída de bola e com shaping dirigido a passe e criação de chance, medindo se o número se move. Usar os estilos novos
que os treinos longos acharam, o bloco baixo e o atacante fixo, como adversários e reservados, para um time menos
dependente do estilo do professor. E separar o que desmonta o 2-2 sem a âncora, se o self-play ou os adversários
fixos, com dois braços sem KL, um só com cada, no `b10_origem_enxame`.

## Referências

[1] Kurach, K. et al. Google Research Football: a novel reinforcement learning environment. *AAAI*, 2020.

[2] Pardo, F., Tavakoli, A., Levdik, V., Kormushev, P. Time limits in reinforcement learning. *ICML*, 2018.

[3] Koraleski, A. cuju: o Google Research Football em lote, na CPU ou na GPU. github.com/AndreKoraleski/cuju.

[4] Schulman, J. et al. Proximal policy optimization algorithms. arXiv:1707.06347, 2017.

[5] jidiai. GRF_MARL: políticas pré-treinadas para o 5 contra 5 do Google Research Football.
github.com/jidiai/GRF_MARL.

[6] Ross, S., Gordon, G., Bagnell, D. A reduction of imitation learning and structured prediction to no-regret online
learning. *AISTATS*, 2011.

[7] Rusu, A. A. et al. Policy distillation. *ICLR*, 2016.

[8] Agarwal, R. et al. Deep reinforcement learning at the edge of the statistical precipice. *NeurIPS*, 2021.
