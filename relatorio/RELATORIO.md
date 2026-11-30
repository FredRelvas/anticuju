# DFDMv2: um time de 5 contra 5 no Google Research Football

**Equipe:** Daniel Rios Borges, Davi de Souza Andrade, Frederico Barbosa Relvas e Marcos Vinicius Moreira dos Anjos ·
**Disciplina:** Aprendizado por Reforço, profs. Bruno Brandão e Telma Woerle · dezembro de 2026

<!-- Os números vêm do experimentos/DIARIO.md e de relatorio/dados/; as figuras, de ferramentas/figuras_relatorio.py. -->

## 1. Modelagem do MDP

No torneio, cada time tem um goleiro e quatro jogadores de linha, e a partida dura 3000 passos de 100 ms, ou 5 minutos.
Os goleiros e os jogadores que um time não controla ficam com a IA do jogo, que no torneio joga na dificuldade 0,05 e
quase não faz gol. Treinamos no cuju [3], uma versão do Google Research Football [1], o GRF, que roda milhares de
partidas em lote e reproduz o jogo original passo a passo. As decisões importantes foram conferidas na arena, o GRF
original com o verificador do professor, onde o torneio é jogado. A primeira referência a vencer foi o template do
professor, um agente scripted que corre para a bola e chuta. Esta seção descreve o que mudamos no MDP que o GRF oferece,
e cada mudança veio de um comportamento que observamos nas partidas.

**Estados.** O GRF descreve cada passo com a observação `simple115v2`, um vetor de 115 números por jogador controlado,
com as posições e as velocidades de todos, a bola, a posse e o tipo de lance. Faltavam três informações que mudam a
decisão. A primeira são as ações persistentes. As 8 direções, o sprint e o drible ficam ligados até que uma ação própria
os desligue, e o passe e o chute saem na direção ligada. Sem ver o que estava ligado, a rede não sabia para onde ia o
chute nem se o jogador ia parar. A segunda é o relógio, que deixa o crítico saber quanto falta de partida. A terceira é
o placar, para a política jogar diferente ganhando ou perdendo. Ele entra como a tangente hiperbólica de metade do
saldo, que distingue bem um ou dois gols de diferença e não cresce sem limite numa goleada.

Ainda faltava a posição do próprio jogador. No `simple115v2`, todos os nossos jogadores recebem a mesma lista com as
posições do time, e só um indicador diz qual deles é o controlado. Para saber onde está, a rede teria de cruzar os dois,
uma conta que uma rede pequena aprende mal. Acrescentamos então 14 features egocêntricas, ou seja, medidas a partir do
jogador controlado, como a direção e a distância até a bola, até o gol e até o adversário mais próximo. Com elas, uma
rede treinada para imitar o template passou de 85% para 93% de acerto nas ações dele. Essa observação, a `obs_v2`, com
141 números, é a do agente final.

**Ações.** Mantivemos as 19 ações discretas do jogo, e cada jogador controlado escolhe uma a cada passo. São a ação
`idle`, que não para o jogador, 8 direções, três tipos de passe, chute, carrinho, sprint, drible e as três ações que
soltam a direção, o sprint e o drible.

**Recompensa.** Ficamos com a recompensa padrão do GRF, o placar mais um bônus de avanço. Cada gol vale ±1, e o bônus
paga +0,1 na primeira vez que o time leva a bola além de cada uma de 10 faixas, do meio-campo até perto do gol
adversário. Os primeiros ataques da partida recolhem todo o bônus, e no resto do jogo o sinal é só o placar. Testamos um
shaping denso, que pagava a posse e o avanço a cada passo e punia a perda da bola, porque com 4 jogadores a IA ficava com
a bola parada no pé 32% do tempo sem que nenhum dos nossos fosse buscá-la. A bola parada caiu para 2%, mas o saldo
ficou igual ao do mesmo treino sem shaping, `b1_shaping` contra `b1_ref`. Controlando um só jogador, como fizemos
depois, a bola parada já quase não acontecia, e o shaping saiu. Ele voltou nas duas últimas fases, pequeno e só para o
passe. O passe curto que chega a um companheiro livre paga +0,05, o passe ou o chutão que o adversário recolhe custa
0,05, e o gol de uma posse com pelo menos um passe completo vale 1,2.

**Fim de episódio.** Um gol não encerra a partida, então todo episódio acaba pelo relógio. Como o relógio está na
observação, esse fim pode ser terminal, num MDP com o tempo no estado, como recomendam Pardo et al. [2]. A alternativa
seria tratá-lo como um corte e estimar com o crítico o que viria depois. No `b1_bootstrap`, que fez isso, o saldo contra
a IA ficou em +0,38, contra +0,98 com o fim terminal, uma diferença dentro do ruído de uma seed, e o fim continuou
terminal.

**Fator de desconto.** O fator de desconto γ é a fração do valor que uma recompensa guarda a cada passo de espera.
Quanto mais perto de 1, menos ela perde e mais longe a política enxerga. Com γ = 0,993, um gol daqui a 14 s vale cerca
de um terço de um gol imediato, e com γ = 0,997 vale dois terços, o que estende o horizonte de 14 s para 33 s. No
começo, o `b1_gamma997` venceu a IA por mais, mas perdeu do template do mesmo jeito, como mostra a tabela 4, e o γ ficou
em 0,993 até a fase 6. Num treino longo, a partir de um time que já joga bem, o 0,997 venceu o mesmo treino com 0,993, e
o 0,999 perdeu, como mostra a seção 3.5. O agente final usa 0,997.

**Jogadores controlados.** A arena permite controlar de 1 a 4 jogadores de linha, e esta foi a decisão mais demorada.
Com 1 jogador, o PPO aprendeu cedo a chutar, mas os outros três jogavam como a IA fraca do torneio, e isso limitava o
time. Com os 4, o PPO quase não chutava. Uma explicação compatível com os dados é que três em cada quatro amostras vêm
de jogadores sem a bola, e o crédito de um gol se dilui entre os quatro. A saída foi começar com 1 e depois passar para
os 4, o que chamamos de 1→4. Partindo da mesma rede, o 1→4 venceu o time que continuou com 1 por mais de 2 gols por
partida, no cuju e na arena. O agente final controla os 4 com uma rede compartilhada, e cada um recebe a própria
observação.

## 2. Pipeline de treino do agente final

O agente final, o `r10_de_sopa`, é o fim de uma linhagem de nove fases. Cada fase parte da rede da anterior e muda uma
coisa, o professor, os adversários, o peso da âncora ou a duração, sempre com o PPO [4] e os hiperparâmetros da
tabela 3. Numa RTX 4090 do LAB150, uma fase de 100M passos leva pouco mais de uma hora, e uma de 1,5B, cerca de 20 h.
Explicamos primeiro as peças das fases, e a tabela 1 as resume, com quanto cada uma durou e o que decidiu a passagem
para a seguinte.

**O professor e a destilação.** Os 9 times do GRF MARL [5] são políticas públicas treinadas para o 5 contra 5, que
convertemos para rodar em lote. Eles venciam os nossos times por 0,5 a 8,5 gols por partida, e um deles, o
PassingMain_v2, virou o professor. Na fase 1, a nossa rede, o aluno, aprende com ele por destilação com DAgger [6]. O
aluno joga, o professor diz o que faria em cada estado que o aluno visita, e a loss é a divergência KL da política do
professor para a do aluno, mais a loss do crítico. Um aluno que ainda joga mal quase não chega às jogadas boas, e sem
passar por elas não aprende o que fazer nelas. Por isso, no começo da fase, cada partida sorteia a cada passo se executa
a ação do professor ou a do aluno, com metade de chance para cada. A chance do professor cai em linha reta até zero no
meio da fase, e daí em diante só o aluno joga.

**A âncora.** Da fase 2 em diante, o PPO otimiza o placar, e a loss ganha a mesma divergência KL, com um peso β. Esse
termo funciona como uma âncora. A política pode mudar onde isso rende gols, mas paga por se afastar do professor, e β
diz quanto. Ao longo das fases, β cai de 0,2 para 0,02.

**Os adversários.** Cada lote mistura partidas contra adversários fixos, os 9 do GRF MARL, o template e a IA, com
partidas de self-play, contra redes da nossa linhagem. Da fase 4 em diante entra também o Omega Student, o aluno de
outra equipe da turma, usado com permissão, que vencia o nosso campeão. A tabela 2 mostra como o lote se divide.

**A liga e o portão.** Das fases 4 a 6, o treino é uma liga. Cada rodada treina um candidato a partir do campeão, e
redes exploiter, treinadas só para vencê-lo, procuram buracos nele. O melhor exploiter entra no pool. Da fase 5 em
diante, o candidato só vira campeão se passar num portão. Ele precisa vencer o campeão com o IC 95%, a faixa em que a
diferença verdadeira provavelmente está, inteiro acima de zero, e não pode piorar com significância contra os 9 do GRF
MARL, o Omega, o template e três redes reservadas. As reservadas nunca entram no treino, e uma queda contra elas
indicaria vício, um time que só vence quem viu no treino. São 128 partidas contra cada adversário e 256 contra o
campeão, no cuju.

| Fase | Run | O que muda e por quê | Passos | Treino | O que decidiu a passagem |
|---|---|---|---:|---:|---|
| 1. Destilação | `b4_dest_passe_s2` | Aprender com o PassingMain_v2, porque os 9 do GRF MARL venciam os nossos | 50M | 36 min | As duas seeds em 1º e 2º de 31 num torneio com os 9 do GRF MARL, na arena |
| 2. PPO com âncora | `b4b_kl_fixo_s2` | PPO com β = 0,2, fixo | 100M | 73 min | 1º de 37 com os 9, sem derrota contra eles; com β caindo a zero, os alunos caem |
| 3. Geração 2 | `b4c_geracao2` | No pool, o campeão, a outra seed, o aluno do GKBug e o exploiter do campeão | 100M | 75 min | +0,75 contra o campeão na arena |
| 4. Liga, rodada 1 | `b8_principal_r1` | O Omega no lote, porque vencia o campeão; β = 0,1 | 100M | 75 min | +0,66 contra o campeão no cuju e 12–5–3 na arena |
| 5. Liga, rodada 2 | `b8_principal_r2` | Peso 3 para o defense_v3 e o Omega, os mais difíceis da rodada 1; β = 0,05 | 100M | 79 min | +0,25 [+0,06, +0,43] no portão |
| 6. Liga, rodada 4 | `b8_principal_r4` | β = 0,02; no pool, o melhor exploiter, que empata com o campeão | 100M | 78 min | +0,40 [+0,19, +0,60] no portão |
| 7. Treino longo | `b11_longo_gamma997` | 15 vezes mais passos e γ = 0,997 | 1,5B | 19,9 h | +1,05 [+0,84, +1,25] no portão |
| 8. Passe | `r8_jogada02` | O shaping de passe e o gol de jogada, porque só 1 em 10 gols contra a IA saía de jogada com passe | 1,5B | 19,7 h | +0,30 [+0,22, +0,37] contra a fase 7, em 2.048 partidas |
| 9. Sopa | `r10_de_sopa` | A sopa de quatro continuações da fase 7, a 8 entre elas, e mais 1,5B passos | 1,5B | 19,3 h | +0,41 [+0,27, +0,55] contra a fase 8, em 512 partidas |

Tabela 1: As fases do agente final, com o tempo de treino numa RTX 4090. A rodada 3 da liga, sem âncora, não passou no
portão, e a rodada 4 parte da 2. Os saldos são por partida, no cuju, com o IC 95%.

**Os treinos longos e a sopa.** Nas fases 7 a 9, cada treino dura 1,5B passos, 15 vezes uma rodada da liga, com o
mesmo lote, β = 0,02 e γ = 0,997, e a fase 8 acrescenta o shaping de passe da seção 1. A fase 9 parte de uma sopa de
modelos [9], a média dos pesos de quatro redes que continuaram a fase 7 por 1,5B passos cada, a fase 8 entre elas. Como
as quatro partem da mesma rede, a média ainda joga como elas. No total, a linhagem do agente final soma 9,6B passos e
~125 h de GPU, das quais ~59 h nos três treinos que só entram pela sopa.

**A submissão.** A submissão é a rede em numpy, determinística, com a mesma conversão da observação do treino,
conferida bit a bit. Quando a bola fica parada por 3 s, o agente joga como o template, que vai na bola, porque a
política determinística às vezes repetia "pare" até o fim da partida, como conta a seção 3.1. Cada exportação reproduz
as 800 ações do probe, o teste de reprodução do verificador, e leva 0,15 ms por decisão, contra um limite de 20 ms. O
código do treino, as configs de cada fase e os checkpoints dos campeões estão em github.com/FredRelvas/anticuju.

| Fases | GRF MARL e Omega | Self-play | Template | IA |
|---|---:|---:|---:|---:|
| 1 | 50% | — | — | 50% |
| 2 e 3 | 50% | 30% | 10% | 10% |
| 4 a 9 | 40% | 45% | 10% | 5% |

Tabela 2: A divisão das partidas do lote. Na fase 1, a IA joga a 0,05, 0,6 e 1,0. No self-play, o adversário de cada update é uma versão anterior fixa, como um
campeão ou o melhor exploiter, em 60% dos updates, 50% na fase 3 e nenhum na 2. Nos outros, é uma cópia recente da
própria rede em treino.

| Hiperparâmetro | Valor |
|---|---|
| Ambientes × passos por rollout | 4.096 × 64, ou 262.144 amostras por update |
| Épocas × minibatches | 4 × 64 |
| Clip da política e do valor | 0,2 |
| lr | 1e-3 na destilação; 3e-4 → 3e-5, linear, nas fases 2 a 7; 3e-5 na 8; 1e-4 → 3e-5 na 9 |
| Coeficiente de entropia | 0,005 |
| γ, λ | 0,993 até a fase 6 e 0,997 depois; 0,95 |
| Rede | Ator e crítico separados, MLP 2 × 256, tanh |
| Observação | Normalizada por média e variância correntes, guardadas na rede para ir junto na submissão |
| Peso da âncora, β | 0,2 nas fases 2 e 3, 0,1 na 4, 0,05 na 5 e 0,02 depois |
| Cópias no self-play | Uma a cada 20 updates, as 20 últimas, a mais nova com 30% de chance |

Tabela 3: Hiperparâmetros.

## 3. Experimentos e resultados

O enunciado resume esta seção numa pergunta, por que não simplesmente usar um PPO padrão? A resposta curta é que o PPO
sozinho não acha a estrutura de jogo que vence os times organizados. O que nos levou adiante foi mudar de onde o time
aprende, primeiro imitando o template e depois um time organizado, com o PPO refinando. Medimos cada time pelo saldo,
gols feitos menos sofridos por partida, e a figura 1 resume a evolução.

![Saldo de cada campeão contra três adversários](figuras/rel_fig1_saldo.png)

Figura 1: Os times que imitam o template ganham dele e perdem do Omega e do PassingMain_v2. Da destilação em diante,
o saldo contra os três sobe junto até o r10, o agente final. Saldo médio de 64 partidas no cuju, com o IC 95%. O ponto
vazado é a rodada 3, que não passou no portão. <!-- dados: relatorio/dados/perfil_estilo/perfil_1311.csv e perfil_3011.csv -->

### 3.1 O PPO padrão basta?

Com os 4 jogadores e 100M passos, o PPO aprendeu a vencer a IA, mas quase não chutava e perdia do template por cerca de
4 gols por partida na arena, como mostra a tabela 4. Com um jogador só, aprendeu a chutar e quase empatou com o template.
Dobrar o treino não mudou o quadro.

| Agente e run | Passos | Rating | × template | × IA 0,05 |
|---|---:|---:|---:|---:|
| Template, a referência | — | 1405 [1345, 1491] | — | +1,95 |
| 4 jogadores, `b1c_4para4` | 200M | 1194 [1144, 1245] | −3,25 | +1,65 |
| 1 → 4 jogadores, `b1c_1para4` | 200M | 1102 [1048, 1157] | −2,45 | +12,05 |
| 1 jogador, `b1_agentes1` | 100M | 1088 [1025, 1143] | −0,55 | +5,75 |
| 4 jogadores, `b1_ref` | 100M | 1076 [1036, 1134] | −4,20 | +1,15 |
| γ = 0,997, `b1_gamma997` | 100M | 1050 [997, 1097] | −3,90 | +2,35 |
| IA 0,05, `builtin` | — | 798 [742, 850] | −1,95 | — |

Tabela 4: O PPO padrão no torneio da `b1c` na arena, com 20 partidas por par. O rating Bradley–Terry resume todas
as partidas num número por time, na escala Elo, com o IC 95%. As outras colunas são o saldo por partida.
<!-- dados: relatorio/arena/b1c/ -->

**Três lições do começo valeram para o projeto todo.** Com 4 minibatches por época, cada update mudava tão pouco a
política que ela não saía do aleatório, e com 64 o PPO aprende. O ponto de partida importa. O PPO do zero ficou abaixo
de zero contra a IA, e o mesmo PPO partindo de uma imitação da IA chegou a +1,00. E, com a bola parada no pé do
adversário, a política determinística repetia "pare" até o fim da partida, e daí veio a regra da bola parada na
submissão.

**Resposta.** Não. O PPO padrão vence a IA, mas não passa do template, com 4 jogadores, com 1 ou com o dobro de treino.

### 3.2 Imitar o template ajuda?

Na receita v2, a rede primeiro imita o template por behavior cloning, copiando a ação dele em cada estado de partidas
gravadas, e depois treina com PPO. Foi o primeiro time a vencer o template, por cerca de 3 gols por partida na arena, em
3 seeds. O PPO do zero com a mesma observação ficou perto do empate, então o ganho veio da imitação. Passar a controlar
os 4 a partir daí, o 1→4, rendeu quase 4 gols por partida a mais.

**O time atacava sempre pelo mesmo lado.** O 1→4 atacava 97% das vezes pelo lado de baixo, onde a IA deixa um só
defensor, e com o campo espelhado perdia da IA mais forte. Espelhar metade das partidas do treino, no `b3c_espelho`,
corrigiu isso.

**O self-play levou ao enxame.** Depois de 100M passos de self-play em liga, no `b3_liga_s1`, o time vencia todas as
nossas versões anteriores por cerca de 8 gols, mas perdia dos 9 do GRF MARL por cerca de 2. Ele jogava em enxame, com
dois ou três dos quatro jogadores em volta da bola e quase nenhum passe. O enxame vence quem também corre para a bola,
como o template, a IA e as nossas versões, e perde de quem se organiza.

**Resposta.** Sim. Imitar rendeu mais que qualquer ajuste do PPO, mas essa linhagem joga em enxame, que perde dos times
organizados.

### 3.3 Como vencer os times organizados?

Em vez de esperar que o PPO descobrisse sozinho como se organizar, destilamos um time do GRF MARL, o PassingMain_v2. A
destilação difere da imitação do template em dois pontos. Ela copia a distribuição inteira de ações do professor, e não
só a ação escolhida, e faz isso nos estados que o próprio aluno visita, e não em partidas gravadas antes, na linha de
Rusu et al. [7]. Em 50M passos, as duas seeds do aluno ficaram em 1º e 2º entre 31 times num torneio com os 9 do GRF
MARL na arena. Depois disso, o PPO só melhorou com a âncora. Com β fixo em 0,2, o aluno ficou em 1º de 37, sem perder
de nenhum dos 9, e com β caindo a zero os alunos caíram no torneio.

**O que o professor trouxe foi a organização.** Vimos o enxame nos vídeos das partidas e o medimos pela distância média
entre companheiros, em 64 partidas contra o template, o Omega e o PassingMain_v2, como mostra a figura 2. A nossa
linhagem própria joga com os companheiros a 7–9 m uns dos outros, quase sem passes, e perde do Omega por 4 a 6 gols. Os alunos jogam num 2-2, com dois na frente e dois
atrás, a 26 m uns dos outros, e trocam 30 a 40 passes por partida. Os times com os companheiros a 15 m ou mais ficam
perto do empate com o Omega, ou acima.
<!-- dados: relatorio/dados/perfil_estilo/perfil_1311.csv, perfil_1511.csv e perfil_3011.csv -->

**Resposta.** Copiando um time organizado. A destilação trouxe o 2-2, e a âncora o manteve enquanto o PPO melhorava o
resto.

| Rodada | β | Contra o campeão anterior | Contra o Omega | Ações iguais às do professor |
|---|---:|---:|---:|---:|
| r2 | 0,05 | +0,25 [+0,06, +0,43] | +0,91 | 42% |
| r3 | 0 | −1,43 [−1,65, −1,20] | +0,30 | 16% |
| r4 | 0,02 | +0,40 [+0,19, +0,60] | +1,50 | 39% |

Tabela 5: As rodadas da liga num torneio no cuju, com 128 a 256 partidas por par, em saldo por partida. As ações
iguais às do PassingMain_v2 são medidas nos jogos contra as redes reservadas.

![Espaçamento do time e saldo contra o Omega](figuras/rel_fig2_estilo.png)

Figura 2: Saldo contra o Omega pela distância média entre companheiros nos jogos contra os três adversários da
figura 1, com 64 partidas por ponto e o IC 95%. O v2 controla 1 jogador, e os outros 3 são da IA.
<!-- dados: relatorio/dados/perfil_estilo/perfil_1311.csv, perfil_1511.csv e perfil_3011.csv -->

### 3.4 Quanto pesar a âncora?

Na liga, cada rodada parte do campeão e afrouxa a âncora, como mostra a tabela 5. Medimos o estilo pela fração das
jogadas em que a nossa rede escolhe a mesma ação que o professor. Até β = 0,02, o time melhora a cada rodada e essa
fração fica perto de 40%. Sem âncora, na rodada 3, ela cai para 16%, e o time piora contra todos, menos o template.

**Mais treino não substitui a âncora.** Para ver se o PPO solto só precisava de mais tempo, rodamos dois treinos sem
âncora com 2,5B passos, 25 vezes o maior treino anterior. O PPO desmonta o 2-2 nos primeiros 0,3 a 0,5B passos, e o
saldo contra o r4 cai para perto de −2 e volta a subir devagar, sem passar de zero, como mostra a figura 3. No fim, só
9% das ações são iguais às do professor. O lote não explica a queda. Sem o template e a
IA, surge um bloco baixo no lugar de um atacante fixo, e, em 100M sem âncora só com adversários fixos ou só com
self-play, as ações iguais às do professor caem igual, de 33% para 13–14%, no `b10_origem_enxame`.

![Saldo dos treinos longos contra o r4](figuras/rel_fig3b_longos.png)

Figura 3: O saldo dos dois treinos longos sem âncora contra o r4, `b9_livre`, com o template e a IA no lote, e
`b9_livre_organizado`, sem eles, com 64 partidas por ponto. As linhas são médias móveis. <!-- dados: relatorio/dados/b9_livre/curvas.csv, média móvel de 7 pontos -->

**Resposta.** Pouco, mas não zero. Com β = 0,02 o time melhora e mantém o 2-2. Sem âncora, nem 25 vezes mais treino
recupera o que se perde.

### 3.5 Treinar mais com a âncora ajuda?

Sem a âncora, 25 vezes mais treino não alcançou o r4. Com ela, o PPO continuou a melhorar. O b11, 1,5B passos a partir
do r4 com β = 0,02 e γ = 0,997, vence o r4 por mais de um gol por partida, a maior margem de um portão, com o mesmo
estilo, 40% das ações iguais às do professor. A seed 2 repete o ganho, com +0,84, e o γ importa. Com 0,993 ou 0,999, o
mesmo treino perde do b11, como mostra a tabela 6.

**Daí em diante, cada geração rendeu menos.** Mais 1,5B a partir do b11 renderam até +0,32 contra ele. O shaping de
passe dobrou os passes curtos certos contra o b11 sem mudar o saldo. A sopa sem treino
empatou com o r8, e mais 1,5B a partir da sopa ou do r8 deram times que empatam entre si, então o ganho do r10 veio mais
da geração a mais que da sopa.

| Comparação | Saldo [IC 95%] |
|---|---:|
| b11 contra o r4 | +1,05 [+0,84, +1,25] |
| b11 contra o mesmo com γ = 0,993 | +0,45 [+0,27, +0,63] |
| γ = 0,999 contra o b11 | −0,25 [−0,45, −0,05] |
| Mais 1,5B do b11 contra o b11 | +0,32 [+0,26, +0,39] |
| r8, com o passe, contra o b11 | +0,30 [+0,22, +0,37] |
| Sopa, sem treino, contra o r8 | −0,04 [−0,23, +0,16] |
| Mais 1,5B do r8 contra o r8 | +0,29 [+0,15, +0,43] |
| r10 contra o r8 | +0,41 [+0,27, +0,55] |
| r10 contra mais 1,5B do r8 | +0,12 [−0,02, +0,25] |

Tabela 6: Os treinos longos no cuju, com β = 0,02, em 256 a 2.048 partidas. Os runs fora da tabela 1 são o
`r5_longo`, o `r9_gamma999`, o `r7_lr1e4`, a `sopa_4` e o `r10_de_r8`.
<!-- dados: relatorio/dados/b11_longo/, r7_b11/, r8_jogada/, r9_gamma999/, r10_geracao/ e torneio_cuju/; DIARIO de 20/11 a 27/11 -->

**Resposta.** Sim, com a âncora. O treino longo com γ = 0,997 deu o maior salto desde a destilação, e depois cada
geração somou cerca de 0,3 gol por partida.

| Experimento | Motivação | Resultado |
|---|---|---|
| Planejador com o simulador, MPC de 16 passos, `mpc_oraculo` | O aluno perdia do defense_v3 | −0,63 → +2,38, mas 75–112 ms por decisão; imitado, `b4c_plano`, empata |
| Modelo de mundo aprendido, `treino/mundo.py` | Planejar sem o simulador | +0,56 → −0,59 |
| Seletor de estilo, `seletor_v2` | Cada aluno perdia de um time | Melhor contra os 9, perde dos alunos |
| Memória da partida ou rede 3 × 512, `b4c_memoria` e `b5_grande` | Adaptar ao adversário, capacidade | Empate |
| Sortear a T = 0,3 ou média de 3 redes | Subia no cuju | O ganho some na arena |

Tabela 7: Experimentos descartados.

### 3.6 O que não entrou no agente final

A tabela 7 resume o que ficou de fora, comparado ao campeão da época. Mudar a forma de decidir rendeu pouco ou não
coube no tempo da arena, e ganhos do cuju às vezes sumiram nela.

### 3.7 O agente final contra baselines e versões anteriores

Contra a IA do jogo, o agente final vence em todas as dificuldades, por menos quanto mais forte a IA, de +5,5 gols por
partida na dificuldade do torneio a +0,7 na mais alta, como mostra a tabela 8.

**O que muda com a dificuldade é o adversário.** A dificuldade vale só para o outro time. O nosso goleiro fica na
0,05, e os quatro de linha são a mesma rede, que não muda de estilo, com 21–22 m entre companheiros e 15 a 19 passes
pedidos por partida em todas. A IA mais forte fica mais com a bola, 39% do tempo contra 31%, e defende melhor, e o
agente final chuta menos e converte menos, de 19 gols a cada 100 chutes para 6.

| IA | V–E–D | Saldo [IC 95%] | Chutes | Gols a cada 100 chutes |
|---|---:|---:|---:|---:|
| 0,05 | 64–0–0 | +5,53 [+5,11, +5,95] | 30 | 19 |
| 0,3 | 60–3–1 | +3,39 [+2,94, +3,84] | 26 | 14 |
| 0,6 | 59–5–0 | +2,77 [+2,36, +3,17] | 23 | 13 |
| 0,95 | 36–23–5 | +0,97 [+0,63, +1,31] | 22 | 6 |
| 1,0 | 35–21–8 | +0,70 [+0,44, +0,97] | 19 | 6 |

Tabela 8: O `r10_de_sopa` contra a IA do jogo, com 64 partidas por dificuldade no cuju e a regra da bola parada. Chutes
por partida. <!-- dados: relatorio/dados/agente_final/dificuldade_r10.json -->

Na arena, o agente final jogou 20 partidas contra o `random`, que sorteia ações, o `builtin`, a IA do jogo no time
todo, e cada uma das 11 versões anteriores, sem perder no saldo de nenhuma, como mostra a tabela 9. Vence as fases 1 a
6 com o IC acima de zero, por menos quanto mais recente a versão, e empata com o b11 e o r8, como em 60 partidas contra
cada um em 27/11. Nenhuma partida foi perdida por erro ou por estourar o tempo.

| Adversário | V–E–D | Saldo [IC 95%] |
|---|---:|---:|
| r8, fase 8 | 6–9–5 | +0,05 [−0,72, +0,82] |
| b11, fase 7 | 10–4–6 | +0,50 [−0,29, +1,29] |
| r4, fase 6 | 15–2–3 | +1,25 [+0,46, +2,04] |
| Rodada 2, fase 5 | 16–3–1 | +1,75 [+1,07, +2,43] |
| Rodada 1, fase 4 | 17–3–0 | +1,80 [+1,12, +2,48] |
| Geração 2, fase 3 | 18–2–0 | +2,55 [+1,80, +3,30] |
| KL fixo, fase 2 | 18–2–0 | +2,75 [+2,01, +3,49] |
| Aluno do passe, fase 1 | 18–1–1 | +2,70 [+1,89, +3,51] |
| Liga s1, 1→4 s3 e receita v2 | 60–0–0 | +6,10 a +12,40 |
| `builtin` | 20–0–0 | +5,60 [+4,77, +6,43] |
| `random` | 20–0–0 | +12,75 [+11,19, +14,31] |

Tabela 9: O agente final na arena, 20 partidas por adversário, com os lados alternados e o IC 95%. As fases são as
da tabela 1. <!-- dados: relatorio/arena/final_r10/torneio/matches.jsonl; as 60 partidas contra o r8 e o b11, relatorio/dados/r10_geracao/arena_2711.md -->

## 4. Discussão

**O que funcionou.** O que mais rendeu foi mudar de onde o time aprende, imitando o template e depois destilando um
time organizado. O PPO entrou como refinamento, com uma âncora que segura a estrutura do professor, e com ela treinar 15
vezes mais, com γ maior, deu o maior salto depois da destilação. Medir bem também foi decisivo. Torneios de centenas de
partidas, intervalos de confiança, um portão que exige vencer sem piorar contra ninguém e redes reservadas evitaram
trocar o campeão por ruído.

**O que não funcionou, e por quê.** O PPO solto nunca achou a estrutura espaçada. Do zero ou da imitação, ele chega ao
enxame, e, partindo do 2-2 sem âncora, aproxima os jogadores e piora, mesmo com 2,5B passos. O shaping de passe mudou o
jogo sem mudar o saldo.

**Limitações do agente final.** Ele depende de um professor externo, e 40% das ações dele ainda são iguais às do
PassingMain_v2. Contra os times organizados, cria 21 a 24 chutes por partida, um terço do que cria diante do template.
Contra a IA mais forte, vence por menos que o enxame do 1→4, +0,70 contra +2,75. E as seeds são poucas. A seed 2 do b11
e as seeds 2 e 3 do r8 repetiram o ganho, mas a sopa e o r10 têm uma seed, abaixo das 5 por variante, com IQM e IC por
bootstrap, que as boas práticas pedem [8].

**O que testaríamos em seguida.** A geração a mais rendeu quase o mesmo a partir do r8 e da sopa, e o r10 ainda
melhorava no fim do treino. Separaríamos os dois efeitos com mais seeds e uma sopa de seeds de uma mesma receita, como em
[9]. O pool do r10 põe em dobro quem empata com o
time, uma versão fixa do sorteio por dificuldade do AlphaStar [10], que valeria tornar adaptativa. E atacaríamos a
finalização com cenários próprios de contra-ataque e de saída de bola, com o bloco baixo e o atacante fixo dos treinos
sem âncora como adversários.

**Uso de IA.** Usamos o Claude Opus 5.5, da Anthropic, pelo Claude Code, em praticamente todo o projeto, do código do
treino e das baterias no LAB150 à análise dos resultados, às figuras e à redação deste relatório. As decisões, como o
que testar e quando trocar o agente da submissão, ficaram com a equipe.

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

[9] Wortsman, M. et al. Model soups: averaging weights of multiple fine-tuned models improves accuracy without
increasing inference time. *ICML*, 2022.

[10] Vinyals, O. et al. Grandmaster level in StarCraft II using multi-agent reinforcement learning. *Nature*, 2019.
