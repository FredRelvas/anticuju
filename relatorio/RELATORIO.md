# anticuju: um time de 5 contra 5 no Google Research Football

**Equipe:** Daniel Rios Borges, Davi de Souza Andrade, Frederico Barbosa Relvas e Marcos Vinicius Moreira dos Anjos ·
**Disciplina:** Aprendizado por Reforço, profs. Bruno Brandão e Telma Woerle · novembro de 2026

> RASCUNHO de 23/11. Falta o nome do time. Os nomes em `código` são os runs.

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
depois, a bola parada já quase não acontecia, e o shaping saiu.

**Fim de episódio.** Um gol não encerra a partida, então todo episódio acaba pelo relógio. Como o relógio está na
observação, esse fim pode ser terminal, num MDP com o tempo no estado, como recomendam Pardo et al. [2]. A alternativa
seria tratá-lo como um corte e estimar com o crítico o que viria depois. No `b1_bootstrap`, que fez isso, o saldo contra
a IA ficou em +0,38, contra +0,98 com o fim terminal, uma diferença dentro do ruído de uma seed, e o fim continuou
terminal.

**Fator de desconto.** O fator de desconto γ é a fração do valor que uma recompensa guarda a cada passo de espera.
Quanto mais perto de 1, menos ela perde e mais longe a política enxerga. Com γ = 0,993, o nosso padrão, um gol daqui a
14 s vale cerca de um terço de um gol imediato, e com γ = 0,997 vale dois terços, o que estende o horizonte de 14 s para
33 s. O `b1_gamma997` venceu a IA por mais, mas perdeu do template do mesmo jeito, como mostra a tabela 3, e o γ ficou
em 0,993.

**Jogadores controlados.** A arena permite controlar de 1 a 4 jogadores de linha, e esta foi a decisão mais demorada.
Com 1 jogador, o PPO aprendeu cedo a chutar, mas os outros três jogavam como a IA fraca do torneio, e isso limitava o
time. Com os 4, o PPO quase não chutava. Uma explicação compatível com os dados é que três em cada quatro amostras vêm
de jogadores sem a bola, e o crédito de um gol se dilui entre os quatro. A saída foi começar com 1 e depois passar para
os 4, o que chamamos de 1→4. Partindo da mesma rede, o 1→4 venceu o time que continuou com 1 por mais de 2 gols por
partida, no cuju e na arena. O agente final controla os 4 com uma rede compartilhada, e cada um recebe a própria
observação.

## 2. Pipeline de treino do agente final

O agente final é o fim de uma linhagem de seis fases. Cada fase parte da rede da anterior e muda uma coisa, o professor,
os adversários ou o peso da âncora, sempre com o PPO [4] e os hiperparâmetros da tabela 2. Uma fase de 100M passos leva
pouco mais de uma hora numa RTX 4090 do LAB150. Explicamos primeiro as peças das fases, e a tabela 1 as resume, com
quanto cada uma durou e o que decidiu a passagem para a seguinte.

**O professor e a destilação.** Os 9 times do GRF MARL [5] são políticas públicas treinadas para o 5 contra 5, que
convertemos para rodar em lote. Eles venciam os nossos times por 0,5 a 8,5 gols por partida, e um deles, o
PassingMain_v2, virou o professor. Na fase 1, a nossa rede, o aluno, aprende com ele por destilação com DAgger [6]. O
aluno joga, o professor diz o que faria em cada estado visitado, e a loss é a divergência KL da política do professor
para a do aluno, mais a loss do crítico. No começo, metade das partidas segue a ação do professor, e essa fração cai a
zero na primeira metade da fase.

**A âncora.** Da fase 2 em diante, o PPO otimiza o placar, e a loss ganha a mesma divergência KL, com um peso β. Esse
termo funciona como uma âncora. A política pode mudar onde isso rende gols, mas paga por se afastar do professor, e β
diz quanto. Ao longo das fases, β cai de 0,2 para 0,02.

**Os adversários.** Cada lote mistura os 9 do GRF MARL, o template, a IA, cópias da própria rede e, a partir da fase 4,
o Omega Student, o aluno de outra equipe da turma, usado com permissão, que vencia o nosso campeão. No self-play da liga,
a cada update o adversário é, com 60% de chance, uma rede de um pool fixo de versões anteriores, jogando como no
torneio, e, senão, uma cópia recente, a mais nova com 30% de chance ou uma das 20 últimas.

**A liga e o portão.** Das fases 4 a 6, o treino é uma liga. Cada rodada treina um candidato a partir do campeão, e
redes exploiter, treinadas só para vencê-lo, procuram buracos nele. O melhor exploiter entra no pool. Nas fases 5 e 6, o
candidato só vira campeão se passar num portão. Ele precisa vencer o campeão com o IC 95%, a faixa em que a diferença
verdadeira provavelmente está, inteiro acima de zero, e não pode piorar com significância contra os 9 do GRF MARL, o
Omega, o template e três redes reservadas. As reservadas nunca entram no treino, e uma queda contra elas indicaria
vício, um time que só vence quem viu no treino. São 128 partidas contra cada adversário e 256 contra o campeão, no cuju.

No total, foram 550M passos e 6,9 h de GPU, mais ~5 h de avaliações na CPU. O campeão da rodada 4, o r4, é o agente
final.

**A submissão.** A submissão é a rede em numpy, determinística, com a mesma conversão da observação do treino,
conferida bit a bit. Quando a bola fica parada por 3 s, o agente joga como o template, que vai na bola, porque a
política determinística às vezes repetia "pare" até o fim da partida, como conta a seção 3.1. Cada exportação reproduz
as 800 ações do probe, o teste de reprodução do verificador, e leva 0,14 ms por decisão, contra um limite de 20 ms.

| Fase e run | O que muda e por quê | Passos | Treino na GPU | Lote | O que decidiu a passagem |
|---|---|---:|---:|---|---|
| 1. Destilação, `b4_dest_passe_s2` | Aprender com o PassingMain_v2, porque os 9 do GRF MARL venciam os nossos | 50M | 36 min | 50% GRF, 50% IA a 0,05, 0,6 e 1,0 | As duas seeds ficam em 1º e 2º de 31 no torneio do GRF MARL na arena |
| 2. PPO com âncora, `b4b_kl_fixo_s2` | PPO com β = 0,2, fixo | 100M | 73 min | 50% GRF, 30% SP, 10% T, 10% IA | 1º de 37 no GRF MARL, sem derrota contra os 9; com β caindo a zero, os alunos caem |
| 3. Geração 2, `b4c_geracao2` | Pool com o campeão, a outra seed, o aluno do GKBug e o exploiter do campeão | 100M | 75 min | Idem | +0,75 contra o campeão na arena |
| 4. Liga, rodada 1, `b8_principal_r1` | Omega no lote, porque vencia o campeão; β = 0,1 | 100M | 75 min | 40% GRF e Ω, 45% SP, 10% T, 5% IA | +0,66 contra o campeão no cuju e 12-5-3 na arena |
| 5. Liga, rodada 2, `b8_principal_r2` | Peso 3 para o defense_v3 e o Omega, os mais difíceis da rodada 1; β = 0,05 | 100M | 79 min | Idem | +0,25 [+0,06, +0,43] no portão |
| 6. Liga, rodada 4, `b8_principal_r4` | β = 0,02; no pool, o melhor exploiter, que empata com o campeão | 100M | 78 min | Idem | +0,40 [+0,19, +0,60] no portão |

Tabela 1: As fases do agente final. A rodada 3 da liga, sem âncora, não passou no portão, e a rodada 4 parte da 2.
No lote, GRF são os 9 do GRF MARL, Ω é o Omega, SP é self-play, T é o template e IA é a IA do jogo.

| Hiperparâmetro | Valor |
|---|---|
| Ambientes × passos por rollout | 4.096 × 64, ou 262.144 amostras por update |
| Épocas × minibatches | 4 × 64 |
| Clip da política e do valor | 0,2 |
| lr | 3e-4 → 3e-5, linear |
| Coeficiente de entropia | 0,005 |
| γ, λ | 0,993, 0,95 |
| Rede | Ator e crítico separados, MLP 2 × 256, tanh |
| Observação | Normalizada por média e variância correntes, guardadas na rede para ir junto na submissão |
| Peso da âncora, β | 0,2 → 0,1 → 0,05 → 0,02, nas fases 2 a 6 |

Tabela 2: Hiperparâmetros, iguais em todas as fases, menos o β e a lr da destilação, de 1e-3.

## 3. Experimentos e resultados

O enunciado resume esta seção numa pergunta, por que não simplesmente usar um PPO padrão? A resposta curta é que o PPO
sozinho não acha a estrutura de jogo que vence os times organizados. O que nos levou adiante foi mudar de onde o time
aprende, primeiro imitando o template e depois um time organizado, com o PPO refinando. Medimos cada time pelo saldo,
gols feitos menos sofridos por partida, e a figura 1 resume a evolução.

![Saldo de cada campeão contra três adversários](figuras/rel_fig1_saldo.png)

Figura 1: Os times que imitam o template ganham dele e perdem do Omega e do PassingMain_v2. Da destilação em diante,
o saldo contra os três sobe junto até o r4. Saldo médio de 64 partidas no cuju, com o IC 95%. O ponto vazado é a rodada
3, que não passou no portão. <!-- dados: relatorio/dados/perfil_estilo/perfil_1311.csv -->

### 3.1 O PPO padrão basta?

Com os 4 jogadores e 100M passos, o PPO aprendeu a vencer a IA, mas quase não chutava e perdia do template por cerca de
4 gols por partida na arena, como mostra a tabela 3. Com um jogador só, aprendeu a chutar e quase empatou com o template.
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

Tabela 3: O PPO padrão no torneio da `b1c` na arena, com 20 partidas por par. O rating Bradley–Terry resume todas
as partidas num número por time, na escala Elo, com o IC 95%. As outras colunas são o saldo por partida.
<!-- dados: relatorio/arena/b1c/ -->

**Três lições do começo valeram para o projeto todo.** Com 4 minibatches por época, cada update mudava tão pouco a
política que ela não saía do aleatório, no `A0`, e com 64 o PPO aprende. O ponto de partida importa. O PPO do zero,
`cpu_A_ppo_zero`, ficou abaixo de zero contra a IA, e o mesmo PPO partindo de uma imitação da IA, `cpu_B_ppo_bc`,
chegou a +1,00. E, com a bola parada no pé do adversário, a política determinística repetia "pare" até o fim da partida.
Sortear a ação resolvia, mas o time sofria mais gols, e daí veio a regra da bola parada na submissão.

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

![Espaçamento do time e saldo contra o Omega](figuras/rel_fig2_estilo.png)

Figura 2: Saldo contra o Omega pela distância média entre companheiros, nos jogos contra os três adversários da
figura 1. O v2 controla 1 jogador, e os outros 3 são da IA. Cada ponto tem 64 partidas, com o IC 95%.
<!-- dados: relatorio/dados/perfil_estilo/perfil_1311.csv e perfil_1511.csv -->

**O que o professor trouxe foi a organização.** A figura 2 e a tabela 4 comparam o estilo dos nossos times, pelas médias
de 64 partidas contra o template, o Omega e o PassingMain_v2. A nossa linhagem própria joga em enxame, com os
companheiros a 7–9 m uns dos outros, e perde do Omega por 4 a 6 gols. Os alunos jogam num 2-2, com dois na frente e dois
atrás, a 26 m uns dos outros, e trocam 30 a 40 passes por partida. Os times com os companheiros a 15 m ou mais ficam
perto do empate com o Omega, ou acima.

**Resposta.** Copiando um time organizado. A destilação trouxe o 2-2, e a âncora o manteve enquanto o PPO melhorava o
resto.

### 3.4 Quanto pesar a âncora?

Na liga, cada rodada parte do campeão e afrouxa a âncora, como mostra a tabela 5. Medimos o estilo pela fração das
jogadas em que a nossa rede escolhe a mesma ação que o professor. Até β = 0,02, o time melhora a cada rodada e essa
fração fica perto de 40%. Sem âncora, na rodada 3, ela cai para 16%, e o time piora contra todos, menos o template.

**Mais treino não substitui a âncora.** Para ver se o PPO solto só precisava de mais tempo, rodamos dois treinos sem
âncora com 2,5B passos, 25 vezes o maior treino anterior. O PPO desmonta o 2-2 nos primeiros 0,3 a 0,5B passos, e o
saldo contra o r4 cai para perto de −2 e volta a subir devagar, sem passar de zero, como mostra a figura 3. Com mais
tempo, o time solto talvez alcance o r4, mas a um custo 25 vezes maior. Tirar o template e a IA do lote também não
segura a estrutura, só muda o que surge no lugar, um atacante fixo com eles e um bloco baixo sem eles.

| Família | Jogadores perto da bola, de 4 | Distância entre companheiros | Passes | × template | × Omega |
|---|---:|---:|---:|---:|---:|
| Enxame, do 1→4 e da liga | 1,9–2,7 | 7–9 m | 0–6 | +4,8 a +9,7 | −5,6 a −4,5 |
| 2-2, da destilação à rodada 2 | 1,4–1,5 | 26 m | 31–40 | +2,6 a +6,0 | −1,6 a +0,8 |
| Agente final, r4 | 1,6 | 24 m | 27 | +8,2 | +1,1 |

Tabela 4: Três famílias de estilo, em médias de 64 partidas contra o template, o Omega e o PassingMain_v2.

| Rodada | β | × campeão anterior | × 9 GRF MARL | × Omega | × reservados | Ações iguais ao PassingMain_v2 |
|---|---:|---:|---:|---:|---:|---:|
| r2 | 0,05 | +0,25 [+0,06, +0,43] | +1,64 | +0,91 | +7,68 | 42% |
| r3 | 0 | −1,43 [−1,65, −1,20] | +0,11 | +0,30 | +6,12 | 16% |
| r4 | 0,02 | +0,40 [+0,19, +0,60] | +1,55 | +1,50 | +8,06 | 39% |
| 2,5B sem âncora, com template e IA | 0 | −0,79 [−1,02, −0,55] | +0,34 | +0,94 | +6,95 | 9% |
| 2,5B sem âncora, sem template e IA | 0 | −0,69 [−0,90, −0,47] | −0,02 | +0,30 | +3,00 | 9% |

Tabela 5: As rodadas da liga num torneio no cuju, com 128 a 256 partidas por par, e os dois treinos longos,
`b9_livre` e `b9_livre_organizado`. Saldo por partida. As ações iguais às do professor são medidas contra os reservados.

![Ações iguais às do PassingMain_v2 por rodada](figuras/rel_fig3a_kl_estilo.png)

![Saldo dos treinos longos contra o r4](figuras/rel_fig3b_longos.png)

Figura 3: No alto, a fração de ações iguais às do professor ao longo de cada rodada, nas amostras do treino. Embaixo,
o saldo dos treinos longos sem âncora contra o r4, com 64 partidas por ponto. As linhas são médias móveis.
<!-- dados: relatorio/dados/perfil_estilo/acerto_prof_rodadas.csv, média móvel de 15 updates; relatorio/dados/b9_livre/curvas.csv, média móvel de 7 pontos -->

**Resposta.** Pouco, mas não zero. Com β = 0,02 o time melhora e mantém o 2-2. Sem âncora, nem 25 vezes mais treino
recupera o que se perde.

| Experimento | Motivação | Resultado |
|---|---|---|
| Planejador com o simulador, um MPC de 16 passos, `mpc_oraculo` e `b4c_plano` | O aluno perdia do defense_v3 | −0,63 → +2,38, mas 75–112 ms por decisão, acima do limite de 20 ms; imitado pela rede, empatou |
| Modelo de mundo aprendido no lugar do simulador, `treino/mundo.py` | Planejar sem o simulador | Piora, de +0,56 para −0,59 |
| Seletor de estilo, `seletor_v2`, que troca de rede quando o adversário segura a bola | Cada aluno perdia de times diferentes | Melhor saldo médio contra os 9, mas perde dos alunos |
| Memória da partida, `b4c_memoria` | Adaptar ao adversário | +0,16, empate |
| Rede grande, `b5_grande`, 3 × 512 | Capacidade | Empata com a geração 2 |
| Sortear a T = 0,3 ou usar a média de 3 redes | Sobe no cuju contra o GRF MARL | O ganho some na arena |
| Exploiters de cada campeão, de `b4b` a `b8c_exploiters_r2` | Achar buracos | Nenhum vence o campeão; o melhor empata e vai para o pool |
| Shaping de posse, avanço e perda de bola, `b1_shaping` | Bola parada no pé do adversário | Muda o comportamento, não o saldo |

Tabela 6: Experimentos descartados.

### 3.5 O que não entrou no agente final

A tabela 6 resume os caminhos que ficaram de fora, sempre comparados ao campeão da época. Mudar a forma de decidir, com
um planejador, uma memória ou uma rede maior, rendeu pouco ou não coube no limite de tempo da arena, e ganhos medidos só
no cuju às vezes sumiram na arena.

### 3.6 O agente final contra baselines e versões anteriores

Contra a IA do jogo, o agente final vence em todas as dificuldades, mas a margem cai conforme a IA fica mais forte, de
quase 4 gols por partida na dificuldade do torneio para pouco mais de meio gol na mais alta, com muitos empates, como
mostra a tabela 7.

| IA | V–E–D | Saldo [IC 95%] | Gols pró–contra |
|---|---:|---:|---:|
| 0,05 | 62–2–0 | +3,77 [+3,36, +4,17] | 3,95–0,19 |
| 0,3 | 63–1–0 | +3,14 [+2,76, +3,52] | 3,28–0,14 |
| 0,6 | 55–7–2 | +2,02 [+1,67, +2,36] | 2,28–0,27 |
| 0,95 | 39–22–3 | +0,98 [+0,68, +1,29] | 1,30–0,31 |
| 1,0 | 30–24–10 | +0,55 [+0,27, +0,83] | 0,92–0,38 |

Tabela 7: O agente final, `b8_principal_r4`, contra a IA do jogo em 5 dificuldades, com 64 partidas cada no cuju e
a regra da bola parada da submissão. <!-- dados: relatorio/dados/agente_final/dificuldade_r4.json -->

Na arena, o agente final enfrentou o `random`, que sorteia ações, o `builtin`, a IA do jogo no time todo, e as 8 versões
anteriores. Ele fica em 1º e não perde de nenhum, como mostra a tabela 8. Vence todas as partidas contra o `random`, o
`builtin` e as versões que imitam o template. Contra a linhagem da destilação, a margem cai para menos de 1,5 gol por
partida, e contra a rodada 1 o IC cruza o zero, ou seja, a vantagem não é segura. Em 1.100 partidas, não perdeu nenhuma
por erro ou por estourar o tempo.

| Time | Rating | V–E–D | Saldo |
|---|---:|---:|---:|
| Agente final, r4 | 1600 [1526, 1695] | — | — |
| Rodada 2 | 1529 [1461, 1620] | 14–2–4 | +0,80 [+0,05, +1,55] |
| Rodada 1 | 1488 [1420, 1577] | 9–5–6 | +0,30 [−0,43, +1,03] |
| KL fixo s2 | 1430 [1355, 1513] | 12–6–2 | +0,80 [+0,26, +1,34] |
| Geração 2 | 1389 [1317, 1475] | 11–6–3 | +0,70 [+0,02, +1,38] |
| Aluno do passe | 1335 [1260, 1436] | 13–5–2 | +1,45 [+0,73, +2,17] |
| Liga s1 | 1022 [971, 1081] | 20–0–0 | +3,70 [+2,85, +4,55] |
| 1→4 s3 | 684 [611, 735] | 20–0–0 | +9,20 [+8,10, +10,30] |
| Receita v2 | 517 [410, 619] | 20–0–0 | +8,20 [+7,16, +9,24] |
| `builtin` | 158 [−30, 317] | 20–0–0 | +3,60 [+2,96, +4,24] |
| `random` | −151 [−398, −22] | 20–0–0 | +9,60 [+8,55, +10,65] |

Tabela 8: O agente final num torneio na arena, com 20 partidas por par e os lados alternados. O rating de cada time e
o resultado e o saldo por partida do agente final contra ele, com o IC 95%. Os runs estão na tabela 1 e na seção 3.2.
<!-- dados: relatorio/arena/final/torneio/ -->

## 4. Discussão

**O que funcionou.** O que mais rendeu foi mudar de onde o time aprende, primeiro imitando o template e depois
destilando um time organizado. O PPO entrou como refinamento, com uma âncora que segura a estrutura do professor. Medir
bem também foi decisivo. Torneios de centenas de partidas, intervalos de confiança, um portão que exige vencer sem piorar
contra ninguém e redes reservadas evitaram trocar o campeão por ruído.

**O que não funcionou, e por quê.** O PPO solto nunca achou a estrutura espaçada. Do zero ou a partir da imitação, ele
chega ao enxame, que vence quem também corre para a bola e perde dos times organizados. Partindo do 2-2 e sem âncora, ele
aproxima os jogadores e piora, mesmo com 2,5B passos. E ideias que melhoram no cuju podem não sobreviver à arena.

**Limitações do agente final.** Ele depende de um professor externo, e 39% das ações dele ainda são iguais às do
PassingMain_v2. Finaliza pouco. Os nossos times convertem cerca de 10 de cada 100 chutes, e contra os times organizados o
agente final cria 20 a 27 chutes por partida, contra 50 a 90 diante do template. Contra a IA mais forte, vence por menos
que o enxame do 1→4. E quase todas as comparações da liga usam uma seed. O portão compara times, e não receitas de
treino, e a variação entre seeds só foi medida no começo. Na receita v2, 3 seeds ficaram a menos de meio gol uma da
outra, e no 1→4, 5 seeds foram de +2,9 a +5,0 contra o template, abaixo das 5 seeds por variante, com IQM e IC por
bootstrap, que as boas práticas da disciplina pedem, seguindo Agarwal et al. [8].

**O que testaríamos em seguida.** Atacar esses números diretamente, com cenários próprios de contra-ataque e saída de
bola e com shaping dirigido a passe e criação de chance. Usar os estilos que os treinos longos acharam, o bloco baixo e o
atacante fixo, como adversários e reservados, para um time menos dependente do professor. E descobrir o que desmonta o
2-2 sem a âncora, se o self-play ou os adversários fixos, com dois treinos sem âncora, cada um só com uma das fontes, no
`b10_origem_enxame`.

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
