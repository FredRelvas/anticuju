# anticuju: um time de 5 contra 5 no Google Research Football

**Equipe:** (nomes a definir) · **Disciplina:** Aprendizado por Reforço, prof. Bruno BSM · novembro de 2026

> RASCUNHO (15/11). Os números vêm do `experimentos/DIARIO.md` e de `relatorio/dados/`; as figuras, de
> `ferramentas/figuras_relatorio.py`. Falta a tabela 6 (arena). Saldo = gols pró − gols contra, por partida. "cuju" é o simulador em lote em que
> treinamos (o motor do GRF, bit a bit); "arena" é o GRF original com o verificador do professor, o motor do torneio.

**Resumo.** Treinamos os 4 jogadores de linha com PPO num simulador em lote (cuju), a ~22 mil passos/s numa RTX 4090.
O PPO padrão não passou do agente scriptado do professor nem com 200M passos. O que funcionou foi trocar de onde o time
aprende: imitar o template, depois destilar uma política pública do GRF MARL (PassingMain_v2) e refinar com PPO e uma
âncora de KL para ela, numa liga com portão estatístico. O agente final vence o anterior por +0,40 [+0,19, +0,60] e o
time de outra equipe que nos vencia (Omega Student) por +1,50 gols por partida. Um perfil de estilo mostra por quê: sem
a âncora, o PPO desmonta a estrutura que veio da destilação e volta a um "enxame" que só ganha de times fracos.

## 1. Modelagem do MDP

**Estado.** A observação de cada jogador (`obs_v2`, 141 floats) é o `simple115v2` (115) mais:
- **as ações persistentes** (`sticky_actions`, 10): direção, sprint e drible ficam ligados até serem soltos, e `idle`
  não para o jogador. Sem elas, a política não sabe o que está apertado;
- **o relógio** (passos restantes / 3001) e **o placar** (tanh(saldo/2)): sem o relógio, o crítico não prevê o fim da
  partida;
- **14 features egocêntricas** do jogador controlado: posição, velocidade, bola, gol e adversário mais próximo
  relativos a ele, e "eu tenho a bola". No `simple115v2`, a própria posição só sai do produto do one-hot do ativo pelas
  posições, que uma MLP aprende mal. Evidência: imitar o template sobe de 85% para 93% de acerto com elas (seção 3).

A normalização da observação é uma média corrente guardada como buffer da rede, para ir junto na submissão.

**Ações.** As 19 ações discretas do GRF, por jogador (0 a 18; a 19, `builtin_ai`, não é aceita pela arena).

**Quantos jogadores.** Os 4 de linha, com uma rede compartilhada: cada slot de controle recebe a própria observação. O
goleiro é sempre da IA. Com 1 jogador o PPO aprende a chutar mais cedo, mas os outros 3 ficam com a IA 0,05, que quase
não faz gol (seção 3.1). Partindo da mesma rede, controlar os 4 (1→4) vence controlar 1 (1→1) por +2,32 no cuju e
+3,80 na arena.

**Recompensa.** `scoring,checkpoints`: ±1 por gol e +0,1 por zona alcançada com a bola, cada zona uma vez por partida.
Testamos um shaping de posse (`b1_shaping`): mudou o comportamento, não o saldo, e saiu. A âncora para o professor
(seção 2) é um termo da loss, não da recompensa.

**Fim do episódio e desconto.** A partida tem 3000 passos e um gol não a encerra. Tratamos o fim como terminal de um
MDP com o tempo no estado (o relógio está na observação; Pardo et al., 2018). γ = 0,993, um horizonte efetivo de
~140 passos (14 s de jogo); λ = 0,95.

**Adversários.** Cada lote de 4.096 partidas mistura adversários: a IA do jogo, o template, 9 políticas do GRF MARL,
o Omega Student (outra equipe, com permissão), cópias da própria rede e gerações anteriores (seção 2). Metade das
partidas é espelhada de cima para baixo (seção 3.2).

## 2. Pipeline de treino do agente final

O agente final é o fim de uma linhagem de 6 fases, todas na RTX 4090 do LAB150, com o mesmo PPO (tabela 2). Cada fase
parte do fim da anterior.

**Tabela 1.** As fases do agente final. Lote: GRF = os 9 do GRF MARL (+ Omega a partir da liga); SP = self-play
(cópias recentes e o pool fixo de gerações anteriores); T = template; IA = a IA do jogo a 0,05.

| fase | o que muda | passos | treino (GPU) | lote | o que decidiu a passagem |
|---|---|---|---|---|---|
| 1. destilação | DAgger do PassingMain_v2: ações do professor misturadas no rollout (50% → 0 na 1ª metade) e loss de imitação | 50M | 36 min | 50% GRF, 50% IA (0,05, 0,6, 1,0) | 1º de 27 no torneio do GRF MARL na arena; vence a liga 19-1-0 |
| 2. PPO + KL fixo | PPO com KL 0,2 para o professor, fixo | 100M | 73 min | 50% GRF, 30% SP, 10% T, 10% IA | 1º de 37 no GRF MARL, sem derrota contra os 9; com o KL caindo a zero, os alunos caem |
| 3. geração 2 | pool com 4 redes fixas: o campeão, a outra seed, o aluno do GKBug com KL e o exploiter do campeão | 100M | 75 min | idem | +0,75 contra o campeão na arena |
| 4. liga, rodada 1 | Omega no lote; KL 0,1 | 100M | 75 min | 40% GRF+Ω, 45% SP, 10% T, 5% IA | torneio no cuju: +0,66 contra o campeão; arena 12-5-3 |
| 5. liga, rodada 2 | defense_v3 e Omega com peso 3; KL 0,05 | 100M | 79 min | idem | portão: +0,25 [+0,06, +0,43] |
| 6. liga, rodada 4 | KL 0,02; o melhor exploiter no pool | 100M | 78 min | idem | portão: +0,40 [+0,19, +0,60] |

No total: 550M passos e 6,9 h de GPU de treino (as avaliações durante o treino somam mais ~5 h, na CPU).

**O portão** (fases 5 e 6). Um candidato só substitui o campeão se vencê-lo no confronto direto com IC 95% acima de
zero e não piorar com significância contra os 9 do GRF MARL, o Omega, o template e três redes reservadas, que nunca
entram no treino (para medir vício). São 128 partidas contra cada externo e 256 entre candidatos, no cuju.

**Tabela 2.** Hiperparâmetros (iguais em todas as fases, menos o KL e o lr da destilação, 1e-3).

| | |
|---|---|
| ambientes × passos por rollout | 4.096 × 64 (262.144 amostras por update) |
| épocas × minibatches | 4 × 64 |
| clip (política e valor) | 0,2 |
| lr | 3e-4 → 3e-5, linear |
| coeficiente de entropia | 0,005 |
| γ, λ | 0,993, 0,95 |
| rede | ator e crítico separados, MLP 2 × 256, tanh |
| KL para o professor (β) | 0,2 → 0,1 → 0,05 → 0,02 (fases 2 a 6) |

**A submissão.** O `agent.py` é a rede em numpy, determinística (a ação mais provável), com a mesma conversão de
observação do treino (testada bit a bit). Com a bola parada há 3 s, joga como o template, que vai na bola: sem isso,
a política determinística repetia "pare" até o fim da partida (seção 3.1). Cada exportação reproduz 800/800 ações do
probe e passa no `arena.check` (0,14 ms por `act()`).

## 3. Experimentos e resultados

A pergunta-guia: por que não simplesmente um PPO padrão?

![Saldo de cada campeão contra três adversários](figuras/rel_fig1_saldo.png)

**Figura 1.** Os times que imitam o template ganham dele e perdem do Omega e do PassingMain_v2; da destilação em
diante, o saldo contra os três sobe junto até o r4. Saldo por partida em 64 partidas no cuju (determinísticas), com IC
95%; vazada, a rodada 3 (sem KL), que não passou no portão (`relatorio/dados/perfil_estilo/perfil_1311.csv`).

### 3.1 O PPO padrão

Com 4 jogadores e 100M passos, o PPO quase não chuta. Com 1 jogador, faz 52 chutes por partida e +6,8 contra a IA,
e empata com o template na arena (−0,2 ± 0,5 em 46 partidas). Com 200M passos (`b1c`), nenhuma das três variantes
(1→1, 1→4, 4→4) passa do template na arena: o 4→4, o melhor, perde dele por −3,25. Outros achados desta fase:
- **minibatches:** com 4, o KL por update ficava em 0,001 e a política não saía do aleatório; com 64, o PPO aprende;
- **inicialização:** o PPO do zero estaciona em −0,5 contra a IA; começando de uma imitação, chega a +1,00 no cuju;
- **congelamento:** a política determinística, com a bola parada no pé do adversário, repetia "pare" até o fim;
  sortear resolve, mas sofre mais gols contra o template (−0,80 contra −0,12), daí o anticongelamento.

### 3.2 Imitar o template, e o enxame

Imitar o template (BC) e depois fazer PPO (receita v2) dá o primeiro time melhor que ele: +2,6 a +3,0 por partida na
arena (3 seeds, 60 partidas cada). O PPO do zero com a mesma observação fica em +0,28: o ganho é da imitação. Controlar
os 4 a partir daí (1→4) soma +3,80 contra a receita v2. Dois problemas apareceram:
- **um flanco só:** o 1→4 atacava 97% pelo lado de baixo, onde a IA deixa um defensor; espelhado, cai de +5,39 para
  −0,59 contra a IA 1,0. Espelhar metade das partidas no treino corrige isso;
- **a liga vira enxame:** 100M de self-play em liga vence todos os nossos por ~8 gols, mas os 9 do GRF MARL vencem a
  liga (−1,9 a −2,6 por partida).

### 3.3 Destilar uma política pública: uma estrutura que o PPO não acha

Destilar o PassingMain_v2 (DAgger, 50M) leva o time ao 1º lugar entre 27 no torneio do GRF MARL. O PPO depois disso
só melhora com o KL para o professor fixo (0,2): com o KL caindo a zero, os dois alunos caem no torneio (1150 e 1053,
contra 1344).

O perfil de estilo explica o salto (figura 2 e tabela 3). A nossa linhagem própria joga em **enxame**: 2 a 3 dos 4 jogadores
perto da bola, 7–9 m entre companheiros, quase nenhum passe; massacra o template e a IA, que também correm para a
bola, e toma 5–6 gols por partida do Omega. O professor trouxe um **2-2 espaçado**: dois na frente, dois atrás, 26 m
entre companheiros, 30–40 passes por partida.

![Espaçamento do time e saldo contra o Omega](figuras/rel_fig2_estilo.png)

**Figura 2.** O enxame (companheiros a 7–9 m) perde do Omega por 4 a 6 gols; todos os times com companheiros a 15 m
ou mais ficam perto do empate ou acima. Sem KL, os times saem do 2-2 (26 m) para o meio do caminho (15–17 m). Eixo x:
média nos jogos contra os três adversários da figura 1; o v2 controla 1 jogador, e os outros 3 são da IA. 64 partidas
por ponto, IC 95% (`perfil_1311.csv`, `perfil_1511.csv`).

**Tabela 3.** Três famílias de estilo (64 partidas contra o template, o Omega e o PassingMain_v2).

| família | jogadores perto da bola (de 4) | distância entre companheiros | passes | × template | × Omega |
|---|---|---|---|---|---|
| enxame (1→4, liga) | 1,9–2,7 | 7–9 m | 0–6 | +4,8 a +9,7 | −5,6 a −4,5 |
| 2-2 (destilação → M2) | 1,4–1,5 | 26 m | 31–40 | +2,6 a +6,0 | −1,6 a +0,8 |
| agente final (r4) | 1,6 | 24 m | 27 | +8,2 | +1,1 |

### 3.4 A âncora: quanto KL

Na liga, cada rodada parte do campeão e reduz o KL (tabela 4). Até 0,02, o time melhora a cada rodada e o estilo fica
onde estava (figura 3a); com 0, larga o estilo (42% → 16% de ações iguais às do professor), se aproxima do enxame
(figura 2) e piora contra tudo, menos o template.

![Ações iguais às do PassingMain_v2 por rodada](figuras/rel_fig3a_kl_estilo.png)

![Saldo dos treinos longos contra o r4](figuras/rel_fig3b_longos.png)

**Figura 3.** (a) Com KL, as ações iguais às do PassingMain_v2 ficam onde a rodada começou (39–44%); sem KL, caem de
38% para 15% em 100M passos (média móvel de 15 updates do `acerto_prof`, nas amostras do treino;
`perfil_estilo/acerto_prof_rodadas.csv`). (b) Nos treinos longos sem KL, o saldo contra o r4 cai para perto de −2 no
primeiro bilhão de passos e volta a subir devagar, sem passar de zero em 2,5B. Pontos: 64 partidas; linha: média
móvel de 7 pontos (`b9_livre/curvas.csv`). O portão, com 256 partidas, mede −0,79 e −0,69 no fim (tabela 4).

**Tabela 4.** As rodadas da liga (torneio no cuju; 128–256 partidas por par, IC 95%). O estilo aqui é medido nos jogos contra os reservados; no perfil da tabela 3, contra o template, o Omega e o PassingMain_v2, dá 2 a 4 pontos a mais.

| rodada | KL | × campeão anterior | × 9 GRF MARL | × Omega | × reservados | ações iguais ao PassingMain_v2 |
|---|---|---|---|---|---|---|
| r2 | 0,05 | +0,25 [+0,06, +0,43] | +1,64 | +0,91 | +7,68 | 42% |
| r3 | 0 | −1,43 [−1,65, −1,20] | +0,11 | +0,30 | +6,12 | 16% |
| r4 | 0,02 | +0,40 [+0,19, +0,60] | +1,55 | +1,50 | +8,06 | 39% |
| 2,5B sem KL, com template e IA | 0 | −0,79 [−1,02, −0,55] | +0,34 | +0,94 | +6,95 | 9% |
| 2,5B sem KL, sem template e IA | 0 | −0,69 [−0,90, −0,47] | −0,02 | +0,30 | +3,00 | 9% |

Os dois treinos longos (25 vezes o maior treino anterior) respondem à pergunta-guia diretamente: sem a âncora, o PPO
desmonta o 2-2 nos primeiros 0,3–0,5B passos e não alcança, em 2,5B, o que 100M com âncora fizeram. A curva ainda
sobe no fim (figura 3b): com mais tempo, o time solto talvez alcance o r4, mas a um custo 25 vezes maior. Tirar o template
e a IA do lote não segura a estrutura; só muda o que entra no lugar (com ele, um atacante fixo que faz +15 contra o template;
sem ele, um bloco baixo com 18% de posse).

### 3.5 O que não entrou no agente final

**Tabela 5.** Experimentos descartados (todos contra o `my_team` da época).

| experimento | motivação | resultado |
|---|---|---|
| planejador com o simulador (MPC, 16 passos) | o aluno perdia do defense_v3 | −0,63 → +2,38, mas 75–112 ms por decisão (limite: 20 ms); destilar o planejador: 3% de acerto nas jogadas trocadas, empate |
| modelo de mundo aprendido no lugar do simulador | MPC sem o simulador | piora (+0,56 → −0,59) |
| seletor de estilo (troca de rede quando o adversário segura a bola) | cada aluno perdia de times diferentes | melhor saldo médio contra os 9 (+1,76), mas perde dos alunos |
| memória da partida (médias de 22 sinais em 6 escalas) | adaptar ao adversário | +0,16, empate |
| rede grande (3 × 512, `obs_v3`) | capacidade | empata com a geração 2; +100M não melhoram |
| sortear (T = 0,3) ou média de 3 redes | sobe no cuju contra o GRF MARL (+0,42) | o ganho some na arena |
| exploiters (de cada campeão) | achar buracos | nenhum vence o campeão; o melhor empata e vira adversário no pool |
| shaping de posse | bola parada no pé do adversário | muda o comportamento, não o saldo |

### 3.6 O agente final contra baselines e versões anteriores

**Tabela 6 (a fazer, arena).** O `my_team` contra `random`, `builtin` (a IA a 0,05) e as versões anteriores (receita v2,
1→4 s3, liga, aluno do passe, KL fixo s2, M1, M2), com taxa de vitória e saldo; e contra a IA em 0,05, 0,3, 0,6, 0,95
e 1,0 (cuju, `treino.avaliacao --dificuldade`).

## 4. Discussão

**O que funcionou.** Trocar de onde o time aprende rendeu mais que qualquer ajuste do PPO: imitar o template, depois
destilar uma política pública. O PPO entra como refinamento, com uma âncora de KL que segura a estrutura do professor.
Medir bem também foi decisivo: torneios com centenas de partidas, IC 95%, um portão que exige vencer sem piorar contra
nada, e redes reservadas para detectar vício.

**O que não funcionou, e por quê.** O PPO solto nunca achou a estrutura espaçada. Do zero ou da imitação, vira
enxame, que paga contra adversários que também correm para a bola (o template, a IA, o próprio self-play) e perde dos
organizados. A partir do 2-2 e sem KL, junta os jogadores (15–17 m) e piora contra o campeão, mesmo com 2,5B passos.
Ideias que melhoram no cuju podem não sobreviver à arena (o sorteio a T = 0,3).

**Limitações do agente final.** Ele depende de um professor externo: o estilo é 39% o do PassingMain_v2. A conversão é
de ~10 gols a cada 100 chutes em todos os nossos times, os passes certos ficam em ~66%, e contra os times organizados
ele cria só 20–27 chutes por partida (50–90 contra o template).

**O que testaríamos em seguida.** Atacar esses três números diretamente: cenários próprios (contra-ataque, saída de
bola) e shaping dirigido a passe e criação de chance, medindo se o número se move. E usar os estilos novos que os
treinos longos acharam (bloco baixo, atacante fixo) como adversários e reservados, para um time menos dependente do
estilo do professor.
