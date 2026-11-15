# Mapa do projeto (31/10 a 15/11/2026)

Uma linha por pergunta: o que testamos, o que os dados mostraram e o que decidimos. O detalhe de cada linha está no
`experimentos/DIARIO.md`, pela data. Saldo é gols pró menos gols contra, por partida, e "cuju" é o nosso simulador de
treino (o mesmo motor do GRF, em lote).

## A história em cinco frases

1. O PPO padrão, sozinho, não passa do template scripted do professor, nem com 200M passos.
2. Imitar o template e depois fazer PPO dá o primeiro time melhor que ele, e a liga (self-play) leva esse time a um
   **enxame**: os 4 jogadores na bola, que massacra o template e perde dos times organizados.
3. Destilar uma política pública do GRF MARL (PassingMain_v2) traz uma estrutura que o PPO nunca achou sozinho: um
   **2-2 espaçado**, que ganha dos organizados.
4. Daí em diante, o PPO com KL para esse professor melhora o time a cada rodada (+0,25 a +0,75 contra o anterior), e
   o KL é o que segura a estrutura: sem ele, o time volta ao enxame e piora.
5. O `my_team` final é a rodada 4 da liga (KL 0,02): 550M passos, ~7 h de GPU de treino a partir do professor.

## Fase 0: infraestrutura (31/10 a 02/11)

| pergunta | resultado | decisão |
|---|---|---|
| Treinar no GRF ou no cuju? | cuju: 6,5× mais passos por núcleo, bit a bit igual ao GRF; a ordem dos agentes se mantém na arena | treino no cuju, avaliação na arena |
| O que observar? | `simple115v2` não tem relógio, placar nem ações persistentes; sem a própria posição, o BC do template acerta 85% | `obs_v1` (+relógio, placar, sticky) e `obs_v2` (+14 egocêntricas: 93%) |
| Quantos minibatches? (A0) | com 4, o KL por update fica em 0,001 e a política não sai do aleatório | 64 minibatches |
| PPO do zero × BC + PPO (A, B) | A estaciona em −0,5 contra a IA; B chega a +1,00 no cuju, mas −0,07 na arena | a inicialização importa; o template vence todos (1416 × 1023) |
| A exportação reproduz o treino? | o probe pegou o buffer reaproveitado do cuju (66/800) | toda exportação passa por probe e `arena.check` |

## Fase 1: PPO padrão (03/11, `b1_ppo`, `b1c`)

| pergunta | resultado | decisão |
|---|---|---|
| Controlar 1 ou 4 jogadores? | com 1, o PPO chuta (52 por partida, +6,8 contra a IA) e empata com o template; com 4, quase não chuta, mas o γ 0,997 vence o de 1 jogador | os dois seguem; `b1c` compara 1→1, 1→4 e 4→4 |
| 200M de PPO padrão bastam? | não: o template é o 1º do torneio; o 4→4 perde dele por −3,25 | o PPO padrão não é o caminho |
| Por que o time congela? | política determinística repete "pare" com a bola parada | anticongelamento no agente exportado (3 s de bola parada) |

## Fase 2: imitar o template e depois PPO (04 a 07/11, `b2`, `b2b`)

| pergunta | resultado | decisão |
|---|---|---|
| Imitar o template ajuda? (receita v2) | +2,6 a +3,0 contra o template na arena (3 seeds, 60 partidas cada) | 1º `my_team` treinado (04/11) |
| E depois controlar os 4? (1→4) | +3,80 contra o campeão anterior na arena; 5 seeds de +3,8 a +5,2 contra o template | `my_team` = 1→4 s3 (07/11) |
| O time ataca por onde? | 97% pelo lado de baixo, o flanco da IA com um defensor só | espelhar metade das partidas no treino (`b3c`) |

## Fase 3: liga e adversários externos (05 a 08/11, `b3`, `b3b`, `b3c`)

| pergunta | resultado | decisão |
|---|---|---|
| Self-play em liga melhora? | a liga vence todos os nossos por ~8 gols (rating 1872), mas joga em enxame | `my_team` = liga (08/11) |
| Como vamos contra times de fora? (9 do GRF MARL) | os 9 vencem a liga e o 1→4 (de −0,5 a −8,5) | trazer os 9 para o treino e para a avaliação |

## Fase 4: destilação de uma política pública (08 a 10/11, `b4`, `b4b`, `b4c`)

| pergunta | resultado | decisão |
|---|---|---|
| Imitar o GRF MARL? (DAgger, 50M) | o aluno do PassingMain_v2 é o 1º de 27 no GRF MARL e vence a liga 19-1-0 | `my_team` = aluno do passe (08/11) |
| PPO depois da destilação: com KL fixo ou caindo? | KL 0,2 fixo: 1º de 37, sem derrota contra os 9; KL caindo a zero: os alunos caem | `my_team` = KL fixo s2 (09/11) |
| Exploiters acham buraco no `my_team`? | não, em nenhuma rodada até 15/11 (o do GKBug achou no aluno do GKBug, que não era o `my_team`) | o melhor deles (`cur3`, empata com o campeão) vira adversário no pool |
| Não entraram | planejador com o simulador (ganha, mas 75–112 ms por decisão; destilá-lo não melhora), seletor de estilo, memória da partida, rede grande (3×512), sortear (T=0,3) ou conjunto de 3 redes (sobe no cuju, some na arena) | — |
| O Omega Student (outra equipe) | vence os nossos no cuju (+0,66 contra o `my_team`) | entra no lote de treino, com permissão |

## Fase 5: liga com portão (10 a 13/11, `b8`)

Cada rodada parte do campeão, joga 40% contra o GRF MARL e o Omega, 45% contra o pool das gerações anteriores, 10%
contra o template e 5% contra a IA, e só substitui o campeão se o vencer com IC 95% acima de zero sem piorar contra
nada (torneio no cuju com 128–256 partidas por par).

| rodada | KL | × campeão anterior | × Omega | ações iguais ao PassingMain_v2 | decisão |
|---|---|---|---|---|---|
| geração 2 | 0,2 | +0,75 (arena) | −0,45 | 45% | base da liga |
| r1 | 0,1 | +0,66 | +0,45 | 45% | `my_team` (12/11) |
| r2 | 0,05 | +0,25 | +0,91 | 46% | `my_team` (12/11) |
| r3 | 0 | −1,43 | +0,30 | 15% | não passa |
| **r4** | **0,02** | **+0,40** | **+1,50** | 41% | **`my_team` (13/11)** |

## Fase 6: estilo e PPO solto (13 a 15/11)

| pergunta | resultado | decisão |
|---|---|---|
| Como joga cada campeão? (perfil de estilo) | três famílias: enxame (nossa linhagem), 2-2 espaçado (destilação), e o KL escolhe entre elas; conversão ~10% em todos; passes certos ~66% | os pontos fracos medidos viram alvos |
| 2,5B passos sem KL acham um estilo próprio melhor? | não: os dois largam o 2-2 em 0,3B e ficam abaixo do r4 (−0,79 e −0,69); sem template, o time vira um bloco baixo | o KL fica; o resultado negativo vai para o relatório |

## O que ainda falta medir para o relatório

- o protocolo final na arena: o `my_team` contra `random`, `builtin` e as versões anteriores (taxas de vitória);
- as dificuldades da IA (0,05 a 1,0) para o agente final.
