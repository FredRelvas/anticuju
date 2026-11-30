# Diário de bordo — projeto gfootball

**Para ler rápido:** a tabela abaixo tem uma linha por entrada. As entradas completas, mais abaixo,
são a matéria-prima do relatório (o enunciado cobra quanto durou cada fase, o que motivou cada
mudança e os experimentos descartados) e o registro que o Claude consulta. Ninguém precisa ler tudo:
procure pela data ou pelo título.

## Em uma tela

<!-- indice -->
| Data | Entrada | Resultado e decisão |
|---|---|---|
| 31/10 | Repositório criado | Documentos do professor e template em `my_team/`. |
| 31/10 | cuju como motor de treino | `cuju.check` PASS (24/24); arena PASS com o template (2–0 contra a IA). Treino no cuju, avaliação na arena. |
| 31/10 | Vazão do cuju no M4 | Medição contaminada pelo build do Docker; refeita em "GRF original × cuju". |
| 31/10 | Quem é o melhor professor? | A IA 0,05 quase não faz gol nem contra time parado, e nenhum professor do Google a vence. Imitar a IA via IDM. |
| 31/10 | `obs_v1` e fim de partida | 127 floats (+ sticky, relógio, saldo); fim terminal com o relógio no estado. |
| 31/10 | Imitação da IA (IDM v1–v3) | O IDM não reconhece chutes e passes; melhor BC −0,91 contra a IA. O BC v3 inicializa o B. |
| 31/10 | Trainer PPO | ~10.700 passos/s no M4; 160 × 128 para a CPU. |
| 31/10 | Exportação e probe | O probe pegou o bug do buffer do cuju (66/800 → 800/800). Toda exportação passa pelo `arena.check`. |
| 31/10 | **A0, descartado** | Com 4 minibatches o KL fica em 0,001 e a política não sai do aleatório. 64 minibatches daqui em diante. |
| 31/10 | O Mac dorme no treino | O Idle Sleep congela o run. `caffeinate`; o tempo do relatório é o cronometrado. |
| 31/10 | Baselines A e B | A (PPO do zero) estaciona em −0,5; B (BC + PPO) chega a +1,00 no cuju. A inicialização importa. |
| 31/10 | Arena e torneio local | Template 1416 > IA 1060 > B 1023 > A 891. O template vira o adversário de referência. |
| 31/10 | `obs_v2` | O acerto do BC do template vai de 85% a 93%. `obs_versao: 2` implementada. |
| 31/10 | Modelo de mundo | MPC com modelo aprendido piora (+0,56 → −0,59); com o simulador, H=16, melhora (+1,06). Próximo: destilar o oráculo. |
| 31/10 | GRF original × cuju | GRF 568 passos/s; cuju 3.687 por thread (6,5×) e 19.865 com 10; o treino faz ~7.200. |
| 01/11 | Repositório para o grupo | Requirements fixos, `meta.json`, W&B público, fluxo das 4090. |
| 01/11 | O v0 jogando de verdade | Arena: −0,07 por partida contra a IA (30 partidas) e 0V 10D contra o template. O +1,00 do cuju era viés de seleção. |
| 01/11 | Imagem própria da arena | Repositório autocontido; arena fixada no commit `6729aa1`; PASS. |
| 01/11 | Registro, b5 e gerações | `hipotese.json`, métricas de comportamento, especialistas, ciclo com portão. Incidente: testes no W&B público. |
| 01/11 | Repositório privado; posse e disputa | O v0 não pressiona (2,9% da posse da IA) e as posses dela duram 22 s; chuta muito, não passa. |
| 01/11 | Portabilidade (RTX 50, Windows) | RTX 50 exige compilar o cuju; 44 `open()` passaram a usar utf-8. |
| 02/11 | Revisão para o primeiro commit | Só o mínimo da preparação versionado (`v0.pt` + 2 curvas); vídeo do 3–6 no Drive, com link no README; `CLAUDE.md` para quem estiver operando; este índice; fluxo para colaborador com outra GPU (setup que compila o cuju, pacote de resultados, W&B offline). |
| 02/11 | Ideia: jogadores especializados (`b6`) | Hoje os 4 jogadores usam a mesma rede e coordenam só implicitamente. Bateria futura com papéis e redes por jogador, comparada com a `b5`. |
| 02/11 | Métricas de jogo de time | O v0 não faz enxame: os 4 ficam no campo de ataque enquanto a bola está no nosso (por isso não pressiona) e não passa (0,03 passe por partida). |
| 02/11 | Setup na RTX 5070 Ti (colaborador, duas GPUs) | Compilou e passou nos autotestes; 15.140 passos/s com 4.096 ambientes (67% da 4090). `b0` numa GPU, sozinha; depois as duas, um run por placa. |
| 02/11 | b0 na 5070 Ti: a avaliação na GPU era 2/3 do tempo | Projeção de 100M passos: ~5 h, das quais ~3,3 h nas 19 avaliações na GPU. A avaliação passa para a CPU: 1,1 min contra 10,3 min na 5070 Ti, com o mesmo saldo. 16k (rollout de 16 passos) e simulador na CPU ficam como ideias. |
| 02/11 | Resultados da `b0_infra_5070ti` | Treino a 14,7 mil passos/s com 4.096 × 64 (2× o M4 por placa) e 8,6 GiB: 1 run por placa. Paridade CPU × GPU ok. Rollout curto aprende pior: fica 4.096 × 64. Run de 100M: ~2,5 h. |
| 03/11 | Resultados da `b1_ppo`: controlar 1 jogador | Com 4 jogadores o PPO quase não chuta. Com 1 (`b1_agentes1`) faz 52 chutes por partida e +6,8 contra a IA. Na arena, 10V 0E 0D contra a IA e empate com o template (−0,2 ± 0,5 em 46 partidas): o primeiro agente nosso no nível dele. Segunda leva: `b1c_um_jogador`, com 1 jogador como referência. |
| 03/11 | Confronto direto: o `b1_gamma997` vence o `b1_agentes1` | Com 4 jogadores contra 1, o γ=0,997 vence por 0,4 gol por partida (IC 95% abaixo de 0, 128 partidas no cuju): o resultado não é transitivo, e o teto de 1 jogador é a IA 0,05 nos outros 3. Os 4 jogadores continuam na mesa: a `b1c` compara 1→1, 1→4 e 4→4 com 200M cada. |
| 03/11 | Jogadores congelados contra a IA: ponto fixo da política determinística | No 0-0 do vídeo, a IA segura a bola parada e o nosso jogador repete "pare de andar" até o fim. Com sorteio isso some, mas na arena o agente sofre mais gols (contra o template, −0,80 ± 0,38 contra −0,12 ± 0,52 do determinístico). Solução: anticongelamento no exportador (sorteia da própria rede só com a bola parada há 3 s). Na arena, sem congelamentos e com o mesmo empate com o template (−0,32 ± 0,35 em 86 partidas). |
| 03/11 | Revisão das baterias: correções e cortes | Os runs que partem de um checkpoint agora controlam os mesmos jogadores que ele (lançador e gerações); a `b4` usa um agente de 4; torneio da arena com 20 partidas por par. Só o crucial fica na fila: `b1c` (6 runs; 2 opcionais) → campeão → `b2` (4, imitar o template com 1 jogador) e `b3` (controle × liga) → gerações, se a liga vencer. `b4`, `b5` e o resto vão para `baterias/adiadas/`. |
| 03/11 | Contra a IA mais forte: o `b1_agentes1` vence a IA no nível máximo | Até aqui só avaliávamos contra a IA 0,05. No cuju, o `b1_agentes1` faz +1,41 contra a IA 1,0 (41V 9E 14D) sem nunca ter treinado contra ela; os agentes de 4 jogadores empatam a partir de 0,6. A varredura entra na avaliação dos finalistas (tabela do relatório). |
| 03/11 | As 4090 do professor (LAB150): primeira hora | Fila SLURM, 1 job por pessoa, 1 placa por job. Venv com torch 2.14.1 + CUDA 12.6 (o do container do laboratório), autoteste do cuju 24/24 na 4090. O cuju cru faz 25,1 mil passos/s com 4.096 partidas; dois processos juntos somam 23,4 mil: **um run por placa**. O treino faz ~25 mil (100M em 87 min). O PPO v2 da `b2` não rodou (o lançador encerrou a bateria com uma dependência segurada); ele e a `b2b` estão no job 160, um job longo que lê uma fila editável. |
| 03/11 | `b2`: imitar o template e depois PPO (v1, 1 jogador) | Contra o template, o melhor até aqui: +0,50 no cuju (média das 3 últimas avaliações +0,81, contra +0,11 do `b1_agentes1`) e empate na arena (+0,10 ± 0,68 em 40 partidas). Contra a IA, igual ao do zero (+6,8). A imitação melhorou o ponto de chegada, não a velocidade: a entropia começou em 0,05 e ele só decolou quando a âncora acabou (20M). Nunca congela. O `b1_gamma997` (4 jogadores) ainda o vence (−0,41). |
| 03/11 | Contra estátuas e contra 4 jogadores: os nossos agentes decoraram a IA 0,05 | Contra um time parado, o template faz 7,4 a 0 e os nossos agentes ~0,5 a 0: a bola fica no pé de uma estátua 90% do tempo e ninguém vai buscar (o anticongelamento não resolve). Contra o `b1_gamma997`, que avança os 4 jogadores, os nossos de 1 jogador mandam a bola pela linha de fundo 4 a 6 vezes por partida (0,3 contra a IA) e quase não chutam. O que vence os de 1 jogador não é defesa: é um adversário diferente da IA 0,05. |
| 04/11 | Receita v2 (imitar o template com `obs_v2` + PPO): o melhor agente, confirmado com 3 seeds | Contra o template: +2,31 / +2,23 / +2,70 (cuju, 3 seeds a 0,47 gol uma da outra: paramos em 3); contra a IA +7,5 a +8,0. O PPO do zero com `obs_v2` fica em +0,28: o ganho é da imitação. É o primeiro agente de 1 jogador a vencer o `b1_gamma997` (+0,34, IC 95% +0,06 a +0,61). Falta a arena. |
| 04/11 | Arena: a receita v2 vence o template por ~3 gols por partida | Na arena oficial, as 3 seeds vencem o template (+3,02 / +2,60 / +2,73 por partida em 60 partidas cada, IC 95% acima de zero), o `random` (30 de 30) e as estátuas (28V 2E). No torneio de 7 times, as seeds 1 e 2 ficam em 1º e 2º (rating 1292 e 1281; template 1110). O `b1_gamma997` (4 jogadores) continua duro: só a seed 1 o vence (+0,55). Candidata a campeã: a seed 1. |
| 04/11 | O `my_team/` passa a ser o campeão | A submissão deixa de ser o template do professor e passa a ser a receita v2 seed 1 exportada (`team: anticuju`, provisório; 1 jogador; anticongelamento v2). `arena.check my_team`: PASS (probe 100%, 13–0 contra `random`, 5–2 contra `builtin`, `act` de 0,06 ms). O template foi para `experimentos/adversarios/template/`, o adversário de referência dos torneios locais. |
| 05/11 | Job 193: com 4 jogadores, o campeão vira o melhor agente; a liga caiu no início | O +100M da receita v2 controlando 4 jogadores (1→4) vence o mesmo +100M com 1 (1→1) por +2,32 no cuju e lidera o torneio da arena com folga: rating 1552 (1470–1669), +3,80 por partida contra o campeão e +2,90 contra o template. O 1→1 só empata com o campeão (+0,70, IC cruza o zero). O 1→4 vira o campeão. A liga (`b3`) morreu no init por falta de `obs_versao=2`; corrigida, roda no mesmo job. |
| 05/11 | O `my_team/` passa a ser o 1→4 | A submissão passa a controlar os 4 jogadores: o 1→4 exportado (`relatorio/dados/b2b_imitacao/campeao_1para4_s1.pt`). `arena.check my_team`: PASS (probe 800/800, 11–0 contra `random`, 6–0 contra `builtin`, `act` de 0,12 ms). |
| 05/11 | Varredura de dificuldade: o enxame do 1→4 sofre mais contra a IA forte | Contra a IA 1,0, o 1→4 e o 1→1 empatam no saldo (+2,75 ± 0,47 e +2,91 ± 0,44), mas o 1→4 sofre 50% mais gols (1,36 contra 0,92); a vantagem de +2,85 dele sobre o 1→1 na arena não aparece aqui. Todos os da receita v2 vencem a IA 1,0; o `b1_gamma997` (4 jogadores do zero) empata. |
| 05/11 | Fim do job 193: a liga vence todos os nossos agentes por ~8 gols, mas quase empata com a IA forte | Na arena, a `b3_liga_s1` faz 20V em 20 contra o 1→4 (+8,00), o template (+9,55) e o campeão anterior (+7,25); rating 1872 contra 1257 do melhor 1→4. Contra a IA 1,0, só +0,66 (o 1→4 seed 3 faz +5,39). O 1→4 se repete nas 3 seeds (template +3,8 a +4,6 no cuju) e a seed 3 é a melhor. PPO padrão (`b1_ref`, 3 seeds): −3,5 a −4,2 contra o template. `my_team` em aberto. |
| 07/11 | Job 199 (seeds) e o estilo da liga; `b3b_adversarios` preparada | 1→4 com 5 seeds: +4,44 contra o template no cuju (+3,83 a +5,22); 1→1 com 3: +3,35; vence o 1→1 nos 3 pares. A liga joga uma pressão alta em bloco (45% de posse e o adversário fica 2 s com a bola contra o 1→4), que não alcança a IA. Próxima bateria: o melhor 1→4 contra a IA em 4 dificuldades. |
| 07/11 | Arena e varredura das 5 seeds do 1→4: a s4 lidera a arena, a s3 é a melhor contra a IA forte | Arena: s4 1299, s3 1209 (s4 vence s3 por +1,20, IC +0,25 a +2,05); a s5 vence o template por +4,95 mas perde da s3 e da s4 por 4 a 5,5 gols. Contra a IA 1,0: s3 +5,39, s4 +2,95. Média contra a IA 1,0: 1→4 +4,09 (5 seeds), 1→1 +2,95 (3). O `b3b` segue a partir da s3, e o `my_team/` passa a ser a s3. |
| 07/11 | Diagnósticos da rede do `my_team`: a 2ª camada do ator está saturada; jogar na direita não é um problema nosso | Ator: 107.027 parâmetros, `act` 0,12 ms (limite 20 ms). 76% das ativações da camada 2 com \|h\| > 0,99 (já 67% na imitação). Na arena, todos os times (até `builtin` e `random`) vão um pouco melhor na esquerda: +0,17 ± 0,16 no geral. |
| 07/11 | Espelho de cima para baixo: a s3 vence a IA atacando 97% pelo lado de baixo | Espelhada (y → −y), a s3 cai de +9,47 para +0,30 contra o `builtin` na arena e de +5,39 para −0,59 contra a IA 1,0 no cuju. Contra o template não muda (+4,03 contra +3,52). A formação da IA deixa um flanco com um defensor só. |
| 07/11 | Adversários externos (GRF MARL): os 9 vencem a s3 e a liga | 9 políticas 5 contra 5 pré-treinadas do GRF_MARL, montadas como times da arena (10 partidas por par). A s3 (`my_team/`) fica em 11º de 14 (rating 848) e perde de 8 dos 9, de −0,5 a −8,5 gols por partida. A liga (8ª) também perde de todos. O melhor é o `GKBug_v0` (1301). |
| 07/11 | cuju 0.2.0 e o GRF MARL dentro do treino; `b4_destilacao` preparada | A 0.2.0 dá as mesmas 8 partidas bit a bit que a 0.1.0. Os professores do GRF MARL em torch dão 100% das ações da versão da arena em 48 mil passos. Destilação com DAgger, KL para o professor, GRF MARL como adversário no lote e na avaliação. |
| 07/11 | `b3b_adversarios` (seed 1): só a liga equilibrada melhora sem perder para o ponto de partida; o ganho contra a IA é o flanco | Contra a IA 1,0: IA difícil +9,38, liga equilibrada +6,19, controle +6,17 (s3 +5,39). Espelhados, os três caem para −0,55 a +0,45. Na arena, a liga equilibrada vence a s3 por +5,50 e o template por +10,35 (rating 1745, 2ª atrás da liga). A IA difícil e o controle perdem da s3. Contra o GRF MARL: liga 1053, liga equilibrada 1014, s3 880. O motivo para preferir a s3 à liga caiu, e o `my_team/` passa a ser a liga (08/11). |
| 08/11 | Ideias da turma ainda sem código: memória em várias escalas e principal com exploiter | Memória: médias de ~20–30 features em janelas que dobram (até ~51 s), pesos novos zerados e uma cabeça que prevê o adversário. Exploiter: uma rede que só treina para vencer a principal, que joga contra ela metade das partidas. Ordem: espelho (`b3c`) → GRF MARL (`b4`) → memória → exploiter. |
| 08/11 | `b3b` seed 2 e `b3c_espelho`: a seed 2 repete a 1; espelhar o treino corrige o flanco, mas não sobe na arena | Só a liga equilibrada vence a s3 de novo (+5,55). Espelhar metade das partidas leva o controle de −0,53 a +2,94 contra a IA 1,0 espelhada, mas na arena os dois braços perdem da liga por ~6 e ficam no grupo de baixo do GRF MARL. O espelho fica como ingrediente da `b4`. |
| 08/11 | `b4_destilacao`: imitar o GRF MARL é o primeiro salto contra times de fora; o aluno do PassingMain_v2 é o 1º no torneio | A destilação pura do PassingMain_v2 é a 1ª de 27 no GRF MARL (1365, acima do GKBug_v0) e vence a liga 19V 1E 0D, mas faz +0,02 contra a IA 1,0. A fase 2 de PPO piora os dois alunos na arena e melhora contra a IA (o PPO do GKBug: +8,17, +6,73 espelhado). O `my_team` espera as seeds 2. |
| 08/11 | Seeds 2 e 3 da liga e seeds 2 das destilações: as duas receitas se repetem; nenhum dos nossos vence os 9 do GRF MARL | Os alunos do passe são o 1º e o 2º de 31 no GRF MARL (1346 e 1319) e empatam entre si (−0,10). As 3 ligas perdem dos 9 (−1,9 a −2,6 por partida); a liga s2 é a melhor contra a IA 1,0 (+2,92), mas perde das outras duas ligas. Cada aluno perde de times diferentes. Próximo: `b4b_fase2` (fase 2 sem a IA forte e exploiter) na fila. |
| 08/11 | Planejador com o simulador contra o GRF MARL: planejar 1,6 s transforma as derrotas do aluno em vitórias | Com o cuju como modelo perfeito (adversário incluído) e o crítico do aluno fechando o horizonte de 16 passos, o aluno do passe vai de −0,63 a +2,38 contra o defense_v3 (29V 3E 0D) e de +0,22 a +1,81 contra o PassingMain_v2; o do GKBug, de −0,03 a +0,81 contra o GKBug_v2. Custa 75–112 ms por decisão e não cabe na arena: o caminho é destilar o planejador na rede. |
| 08/11 | Seletor de estilo: o aluno do GKBug e, contra quem segura a bola parada, o do passe | A memória troca de rede quando o adversário fica 5 s seguidos com a bola parada nos pés (só a família GKBug e estátuas fazem isso). No GRF MARL tem o melhor saldo médio contra os 9 de todos os times (+1,76; os alunos +1,07 e +1,17) e passa no `arena.check` (o probe gravado pelo próprio agente resolve o FAIL do aluno do GKBug), mas perde dos nossos dois alunos (−0,4 e −0,6) e fica em 6º (1266). |
| 08/11 | `my_team` passa a ser o aluno do PassingMain_v2; o "time do passe" passa pouco | Decisão do Fred: o aluno do passe (1º no GRF MARL, vence a liga 19 de 20) é o `my_team` por enquanto (PASS 800/800). Medido no cuju, o PassingMain_v2 faz 7–16 passes por partida e conduz e chuta; o aluno faz 4–15, com o mesmo saldo. Quem passa é a família GKBug (27–34). |
| 09/11 | O exploiter treinou contra uma versão mais fraca do aluno; corrigido (`pool_fixos_det`) e refeito | No treino, a rede fixa do `pool_fixos` sorteava ações. O aluno determinístico (o do torneio) vence essa versão por +1,31, e contra ele o exploiter faz −1,45: não achou nada. Com `pool_fixos_det` a rede fixa joga como no torneio; o `b4x_exploiter_gkbug` sai assim, e o do passe é refeito (`b4x_exploiter_det`). O `b4x_principal` treinou contra um adversário fraco. |
| 09/11 | `b4b_fase2` (5 de 9 runs): com o KL fixo, a fase 2 passa o aluno do passe; com o KL caindo, perde dele | O `b4b_kl_fixo` (KL 0,2 fixo, lote sem a IA forte) é o 1º no GRF MARL (1344, aluno 1311, IC sobrepostos) e no torneio da `b4b`. Vence o aluno (+0,30) e o template (+3,90), e a pior derrota contra os 9 é −0,2. Com o KL caindo a zero os dois alunos caem (1150 e 1053), e o do passe quase para de passar (2 passes por partida, contra 22). O principal empata com o controle: o exploiter dele era fraco. Falta a seed 2 do KL fixo. |
| 09/11 | `b1c` (s1): 200M de PPO padrão não chegam ao template | O template é o 1º do torneio (1405). O 4→4 vence o 1→4 (+1,35) e fica em 2º (1194), mas perde do template por −3,25. O 1→4 vence a IA 0,05 por +12,66 atacando por um flanco (−0,19 espelhado). |
| 09/11 | `b4b_fase2` completa: o KL fixo se repete e é o 1º no GRF MARL; o exploiter não acha buraco no aluno do passe | As duas seeds do KL fixo são 1ª e 2ª nos dois torneios. O `b4b_kl_fixo_s2` é o 1º de 37 no GRF MARL (1360) e o primeiro sem derrota contra os 9 (8 vitórias e um empate). Contra o `my_team`, empata (−0,13 em 30 partidas). O exploiter corrigido perde do aluno do passe (−0,80). O do GKBug vence o aluno dele (+1,60) e o seletor (+1,05), e o KL fixo fecha esse buraco. Candidato a `my_team`: `b4b_kl_fixo_s2`. |
| 09/11 | `my_team` passa a ser o `b4b_kl_fixo_s2` | Decisão do Fred: o 1º de 37 no GRF MARL, sem derrota contra os 9, empata com o aluno do passe (o `my_team` anterior). `arena.check` PASS (probe 800/800, `act()` 0,13 ms). Falta definir o nome do time e os membros no `manifest.yml`. |
| 09/11 | Próxima leva: `b4c_kl_fixo` na fila do LAB150 e a destilação do planejador no Mac | Job 231 (na fila; só o c4 no ar, ocupado por outros): exploiter do `my_team`, geração 2 com os nossos melhores e o exploiter no pool, e seeds 3 a 5 da receita inteira. No Mac: a rede aprende as escolhas do planejador com o simulador contra os 9 do GRF MARL e a IA, e depois vai para a arena. |
| 10/11 | A destilação do planejador não melhora o `my_team` | A rede ajustada acerta só 3% das jogadas que o planejador trocou (validação) e empata com o `my_team`: 1º e 2º no GRF MARL (1362 × 1352, intervalos sobrepostos), 0,0 no confronto direto e saldo médio menor contra os 9 (+1,40 × +1,56). Não entra. |
| 10/11 | Memória da partida implementada; braço `b4c_memoria` na bateria do job 231 | Médias móveis de 22 sinais do adversário em 6 escalas, na entrada da rede (pesos zero: começa igual ao `my_team`), e uma cabeça que adivinha o adversário. Testes bit a bit, miniatura e `arena.check` PASS (probe 3200/3200). O braço é a geração 2 com memória. |
| 10/11 | O Omega Student, do André, vence os nossos no cuju | Saldo médio de +0,88 [+0,56, +1,21] contra os nossos 4 melhores em 128 partidas (61% de vitórias); contra o `my_team`, +0,66 [−0,06, +1,37]. Faz +3,53 contra o template. O zip veio sem a rede do time: jogou o aluno, que é quem joga a partida pelo decision.json dele. |
| 10/11 | `b4d_omega`: treinar contra o Omega Student | O aluno do André em lote no cuju (`treino/omega.py`; entradas iguais às dele bit a bit; contra o `my_team` joga como o original, −0,21 × −0,43 em 96 partidas, dentro do erro). Bateria com o Omega em ~17% do lote, sem e com memória; miniaturas ok. |
| 10/11 | Jogar sorteando (T=0,3) ou com a média de 3 redes sobe contra o GRF MARL no cuju | Sem treino: o `my_team` a T=0,3 faz +1,54 contra os 9 (+0,42 sobre a base) e o conjunto de 3 faz +1,47 (+0,35); T≥0,5 piora, e contra o Omega nada muda. **Na arena o ganho some**: o `my_team` fica. Código da `b5_grande` (rede 3 x 512, `obs_v3`, professor = o `my_team`) pronto. |
| 10/11 | O exploiter não acha buraco no `my_team`; a geração 2 vence o `my_team` (+0,75); liga com exploiters, rodada 1 | Na arena, 20 partidas cada: exploiter × `my_team` −0,10; geração 2 × `my_team` +0,75; contra o Omega, `my_team` −0,25 e geração 2 −0,45. Nova bateria `b8_liga`: exploiters de versões anteriores e de outra linhagem, e um principal com menos âncora no GRF MARL. |
| 11/11 | Job 239: a memória, o treino contra o Omega e a rede grande destilada não passam da geração 2 | No cuju, em confronto direto (64 partidas), a memória (+0,16) e o treino contra o Omega com memória (+0,14) empatam com o `my_team`; a geração 2 o vence (+0,53 [+0,15, +0,91]). Ninguém vence o Omega (96 partidas: geração 2 0,00, `my_team` −0,27, rede grande −0,36). A rede grande (3 x 512, `obs_v3`) aprende a jogar como o `my_team` (85% das ações; arena +0,25 em 20), mas perde do Omega na arena (−0,55). O PPO dela (`b5_grande`) caiu por um bug de leitura do `--set` (`3e-05` virava texto), já corrigido. |
| 11/11 | O PPO da rede grande sobe no fim; os exploiters da liga não acham buraco na geração 2; torneio no cuju no LAB150 | `b5_grande` (100M, job 250): na avaliação do treino, +0,44 contra o `my_team` e −0,06 contra o Omega no fim. Os dois exploiters do Daniel perdem da geração 2 durante todo o treino (−1,72 e −1,52 no fim). Sem Docker no lab, o torneio de escolha do `my_team` roda no cuju (`experimentos/scripts/torneio_cuju.py`), depois de mais 100M da rede grande com a receita da geração 2. |
| 12/11 | Torneio no cuju: o principal da liga (rodada 1) é o melhor em tudo e vence o `my_team` também na arena | Em 128–256 partidas por par: +1,48 contra os 9 do GRF MARL (`my_team` +1,26), +0,45 contra o Omega (o primeiro dos nossos com IC acima de zero), +0,66 contra o `my_team` e +0,48 contra a geração 2. Na arena: 12-5-3 contra o `my_team` (+0,85 [+0,29, +1,41]) e 7-5-8 contra o Omega (0,00). Os exploiters não ajudaram: o ganho veio de menos âncora no GRF MARL e do Omega no lote. A rede grande empata com a geração 2, e mais 100M não a melhoram. Candidato a `my_team`. |
| 12/11 | `my_team` passa a ser o principal da liga, rodada 1; rodada 2 nas duas contas; medida de vício e estilo | Decisão do Fred. `arena.check` PASS (probe 800/800, `act()` 0,13 ms). Rodada 2: principal com KL 0,05 e o defense_v3 e o Omega com peso 3 (conta do Fred); exploiters com âncora e com currículo de alvos (conta do Daniel). O torneio no cuju ganha redes reservadas, que nunca entram no treino, e a fração de ações iguais às do PassingMain_v2, do GKBug_v0 e do Omega. |
| 12/11 | Rodada 2: o principal novo é melhor em tudo, sem vício; o estilo não se move | No cuju: +0,25 [+0,06, +0,43] contra M1, +1,64 contra os 9 do GRF MARL (pior dos 9: +0,56, era +0,06), +0,91 contra o Omega e +7,68 contra os reservados (M1 +6,92). Na arena: 10-6-4 contra M1 (+0,25, IC cruza o zero) e 11-4-5 contra o Omega (+0,80). As ações iguais às do PassingMain_v2 ficam em 42–43% em todas as gerações, do `my_team` de 09/11 até agora. |
| 12/11 | `my_team` passa a ser o principal da rodada 2; rodada 3 sem KL; cada job do lab termina com o veredito | Decisão do Fred. `arena.check` PASS (probe 800/800, `act()` 0,12 ms). Rodada 3: KL 0 para o PassingMain_v2 (medido, fora da loss), para soltar o estilo. O torneio ganha o portão automático (`--campeao`, `portao.md`), e o job do lab exporta e mede os exploiters; o Mac fica só com o `arena.check`. |
| 12/11 | Fechamento automático: toda fila do lab termina avaliando tudo | `experimentos/scripts/fechamento.py`: acha o campeão (o checkpoint do `my_team/`) e os runs novos desta conta e das outras, e faz o torneio com o portão, a exportação de quem passa e o confronto dos exploiters. Teste no Mac ok. |
| 12/11 | Rodada 3: sem KL o estilo se solta e o time piora em tudo; nenhum exploiter acha buraco em M2 | Sem o KL para o PassingMain_v2, as ações iguais às dele caem de 42% para 16%, mas o principal da rodada 3 perde de M2 por −1,43 [−1,65, −1,20] e piora contra o GRF MARL (+0,11, M2 +1,64), o Omega e os reservados; só melhora contra o template. NÃO PASSA: M2 continua no `my_team`. Exploiters do Daniel contra M2: a âncora segura a entropia mas perde (−2,66); o currículo (`b8c_cur3`) empata (−0,14 [−0,34, +0,05]), o primeiro exploiter no nível do campeão. |
| 12/11 | Rodada 4: o meio-termo do KL (0,02), com o exploiter do currículo no pool | Decisão do Fred. Mesma receita da rodada 2, com KL 0,02 para o PassingMain_v2 (rodada 2: 0,05; rodada 3: 0) e o `b8c_cur3`, que empata com M2, no pool com peso 2 e nas avaliações. Job 320 na fila do lab; a fila termina com o `fechamento.py`. |
| 13/11 | Rodada 4 (KL 0,02) passa no portão: vence M2 e o Omega, o estilo mexe pouco | No cuju: +0,40 [+0,19, +0,60] contra M2, +1,50 contra o Omega (M2 +0,91), +7,95 contra o template, e empata com M2 contra o GRF MARL (+1,55 contra +1,64) e os reservados (+8,06 contra +7,68). Ações iguais às do PassingMain_v2: 39% (M2 42%, rodada 3 16%). `arena.check` PASS. Candidato a `my_team`. |
| 13/11 | `my_team` passa a ser o principal da rodada 4 | Decisão do Fred. `arena.check` PASS (probe 800/800, `act()` 0,14 ms). Checkpoint em `relatorio/dados/b8e_liga_r4/campeao_principal_r4.pt`. |
| 13/11 | Treino longo sem âncora: 2,5B passos a partir do `my_team` (`b9_livre`) | Ideia do Fred: deixar o time sem KL desenvolver o próprio estilo pelo máximo que um job do lab permite (~37 h, 25 vezes o maior treino até aqui). A rodada 3 prevê platô abaixo do `my_team`; a pergunta é se o tempo muda isso. Na conta do Daniel, o mesmo treino sem o template e sem a IA no lote (`b9_livre_organizado`, job 340). |
| 13/11 | Análise do Daniel dos exploiters da rodada 2: o currículo não está isolado do ponto de partida | Âncora e currículo melhoraram quase o mesmo contra M1 em 75M (+0,74 e +0,75); o que separa os dois é de onde partiram (−3,05 e −0,59). O `avaliar_cada` conta updates (10 = 2,6M passos), e o `melhor.pt` dos exploiters é o melhor contra a IA. Etapa extra e controle do currículo adiados; o Daniel roda o braço longo sem template (`b9_livre_organizado`). |
| 13/11 | Perfil de estilo dos campeões: três famílias, e o KL escolhe entre elas | Nossa linhagem própria joga em enxame (todos na bola, chuta muito, quase não passa) e massacra o template, mas perde feio do Omega. A destilação trouxe um 2-2 espaçado (26 m entre companheiros, 30–40 passes, 20% de sprint) que ganha dos times organizados. Sem KL, o time volta para o enxame (rodada 3); com KL 0,02, chega um pouco mais perto da bola e chuta mais, e é o melhor. A conversão fica em ~9–11 gols a cada 100 chutes em todos. |
| 15/11 | Treinos longos sem KL (2,5B passos): nenhum passa do `my_team`; os dois largam o 2-2 em 0,3B e acham estilos novos, mais fracos | Com o template e a IA: −0,79 contra o r4, +14,3 contra o template (um atacante fixo na frente e três atrás). Sem eles: −0,69 contra o r4, +3,5 contra o template e +3,0 contra os reservados (bloco baixo, 18% de posse). Os dois em 9% de ações iguais às do PassingMain_v2. Tirar o template não segura o 2-2; 25 vezes mais treino sem âncora não alcança os 100M com âncora. |
| 16/11 | Análise do Daniel dos treinos longos; a `b10_origem_enxame` separa o que tira o time do 2-2 | Os números dele batem com os nossos. O novo: sem template e sem IA, o time ainda tinha 19,7 m entre companheiros aos 52M (13,9 m com eles), então o template acelera a saída do 2-2, mas não a causa. Sobram o self-play, os adversários fixos (GRF MARL e Omega) e o PPO com a recompensa de gol (o lote não tem shaping). Dois braços sem KL, 100M a partir do r4, na conta do Daniel: só adversários fixos e só self-play. |
| 16/11 | Varredura de dificuldade do `my_team` (r4) | Vence a IA em todas as dificuldades, de +3,77 (0,05; 62V 2E 0D) a +0,55 (1,0; 30V 24E 10D), 64 partidas cada no cuju. Contra a IA 1,0 vence menos que o enxame do 1→4 (+2,75 em 05/11). Vira a tabela 7 do relatório. |
| 17/11 | Seeds 3 a 5 da receita inteira (destilação + KL fixo) no LAB150, job 1783 | Com a entrega final em 01/12, há tempo para as 5 seeds dos slides de boas práticas: 6 runs, ~5,5 h de GPU mais as avaliações, no PC c5. O lab estava instável: 4 envios caíram em 1 s com o sinal 53, como os de outros usuários, e o f2 não enxergou a GPU. |
| 17/11 | Na mesma fila do job 1783: seeds 4 e 5 do PPO padrão e o perfil das 20 redes | Para ter 5 seeds de cada receita, PPO padrão, receita v2, 1→4 e destilação + KL fixo, e compará-las com IQM e IC 95% amanhã. A seed 3 do KL fixo levou 3h20 com as avaliações; a fila deve terminar por volta das 6h de 18/11. |
| 19/11 | 5 seeds de cada receita: a destilação + KL fixo é a única que não perde de ninguém por muito | IQM do saldo médio contra o template, o Omega e o PassingMain_v2, com IC 95%: PPO padrão −4,66, receita v2 −0,80, 1→4 −2,05, destilação + KL fixo +1,45 [+1,27, +1,57]. As 5 seeds da destilação jogam o mesmo 2-2, a 26 m e com ~31 passes. Na conta do Daniel, uma rodada 5 com variações do r4; só a de γ = 0,997 passou no portão, por pouco. |
| 19/11 | Treino longo com âncora e γ = 0,997, `b11_longo_gamma997`, no LAB150, job 1864 | O controle longo do Daniel com KL 0,02 sobe contra o r4 pelo treino inteiro, de −0,4 para ~+1,0 em 1,47B, e o γ = 0,997 foi a única variação da rodada 5 que passou no portão. Este braço junta os dois: 1,5B a partir do r4, ~1 dia, com o fechamento no fim. |
| 19/11 | Seed 2 do treino longo com γ = 0,997, na segunda vaga do lab, job 1866 | O lab passou a permitir 2 jobs por pessoa. A seed 2 repete a 1, que roda no 1864, para ver se a subida do treino longo com âncora se repete. O envio para o d1 caiu com o sinal 53 e o a2 pegou. |
| 19/11 | `b10_origem_enxame`: o estilo do professor cai igual com só adversários fixos e com só self-play | Sem KL, as ações iguais às do PassingMain_v2 caem de 33–34% para 13–14% em 100M nos dois braços: quem tira o time do 2-2 é o PPO sem âncora, não o self-play nem os adversários fixos. O que entra no lugar depende do lote: só fixos junta os jogadores, 21 → 14 m, e segura o Omega; só self-play mantém ~23 m e segura o r4. |
| 19/11 | As checagens do começo, refeitas no r4, e vídeos dos dois estilos novos | Contra estátuas, 64V e +12,5 por partida; contra o aleatório, 64V e +13,1; com o campo espelhado, +3,94 contra a IA 0,05 e +0,66 contra a 1,0, iguais ao campo normal. Vídeos do atacante fixo e do bloco baixo contra o r4, que venceu por 4-0 e 5-0. |
| 19/11 | O portão ganha 3 reservados de estilo, e o fechamento ganha as checagens do começo | Os 3 reservados antigos são de enxame. Entram o r3 sem KL e os dois braços do b10, fora do pool de todos os treinos, como um segundo grupo do portão. Quem passa no portão passa também por estátuas, aleatório, IA em 5 dificuldades e campo espelhado, ao lado do campeão. |
| 19/11 | O enxame dos adversários, todos contra o r4 | O professor e o Omega têm 13% dos passos com 3 ou mais jogadores perto da bola; o r4, 19%; o atacante fixo e o bloco baixo, 34–39%; o defense_v3 do GRF MARL e a liga s1, ~68%. Os momentos de enxame do r4 estão no nível dos times organizados. |
| 19/11 | Tabela 8: o `my_team` contra o `random`, o `builtin` e as 8 versões anteriores, na arena | 1º com 1600 [1526, 1695] em 1.100 partidas, 20 por par. Vence as 20 contra o `random`, o `builtin` e as versões que imitam o template, e não perde de nenhuma da destilação, de +0,30 a +1,45 por partida. Nenhuma derrota por WO e 0,38 ms por `act`. |
| 19/11 | `b12_penalidade_enxame`: penalidade para o 3º e o 4º jogador perto da bola, no lugar da âncora | Ideia do Fred. 4 braços do r4, 100M sem KL: controle, penalidade sempre, só com a bola nossa, e sempre com o gol sofrido valendo 2. Medido antes: os times de enxame se juntam mais com a bola, de 42 a 78% dos passos, contra 10–19% do professor, do Omega e do r4, e o r4 se junta mais sem ela. Roda no LAB150, job 1888, na vaga que a seed 2 do b11 deixou: ela morreu às 05:50 e volta depois da b12. Parcial às 17h40: o `sempre` corta o enxame de 37% para 12% com o mesmo saldo médio contra as redes, mas perde do Omega por 1,5. Portão, às 22h19: nenhum dos 4 passa. Todos perdem do r4, de −0,43 a −1,34, o controle sem penalidade inclusive, e jogam ~1,1 pior contra o GRF MARL. A penalidade não entra. |
| 19/11 | `b13_passe_espaco`: o passe no lugar do chutão | Ideia do Fred, depois do vídeo do b12. Três termos novos, testados contra numpy: pares de companheiros colados, sem olhar a bola, para que chutar a bola longe não alivie; +0,05 pelo passe curto certo para quem estava livre, até 3 por posse; −0,05 pela bola chutada que o adversário recolhe. 3 braços com a receita do b12, comparados com o `b12_controle`. Rodou no LAB150, job 1937. Portão, à 0h06 de 21/11: nenhum passa, e todos perdem do r4, de −0,66 a −1,26. O comportamento muda como o pretendido: o `passe` triplica os passes curtos contra o r4, de 0,61 para 1,95, e os dois termos juntos espalham o time com 1,47 passe por partida. Sem a âncora, o time fica mais fraco, e nenhum termo entra. |
| 19/11 | O treino longo com âncora, `r5_longo`, passa no portão; o `r6_tizero_longo` não rodou; o `r6_continua` segue o r5_longo | Contra o r4: +0,77 [+0,57, +0,96] no confronto direto, +2,96 contra o template, +1,27 contra os reservados, +0,27 contra o GRF MARL, com o mesmo estilo (39%). O job 1788 do TiZero longo caiu em 8 s no f2, sem GPU. O código do TiZero fica fora do git: a b12 e a b13 do Fred já cobrem as duas ideias. O `r6_continua` roda mais 1,5B a partir do r5_longo, para ver se a subida continua. |
| 20/11 | O treino longo com γ = 0,997, `b11_longo_gamma997`, passa no portão e vira o `my_team` | Contra o r4: +1,05 [+0,84, +1,25] no confronto direto, +1,01 contra o GRF MARL, +0,98 contra o Omega, +4,95 contra o template e +2,04 contra os reservados, a maior margem até aqui, com o mesmo estilo, 40%. Fica acima do `r5_longo` em todas as linhas, mas os dois só se comparam pelo r4. `arena.check` PASS. A tabela 8 e a seção 2 do relatório precisam ser refeitas com ele. |
| 20/11 | Queda do c2 e do c4 | O 1888, com a seed 2 do b11, e o 1903 do Daniel, com o `r6_continua`, voltaram à fila, caíram de novo no d4 e retomaram do checkpoint às 9h44, no f4 e no c2. Perderam ~40 min. Às 18h43 a seed 2 morreu com falha de segmentação em 1,33B de 1,5B e retomou do `retomada.pt` de 1,31B no fim da fila do 1937, depois da b13. A troca da fila com `mv` cortou a passada em andamento, porque a pasta pessoal é de rede, mas a passada seguinte rodou tudo. |
| 21/11 | A seed 2 do γ = 0,997 também passa no portão; o `r6_continua` empata com o `r5_longo` | Contra o r4, a seed 2 faz +0,84 [+0,61, +1,06] no confronto direto, e a seed 1 tinha +1,05. As duas vencem o r4 em todas as linhas, com o mesmo estilo: a subida do treino longo se repete. Mais 1,5B a partir do `r5_longo` não muda nada, −0,03 [−0,22, +0,16] contra ele em 256 partidas. O `my_team` fica com a seed 1. |
| 21/11 | `b14_passe_ancora`: o passe da b13 com a âncora | Pedido do Fred. A receita da b13 com KL 0,02: um controle novo, o passe e o passe com os pares colados, do r4, 100M. Sem KL, o passe triplicou os passes curtos, mas o time perdeu do r4. Com a âncora, o passe não custa nada no portão. O `passe_kl` vence o r4 por +0,20 [+0,03, +0,37], igual ao controle, e faz 1,84 passes curtos certos por partida contra o r4, contra 1,22 do controle, sem amontoar o time. O `passe_espaco_kl` passa ainda mais, mas piora contra os 9 GRF MARL e não passa no portão. Nenhum chega perto do b11, que fica no `my_team`. |
| 21/11 | O b11 s1 vence o `r5_longo` e o `r6_continua` no confronto direto; o `r7` continua o b11 com lr baixa | 256 partidas cada: +0,45 [+0,27, +0,63] contra o `r5_longo`, que só difere no γ, e +0,41 [+0,23, +0,58] contra o `r6_continua`. O γ = 0,997 conta. O `r7`, na conta do Daniel, roda mais 1,5B a partir do b11 s1 em dois braços, lr 3e-5 fixa e de 1e-4 a 3e-5, jobs 2026 e 2027. |
| 22/11 | O `r7_lr1e4` passa no portão contra o b11 s1 por pouco; o `r7_lr3e5` empata | +0,21 [+0,03, +0,39] e +0,05 [−0,15, +0,26] no confronto direto. O `my_team` continua o b11 s1 até um confronto com outra seed e a seed 2 de treino, que o Fred roda na b15. |
| 22/11 | `b15_passe_b11`: o passe a partir do b11 | Pedido do Fred. Os dois braços do `r7_b11` do Daniel, que continuam o b11 s1 por 1,5B, com o `r_passe` e o `r_passe_errado` a mais. O passe dobra os passes curtos certos contra o b11, de ~1,8 para ~3,7 por partida, sem mudar o saldo nem o enxame. A seed 2, de 24/11, repete o efeito: 4,2 passes curtos contra 1,8. No portão contra o b11, o passe faz +0,20 e +0,16 nas duas seeds com a lr de 1e-4, sem passar, e o controle faz +0,21 e +0,27, passando nas duas. A diferença cabe no ruído. Com a lr de 3e-5, o passe passa, com +0,26, e o controle não. No confronto direto, o passe empata com o `r7_lr1e4`, em −0,11 [−0,32, +0,10]. Três candidatos ao `my_team`, que empatam entre si. No torneio entre eles e o b11, com 2.048 partidas por par, o `r7_lr1e4` vence os outros três com o IC acima de zero, +0,32 contra o b11. |
| 23/11 | `r8_jogada`: o gol de jogada coletiva por cima do passe da b15 | O time já dribla 7 a 9 vezes por partida, mas só 10 a 12% dos gols contra a IA saem de posse com passe, e o passe da b15 não muda isso. Medidas `dribles` e `gols_com_passe` na avaliação, termos `r_drible` e `r_gol_jogada` no treino, teste 7 contra numpy; dois braços com o `r_gol_jogada` de 0,2 e 0,5 sobre a receita do `b15_passe_lr3e5`. |
| 24/11 | O `r7_lr1e4` confirma contra o b11 s1 com outra seed; o `r8_jogada02` e o `r9_gamma999` começam | 512 partidas com a seed 777: +0,26 [+0,13, +0,39]; a seed 2 de treino do Fred também passa, +0,27. Jobs 2073 (`r8_jogada02`) e 2075 (`r9_gamma999`, o b11 com γ = 0,999); o `r8_jogada05` não rodou. |
| 25/11 | O `r8_jogada02` passa no portão e empata com o `r7_lr1e4`; o γ = 0,999 não passa | `r8_jogada02` +0,25 [+0,02, +0,47] contra o b11 s1 e o melhor contra os 9 GRF MARL, +3,07; empata com o `r7_lr1e4` no torneio do Fred, +0,06 [−0,01, +0,13] em 2.048 partidas. Mais passes curtos, mas a fração de gols com passe fica no ruído. `r9_gamma999` −0,25 [−0,45, −0,05]: o γ bom é 0,997. O `my_team` continua o b11 s1; ymls em `baterias/`. |
| 25/11 | O `r8_jogada02` vira o `my_team` | Decisão do Fred, depois do torneio de 24–25/11: empata com o `r7_lr1e4`, +0,06 [−0,01, +0,13], vence o b11 por +0,30 [+0,22, +0,37] e é o melhor contra os 9 GRF MARL, +3,07. `arena.check` PASS. Os confrontos do Daniel com a seed 777 repetem o empate, +0,02 [−0,12, +0,16]. Seed única: as seeds 2 e 3 rodam nos jobs 2193 e 2194. |
| 26/11 | As seeds 2 e 3 do `r8_jogada02` vencem o b11, mas não alcançam a seed 1 | +0,19 e +0,24 contra o b11 no torneio, com o IC acima de zero; contra a seed 1, −0,06 e −0,07, empate. O portão foi contra o r8, porque o clone do lab puxou o e179e6d antes do fechamento. Um erro da preparação do torneio, 8 tarefas do r8 com o nome do b11, foi corrigido em 27/11. O `my_team` continua a seed 1. |
| 27/11 | Os dois `r10` vencem o `r8_jogada02`; o `r10_de_sopa` vence todos os times que enfrentou | Uma geração a mais com a receita do r8, lr de 1e-4 a 3e-5 e o pool com os mais fortes: o `r10_de_sopa`, a partir da média dos pesos de 4 times, vence o `r8_jogada02` por +0,41 [+0,27, +0,55] e o `r10_de_r8` por +0,29 [+0,15, +0,43], 512 partidas. Os dois passam no portão contra o b11 s1 e empatam entre si, +0,12 [−0,02, +0,25]. 1 seed; lr, pool e ponto de partida mudam juntos. Candidato a `my_team`: o `r10_de_sopa`. |
| 27/11 | O estilo do b11 é o mesmo das rodadas da liga | Perfil do b11 ao lado do r4, no Mac: o mesmo 2-2 espaçado da destilação, 42% das ações iguais às do PassingMain_v2, contra 41% do r4. O b11 sobe a linha da frente, chuta menos, pede mais passes e vence o painel por mais. Para o amistoso, o b11 e o r4 mostrariam o estilo do `my_team`. |
| 27/11 | O cruzamento veio do PassingMain_v2, não do Omega | Medida nova de cruzamento, para os dois times. O aluno do passe, de antes do Omega, já cruza 1,6 vez por partida, como o Omega, e a liga s1, sem professor, quase nunca. O PPO reduziu o cruzamento até o r4, 0,4, e o b11 e o r8 o trouxeram de volta, 1,0 e 1,9. Ação por ação, só 10% iguais às do Omega, o mesmo de quem nunca jogou contra ele. |
| 27/11 | O b11 vai ao torneio amistoso como DFDM | Decisão do Fred: medir o campeonato sem mostrar os melhores. O b11 vence o GRF MARL e o Omega, e o melhor rende ~0,5 gol por partida acima dele contra os mesmos adversários. Pacote em `teams/amistoso/DFDM.zip`, com o nome e os membros no manifest, `arena.check` PASS. |
| 27/11 | O `r10_de_sopa` no GRF original e o nome DFDM | Na arena, 20 vitórias em 20 contra o Omega, 88-6; contra o r8, +0,07 [−0,33, +0,46], e contra o b11, +0,28 [−0,09, +0,66], em 60 partidas cada, abaixo do cuju, mas dentro dos intervalos. Mesmo estilo da linhagem, 81% de passes certos e o que mais cruza. O time se chama DFDM, e o `my_team` foi reexportado com o nome e os membros. |
| 29/11 | O `r10_de_sopa` vira o `my_team`, empacotado para a entrega | Decisão do Fred: é a entrega final e vai também ao amistoso. Vence o r8 por +0,41 no cuju e o Omega em 20 de 20 na arena. Exportado como DFDMv2, para diferir do b11 do amistoso, com os membros; `arena.check` PASS no `my_team` e no `teams/entrega/DFDMv2.zip` aberto. |
| 30/11 | O relatório passa a ter o `r10_de_sopa` como agente final | Pedido do Fred, com seis ajustes do texto. Refeitos com o r10: a dificuldade da IA, de +5,53 a +0,70, com o mesmo estilo em todas, porque a dificuldade é só do adversário; o perfil do b11, do r8 e do r10 com 64 partidas, para as figuras; e a arena, 20 partidas contra cada uma das 11 versões anteriores, o `random` e o `builtin`, sem perder no saldo de nenhuma e empatando com o b11 e o r8. Seção 3.5 nova, os treinos longos e a sopa, e o parágrafo do uso do Claude Opus 5.5. O PDF tem 6 páginas. |
<!-- /indice -->

<details>
<summary><b>Como escrever uma entrada</b> (modelo e lembretes de medição)</summary>

Escreva a entrada **antes** de passar para a próxima coisa, e acrescente a linha dela na tabela
acima. Um experimento abandonado vale tanto quanto um que funcionou. Seja curto: tabela grande de
bateria vai para `relatorio/dados/<bateria>/` e aqui fica só o link, os números que decidem e a
decisão.

```
## AAAA-MM-DD — título curto

**O que motivou.** O comportamento observado que levou a isto, com o dado ou a figura.
**O que foi rodado.** Config, seeds, caminho do run, link do W&B, comando.
**Quanto tempo levou.** Tempo de relógio e se havia outros runs em paralelo.
**O que os números mostraram.** Com os valores, não a impressão.
**Decisão.** O que entra, o que sai, o que vem a seguir.
```

- Tempo de relógio só é comparável entre runs feitos **um de cada vez** (um teste curto rodado em
  paralelo derrubou um treino de ~10 mil para ~5 mil passos/s). Se o número vai para o relatório,
  rode isolado e anote que estava isolado.
- Progresso contra adversário móvel (self-play) **não** se mede pela recompensa de treino. Meça com
  `arena.match` contra `random`, `builtin` e snapshots antigos, e com `arena.tournament` entre as
  nossas versões.
- Cada partida da arena usa seed nova: jogue o suficiente para ver tendência e use os intervalos
  do `ratings.csv`.

</details>

---

## 2026-10-31 — repositório do projeto criado

**O que motivou.** O enunciado (reescrito em 20/10/2026) cobra a duração de cada fase do treino e os
experimentos descartados — registro que só existe se for feito durante o trabalho.

**O que foi feito.** Repositório do projeto criado com os documentos do professor para esta
atividade em `referencia/`, `my_team/` partindo do agente scriptado de referência do professor, o
`docker-compose.yml` da arena e o `CLAUDE.md` com o contexto do projeto.

**Estado.** Nada rodado. A imagem da arena ainda não existe nesta máquina — construí-la é o caminho
crítico.

**Próximo.** Construir a imagem da arena, depois `arena.check my_team` até dar `PASS`.

## 2026-10-31 — cuju como motor de treino; ambiente montado

**O que motivou.** O professor recomendou o cuju (github.com/AndreKoraleski/cuju, v0.1.0 de
27/10/2026): reimplementação bit-exata do GRF 2.10.3 commit `3d9e754` em C++/CUDA, com milhares de
partidas em lote. O treino vai rodar em máquinas com RTX 4090 via SSH. Conferido: o `master` do GRF,
que a nossa imagem compila, é exatamente o `3d9e754`. O jogo é o mesmo, mas as partidas não batem
bit a bit, porque a imagem é Ubuntu 22.04/glibc 2.35 em arm64, não o build de referência do cuju.

**O que foi feito.** `uv venv --python 3.12 .venv` + `uv pip install cuju` (torch 2.15, numpy 2.5;
o `uv` não teve o erro de SSL do `pip`). `python -m cuju.check`: **PASSED, 24/24 casos na CPU**
(`runs/logs/cuju_check.log`). Primeira imagem da arena: **3 min 26 s** de build, arm64,
3,36 GB (`runs/logs/docker_build.log`; substituída em 01/11 pela imagem própria, ver abaixo). `arena.check my_team` (template scripted, 1 jogador):
**PASS**, 12–0 contra `random` e **2–0 contra `builtin`**, GRF real a ~600 passos/s.

**Decisão.** Treino no cuju (CPU no Mac, GPU nas 4090) e avaliação oficial na arena com o GRF real.

## 2026-10-31 — vazão do cuju no M4

**O que foi rodado.** `experimentos/scripts/sonda_velocidade.py` (100 passos de aquecimento + 1.000
cronometrados, ações aleatórias). Resultado em `runs/logs/sonda_velocidade.csv`.

**O que os números mostraram.** `5_vs_5_l4_r0`: 1.664 passos/s com 1 thread e 1 ambiente, 9.056
com 4 threads e 64 ambientes, **16.377 com 10 threads e 160 ambientes**. `5_vs_5_l1_r0`: 3.109 com
1 thread e 15.370 com 10 threads. **Contaminado:** o build do Docker rodava em paralelo. O GRF real
na arena faz ~600 passos/s num processo.

## 2026-10-31 — a IA do jogo não deixa rótulo; quem é o melhor professor?

**O que motivou.** O pedido é treinar um baseline por imitação do "modelo padrão do Google". Para
clonar comportamento é preciso a ação do professor a cada passo.

**O que foi rodado.** `experimentos/scripts/sonda_ia.py`: com a ação 19 (`builtin_ai`, action_set
v2) as `sticky_actions` ficam **zeradas em 100% dos passos**. A IA não expõe o que "apertou".
`experimentos/scripts/sonda_professores.py`: 32 partidas completas por candidato, controlando os
4 jogadores de linha contra a IA 0,05 (`runs/logs/sonda_professores.csv`):

| candidato | gols pró | gols contra | saldo | V/E/D |
|---|---|---|---|---|
| IA × IA (`l0_r0`) | 0,03 | 0,00 | +0,03 | 1/31/0 |
| ação 19 (IA nos nossos 4) | 0,03 | 0,16 | −0,12 | 1/27/4 |
| `bot` do GRF (action_set full) | 0,19 | 0,53 | −0,34 | 2/20/10 |
| `bot` só com ações 0..18 | 0,09 | 1,59 | −1,50 | 1/6/25 |
| aleatório | 0,00 | 2,53 | −2,53 | 0/1/31 |
| **parado** (idle) | 0,00 | 0,00 | 0,00 | **0/32/0** |

**O que os números mostraram.** Na dificuldade 0,05 a IA **quase não faz gol, nem contra um time
parado**. Defender contra a IA é trivial e o problema é marcar. Nenhum professor do Google vence a
IA. O `bot` depende de `pressure` (ação 21), que a arena não aceita, e sem ela piora muito.

**Decisão.** Imitar a IA (o "modelo padrão") com rótulos inferidos por um modelo de dinâmica
inversa (IDM, método do VPT). Expectativa realista: no máximo empatar, e o ganho tem de vir do RL.

## 2026-10-31 — observação obs_v1 e fim de partida (modelagem do MDP)

**Decisão.** `obs_v1` = `simple115v2` (115) + `sticky_actions` (10) + `steps_left/3001` (1) +
`tanh(saldo/2)` (1) = 127 floats (`treino/features.py`). Motivos: sem as sticky a política não
sabe que direção ou sprint estão ligados (e `idle` não para o jogador). Sem o relógio, a função de
valor não prevê o fim. **Fim de partida = terminal** com o relógio no estado (MDP com tempo no
estado, Pardo et al. 2018). Em 5_vs_5 todo `done` é o relógio, e o fim conta para o placar.
`fim: bootstrap` fica como hipótese em `b1_bootstrap`.

**Verificado.** `python -m treino.testes`: `obs_np` (numpy, dict do GRF, o que roda na submissão)
== `obs_torch` (cuju em lote) **bit a bit**, inclusive para agentes da direita.

## 2026-10-31 — imitação da IA via IDM (v1, v2, v3)

**O que foi rodado.** `python -m treino.imitacao tudo`. Dados do IDM: 64 partidas com o `bot`
(pressure → correr para a bola) + trechos aleatórios, 767 mil amostras em 16 s. IDM MLP 3×512.
Rótulos da IA: 96 partidas com ação 19, 1,15 milhão de amostras em 21 s. BC MLP 256×256. A
pipeline inteira leva ~2 min na CPU.

| variante | acc IDM | chute / passe curto / passe alto | rótulos da IA | BC det × IA | BC estoc. × IA |
|---|---|---|---|---|---|
| v1: janela 4 | 83,6% | 30% / 11% / 0% | 64% "direita" | −1,33 (3/28/33) | −2,36 |
| v2: janela 8 | 83,8% | 31% / 12% / 0% | 58% "direita" | −1,81 (5/17/42) | −2,28 |
| v3: janela 8 + perda balanceada | 82,4% | 36% / 17% / 5% | 60% "parado" | **−0,91** (0/36/28) | −1,91 |

**O que os números mostraram.** O IDM acerta direções (79–95%), mas não reconhece chutes e passes.
A distribuição dos rótulos da IA muda de figura entre variantes ("direita" contra "parado"), sinal
de **mudança de distribuição**: os dados do IDM (bot + aleatório) cobrem mal o jogo da IA. Os BC
ficam abaixo da própria IA (−0,12).

**Decisão.** O BC v3 (`runs/imitacao_v3/bc.pt`) é a inicialização do baseline B. Melhorar o IDM
(8× mais dados, janela, professor scriptado) vai para a bateria `b2_imitacao`.

## 2026-10-31 — trainer PPO sobre o cuju; vazão do treino no M4

**O que foi feito.** `treino/ppo.py`: PPO-clip, GAE, política compartilhada pelos 4 jogadores,
normalização de observação dentro da rede, avaliação periódica (32 partidas, seeds fixas, det. e
estoc.), self-play com pool, âncora KL e aquecimento do crítico.
`treino/ambiente.py` **escalona** as partidas do lote antes do treino. Sem isso, as 160 partidas
começam juntas e cada rollout veria uma única fase do jogo.

**O que os números mostraram.** Vazão do treino completo (rollout + update): **~10.700 passos/s**
com 160 × 128, ~10.700 com 320 × 64, ~10.100 com 480 × 64, e limitar o torch a 4 threads não
ajudou. O rollout sozinho faz ~17.500/s, e a atualização leva ~40% do tempo.

**Decisão.** 160 ambientes × 128 passos para os baselines de CPU.

## 2026-10-31 — exportação para a arena; o probe pegou um bug

**O que foi feito.** `treino/exportar.py` gera `agent.py` em numpy puro (com `obs_np` copiada
literalmente), os pesos em `.npz`, o manifest e o `probe.pkl`.

**O que aconteceu.** O primeiro `arena.check` deu **FAIL no probe: 66/800 ações (8,2%)**. O forward
numpy batia com o torch (diferença de 3e-8). O erro estava na gravação: os tensores do cuju são
buffers reaproveitados a cada passo, e `tensor.numpy()` na CPU não copia, então as observações
gravadas mudavam sozinhas. Com `.copy()` em `raw_para_dicts`: **800/800 (100%) e PASS**, com
`act` médio de 0,12 ms (o limite é 20 ms).

**Decisão.** Toda exportação passa pelo probe e pelo `arena.check`. Este bug teria passado
silencioso sem o probe.

## 2026-10-31 — A0 (descartado): o PPO "de livro" com lote grande não sai do aleatório

**O que foi rodado.** O primeiro baseline A (`runs/cpu_A0_ppo_zero_mb4`, log
`runs/logs/cpu_A0_ppo_zero_mb4.log`): PPO do zero com 160 × 128 = 20.480 passos por update
(81.920 amostras com 4 agentes), **4 minibatches**, 4 épocas, lr 3e-4. Interrompido em **6,9M
passos (14,6 min cronometrados)**.

**O que os números mostraram.** Saldo contra a IA (32 partidas) de −2,66 em 1M, −1,25 em 2M e
depois **parado entre −1,0 e −1,6** até 6,6M, sem fazer gol. A entropia ficou em ~2,6 (o máximo,
uniforme, é 2,94), o **KL por update em ~0,001 e o clipfrac em ~0,3%**, quando um PPO saudável roda
com KL ~0,01 e clipfrac ~10%. A política quase não muda a cada update. Causa: com 4 minibatches
de 20 mil amostras são só 16 passos de gradiente para 82 mil amostras, ~10× menos passos por
amostra que o PPO do paper do GRF (8.192 amostras, 8 minibatches, 2 épocas).

**Calibração** (`runs/fumaca/calib_*`, 20–40 updates cada, lr constante):

| minibatches | lr | KL por update | clipfrac | passos/s |
|---|---|---|---|---|
| 4 (A0) | 3e-4 | 0,001 | 0,3% | ~10.000 |
| 32 | 3e-4 | 0,004 | 4% | ~8.300 |
| 64 | 3e-4 | 0,006 | 6–9% | 8.100 |
| 32 | 6e-4 | 0,007 | 8–12% | 7.600 |
| 64 | 6e-4 | 0,009 | 10–15% | 7.200 |

**Decisão.** A e B relançados com **64 minibatches e lr 5e-4 → 5e-5**, 25M passos cada (antes 30M,
para caber no tempo). A config de GPU (`gpu_base.yml`) tinha o mesmo defeito, pior: 8 minibatches
de 131 mil amostras. Passou para 64. **Este é o primeiro dado para "por que não um PPO padrão?":**
o PPO com os valores de costume, aplicado a um lote 10–100× maior que o usual (o que o cuju
permite), mal atualiza a política.

## 2026-10-31 — o Mac dorme no meio do treino

**O que aconteceu.** O run A avançou só 25 updates entre 19:16 e 19:32, embora o cronômetro interno
desse ~4 s por update. `pmset -g log`: **"Entering Sleep state due to 'Idle Sleep'" às 18:33:26
(DarkWake 18:48, FullWake 18:53) e às 19:16:32 (até 19:31)**. Isso explica os ~15 min que faltavam
no A0. Com 15 min sem teclado ou mouse o macOS dorme mesmo com a CPU a 100%, e o processo congela.

**Decisão.** `caffeinate -is -w <pid do script>` a partir de 19:33, e o `baseline_cpu.sh` passou a
chamar o `caffeinate` sozinho. Para o relatório vale o **tempo cronometrado** (`perf_counter`, que
para durante o sono e portanto mede só computação) mais o tempo de avaliação. O tempo de relógio
do A inclui ~15 min de sono e não serve como medida.

## 2026-10-31 — baselines de CPU (A: PPO do zero; B: PPO a partir do BC)

**O que foi rodado.** `bash experimentos/scripts/baseline_cpu.sh`, **um de cada vez** (A
recomeçou às ~19:10). Configs `configs/cuju/ppo_base.yml` e `configs/cuju/ppo_bc.yml`: 25M passos
de ambiente cada (100M amostras de agente), 160 × 128, 64 minibatches, 4 épocas, γ = 0,993,
λ = 0,95, lr 5e-4 → 5e-5, entropia 0,005. B parte do BC v3, aquece o crítico por 10 updates e
usa KL(π_BC‖π) com β = 0,2 decaindo a zero em 10M passos. Sem nada pesado em paralelo.

**Resultado A (PPO do zero).** `runs/cpu_A_ppo_zero`. 25,0M passos em **58,7 min de computação**
(média de 7.092 passos/s: ~10 mil no começo e ~6,5 mil no fim, o M4 perde vazão aquecido), mais
7,6 min de avaliação (25 avaliações de 2 × 32 partidas) e 28 s de escalonamento. Relógio: 90 min,
dos quais ~22 min de sono do Mac. Saldo contra a IA (det./estoc.): −1,84 em 1M; −0,91 em 3M;
**estaciona entre −0,5 e −1,2 de ~5M a 25M**; melhor −0,28 em 19,5M; final −0,50 (0,56 marcados,
1,06 sofridos; 4V 14E 14D em 32). A entropia foi de 2,94 a ~2,0. **Ele aprende a marcar (0,3–0,7
gols por partida, enquanto o A0 nunca marcou), mas entrega a bola e sofre 1–1,8 gols** de uma IA
que não marca nem num time parado.
Marcos (`experimentos/scripts/tempo_estimado.py`): saldo ≥ −1 em 3,1M passos (8 min no M4);
≥ −0,5 em 13,3M (29 min). **Não chegou a 0 em 25M passos.**

**Decisão.** Nova hipótese `b1_defesa` (gol sofrido com peso 2 + custo de perder a bola). O B vai
dizer se começar da imitação da IA, que defende bem, ajuda.

**Resultado B (BC da IA + PPO).** `runs/cpu_B_ppo_bc`. 25,0M passos em **56,5 min de computação**
(7.366 passos/s), mais 6,9 min de avaliação. Relógio: 64 min, sem sono. Começa defensivo (sofre 0,69
em 1M), mas sem marcar. A entropia inicial é 0,54, porque a política do BC é muito concentrada. Saldo
det. −0,09 em 5M, **+0,19 em 10M** (quando a âncora KL chega a zero), +0,59 em 16M, **melhor +1,00 em
23,6M** (2,50 a 1,50; 20V 9E 3D) e final +0,09 det. / +0,53 estoc. A entropia subiu para ~2,0 depois
que a âncora acabou. Marcos: saldo ≥ 0 em 10,2M passos (26 min no M4) e ≥ +0,5 em 16,4M (39 min).

**Decisão.** A imitação da IA (mesmo com rótulos ruins) + PPO bate o PPO do zero com o mesmo
orçamento: +1,00 contra −0,28 no melhor ponto. A inicialização importa.

## 2026-10-31 — arena (GRF real) e torneio: o template scripted ganha de todos

**O que foi rodado.** `bash baterias/avaliar_arena.sh cpu runs/cpu_A_ppo_zero/melhor.pt
runs/cpu_B_ppo_bc/melhor.pt runs/imitacao_v3/bc.pt` (relatórios em `relatorio/arena/cpu/`). Os três
passam no `arena.check` (probe 800/800, `act` ~0,1 ms). Contra o `builtin` no GRF real, 10
partidas cada: **A 0V 7E 3D (1–5); B 4V 3E 3D (23–21); BC da IA 0V 6E 4D (0–4)**. Torneio todos
contra todos, 6 partidas por par, Bradley–Terry com IC 95%:

| # | time | rating [IC] | V/E/D | saldo |
|---|---|---|---|---|
| 1 | template scripted | 1416 [1304, 1613] | 28/1/1 | +141 |
| 2 | builtin | 1060 [976, 1148] | 13/10/7 | +6 |
| 3 | B | 1023 [951, 1107] | 10/13/7 | +4 |
| 4 | BC da IA | 915 [855, 965] | 3/18/9 | −45 |
| 5 | A | 891 [823, 974] | 4/14/12 | −32 |
| 6 | random | 696 [588, 756] | 0/8/22 | −74 |

**O que os números mostraram.** A ordem do cuju se mantém no GRF real (o treino transfere). O agente
scriptado de 10 linhas (1 jogador: correr para a bola, conduzir, chutar perto) vence o B por 2,67 e o
A por 5,17 gols por partida. No cuju, em 64 partidas contra a IA, ele faz **+2,73** (3,81 a 1,08; 59V
2E 3D) com 1 jogador e +0,78 com 4 (enxame). Contra ele, no cuju, A faz −6,31 e B −3,72.

**Decisão.** O template é o adversário de referência. Implementei (1) o template como adversário de
treino (`frac_template`, lote `5_vs_5_l4_r1`, ações vetorizadas, 7,5 gols por partida contra um time
parado) e (2) a avaliação periódica contra ele no `ppo.py` (`avaliar_template`). Hipóteses
`b3_template30` e `b3_liga`. A submissão mais forte que temos hoje é o próprio `my_team/` (o template).

## 2026-10-31 — professor scriptado e a observação egocêntrica (obs_v2)

**O que foi rodado.** `python -m treino.imitacao template` (BC do template, coleta com ruído DART
eps = 0,2, 64 partidas, 8 épocas):

| variante | acerto do BC | det. × IA | estoc. × IA |
|---|---|---|---|
| 4 jogadores, obs_v1 | 90,1% | −1,70 | −1,42 |
| 1 jogador, obs_v1 | 85,3% | −0,98 | −0,95 |
| **1 jogador, obs_v2** | **93,0%** | −0,59 | **0,00** |
| (o próprio template, 1 jogador) | — | +2,73 | — |

**O que os números mostraram.** Uma regra trivial (direção para a bola ou para o gol, chutar perto)
não é aprendida direito com a obs_v1. A posição do *meu* jogador não é uma feature: a MLP precisa
multiplicar o one-hot do ativo pelas 5 posições. Com 14 features egocêntricas (`obs_v2`: minha
posição e velocidade, bola e gol relativos, posse, adversário mais próximo) o acerto sobe 8 pontos e
o saldo estocástico vai de −0,95 a 0,00. Ainda falta muito para os +2,73 do professor: erro composto
e o chute, que é raro.

**Decisão.** `obs_versao: 2` implementada em todo o caminho (features numpy e torch testadas bit a bit,
ambiente, PPO, avaliação, exportação). Hipóteses `b1_obs_v2` e `b2_tpl_bc1_v2` / `b2_tpl_ppo1_v2`.

## 2026-10-31 — modelo de mundo: o MPC com modelo aprendido destrói a política; com o simulador, melhora

**O que foi rodado.** `python -m treino.mundo tudo --politica runs/cpu_B_ppo_bc/melhor.pt` (384 mil
transições de 128 partidas da política B com 10% de ações aleatórias; MLP 3×512; 15 épocas; ~90 s no
total) e `python -m treino.mundo oraculo` (MPC com o próprio cuju como modelo, via
`get_state`/`set_state`). Todos os MPC jogam as mesmas 32 partidas (seed 4242).

Erro em malha aberta (posição da bola, unidades do campo): modelo × velocidade constante = 0,008 ×
0,004 (h=1), 0,041 × 0,044 (h=5), 0,106 × 0,167 (h=16), 0,261 × 0,606 (h=50). Em jogo corrido, num
passo, o modelo erra **4–18× mais que a física ingênua** (mediana 0,00107 × 0,00025 nos jogadores). As
reposições (2,4% das transições, saltos de até 1 unidade) dominam a MSE. O acerto de quem tem a bola
cai de 96% (h=1) para 73% (h=16) e 56% (h=50). A versão **residual** (prevê a correção à física, MSE
só em jogo corrido) melhora o passo único 2,6–3×, mas não o MPC.

| planejador (32 partidas × IA) | saldo | gols | V/E/D | decisões trocadas |
|---|---|---|---|---|
| política pura (B) | +0,56 | 2,25–1,69 | 21/8/3 | — |
| MPC modelo aprendido H=4 / 8 | −1,62 / −1,62 | 0,00–1,62 | 0/8/24 | 87% / 88% |
| MPC modelo residual H=4 / 8 / 16 | −1,44 / −2,09 / −1,56 | ~0–1,5–2,1 | ~0/5/27 | ~89% |
| MPC residual + margem 0,05, H=8 / 16 | −0,59 / −1,19 | 0,72–1,31 / 0,50–1,69 | 4/13/15 / 2/8/22 | **0,9% / 1,5%** |
| **MPC oráculo** H=4 | −1,59 | 0,03–1,63 | 0/5/27 | 36% |
| **MPC oráculo** H=8 | −0,28 | 1,09–1,38 | 11/7/14 | 17% |
| **MPC oráculo** H=16 | **+1,06** | **2,47–1,41** | **23/8/1** | 15% |

**O que os números mostraram.** (1) **Com um modelo perfeito e horizonte de 1,6 s, planejar melhora o
agente** (+1,06 × +0,56): a ideia funciona. (2) Com horizonte curto, até o oráculo piora, porque o
crítico do PPO não julga bem consequências de 0,4 s. **O valor é o elo fraco em horizonte curto.**
(3) O modelo aprendido engana o planejador: mesmo trocando só 0,9% das decisões (margem), o saldo cai
de +0,56 para −0,59. As poucas trocas "confiantes" são justamente os lances em que o modelo mais erra
(maldição do otimizador). O custo foi 0,7–2,9 ms por decisão com o modelo aprendido (cabe nos 20 ms
da arena) e 22–37 ms com o oráculo (não cabe, e a arena não tem o cuju).

**Decisão.** Bateria `b4` reorientada: oráculo com 64 partidas e margem, e modelo aprendido com margem.
Próximo passo de maior valor, ainda sem código: **destilar as escolhas do MPC-oráculo (H=16) na
política** (iteração de especialista, estilo AlphaZero). Isso leva o ganho do planejamento para uma
rede barata e dispensa o modelo aprendido. Para o modelo aprendido: ensemble com incerteza (não trocar
onde ele não sabe), treino com perda em vários passos, dados com mais diversidade de ação (chutes e
passes) e modelo por entidades.

## 2026-10-31 — GRF original × cuju nesta máquina (medição limpa)

`experimentos/scripts/sonda_grf.py` (Docker, GRF real, 1 processo): **568 passos/s com 4 agentes**,
586 com 1. `sonda_velocidade.py` com a máquina parada: cuju **3.687 passos/s em 1 thread (6,5×)** e
**19.865 com 10 threads e 160 partidas**. O treino PPO completo rende ~7.100–7.400 passos/s (a
atualização da rede consome ~45%).

## 2026-11-01 — repositório organizado para o grupo e para as 4090

**O que motivou.** O repositório vai ser lido pelos outros 3 membros da equipe antes de mandarmos as
baterias para as 4090, e o código vai chegar às máquinas por `git clone`.

**O que foi feito.**
- **Material de outras atividades da disciplina apagado** (scripts de figuras, config, módulos e
  resultados que não eram deste projeto).
- **`README.md` reescrito** como porta de entrada do grupo: estado atual, instalação dos dois
  ambientes (treino com o cuju, arena com o Docker), comandos e regras do grupo.
- **`requirements-treino.txt`** com versões fixas (cuju 0.1.0, torch 2.15.0, numpy 2.5.4, pyyaml
  6.0.3, wandb 0.31.0). O `remoto/setup.sh` usa esse arquivo.
- **`meta.json` em todo run** (`treino/meta.py`): commit do git, mudanças não commitadas, máquina,
  GPU, versões e comando. O commit também vai para a config do W&B.
- **Projeto do W&B público** (`fredrelvas-ceia/gfootball-projeto`, acesso `USER_READ`, criado pela API).
  Conferido com uma consulta anônima à API GraphQL, que devolve o projeto, enquanto um projeto
  privado da mesma entity devolve `null`.
- **Fluxo das 4090 decidido:** código por git, bateria num `tmux` na própria máquina, resultados de
  volta por `rsync`, operação a partir do Mac por `ssh`. Motivo: o Mac dorme e derruba processos
  presos à sessão, e cada run fica ligado a um commit (`remoto/README.md`).
- `CLAUDE.md` atualizado: o Claude escreve o código direto; equipe de 4 com nomes em aberto.

**Verificado.** `python -m treino.testes` (features v1 e v2 bit a bit, reconstrução da obs), imports
de todos os módulos, dry-run das 7 baterias (61 runs + 5 do teste local), `bash -n` dos scripts,
`docker compose config`. O caminho do W&B no `ppo.py` foi testado em modo offline.

**Próximo.** Primeiro commit e push (Fred).

## 2026-11-01 — o v0 jogando "de verdade": vídeos, mais partidas e um impasse

**O que foi rodado.** O modelo B (`runs/cpu_B_ppo_bc/melhor.pt`) exportado como `teams/v0` (time
`anticuju-v0`, probe 800/800). Na arena (GRF original), sem vídeo: 20 partidas contra a IA
(`relatorio/arena/v0/v0_x_ia_20.txt`) e 10 contra o template (`v0_x_template_10.txt`). Com vídeo
(`bash experimentos/scripts/video_partida.sh`): 1 partida contra cada um, mp4 em `relatorio/video/`
(locais, fora do git; em 02/11 o 3–6 contra o template foi para o Google Drive, com link no README) e folhas de contato `folha.png` (12 quadros, um a cada 25 s de vídeo).

**O que os números mostraram.**
- Contra a IA: **7V 4E 9D (34–38)** nas 20 novas; somando as 10 de 31/10, **11V 7E 12D em 30
  (57–59), saldo −0,07 por partida** — empate técnico com a IA no motor real, em jogos abertos (~2 gols
  de cada lado). No cuju o mesmo checkpoint marcou +1,00 em 32 partidas: era o MELHOR de 25
  avaliações, e escolher o máximo de avaliações ruidosas infla o número (viés de seleção). A medida
  honesta do v0 é a da arena.
- Contra o template: **0V 0E 10D (34–75), −4,1 por partida.**
- Vídeos: 0–1 contra a IA e 3–6 contra o template.
- **Impasse visto no vídeo contra a IA:** de 18:01 a 36:01 do relógio de jogo a cena é idêntica — um
  jogador com a bola na entrada da nossa área, um nosso parado ao lado, ninguém se mexe. Medido no
  cuju (32 partidas, v0 × IA): a bola fica **imóvel com o adversário em 13,4% de todos os passos**
  (com a gente, 0,3%); em 7 de 32 partidas há trechos ≥ 30 s seguidos, o maior de 2.258 passos
  (3,8 min). A IA a 0,05 não chuta e o nosso agente não disputa a bola: para o PPO o impasse é
  "seguro" (não custa gol), mas desperdiça tempo de ataque.

**Decisão.** O motivo observado foi anotado na hipótese `b1_shaping` (recompensa de posse). Script
de vídeo criado (o `xvfb-run` trava dentro do contêiner; o script sobe o Xvfb à mão) e a imagem da
arena ganhou `moviepy` (o `imageio` do `--video`, como na imagem oficial) e `xvfb`. Depois os dados de acesso às 4090 e `remoto/setup.sh`.

## 2026-11-01 — repositório autocontido: imagem própria da arena

**O que motivou.** O repositório tem de ser só deste projeto, sem depender de outros repositórios
nem citar outras atividades da disciplina. A arena era montada a partir de um checkout externo do
framework da disciplina, ao lado desta pasta.

**O que foi feito.**
- **`docker/Dockerfile.arena`** (serviço `arena` no `docker-compose.yml`, imagem
  `anticuju-arena:latest`, 2,8 GB): GRF compilado no commit `3d9e754` (o mesmo do cuju), a pasta
  `arena/` do repositório oficial do professor **fixada no commit `6729aa1`** (o código que a
  correção roda; a origem fica gravada em `/opt/arena/ORIGEM`) e numpy 2.2.6, torch 2.9.1 CPU e
  pyyaml 6.0.3, as versões que a imagem oficial oferece aos agentes. O `.dockerignore` deixa só
  `docker/` no contexto do build.
- `referencia/` reduzida aos 4 documentos do futebol (enunciado, ambiente, arena, regras), com a
  origem oficial no cabeçalho e um `LEIAME.md`.
- `CLAUDE.md` reescrito sem referências externas; `.env.example` do projeto; o `treino.ppo` passou a
  ler o `.env` (antes só o lançador lia), com o `.env` valendo sobre o shell.

**Verificado.** Build em 1 min 29 s (camadas de sistema já em cache). `arena.check` dá **PASS** com a
imagem nova para o `my_team/` (template), para o B (`teams/cpu_cpu_B_ppo_bc`, probe 800/800) e para
o BC do template com `obs_v2` (probe 200/200). Com `WANDB_PROJECT=projeto-errado` exportado no shell,
o `ppo.py` usou o projeto do `.env`.

**Depois, no mesmo dia.** `referencia/` passou para o `.gitignore`: as cópias ficam só locais, e os
arquivos versionados (README, CLAUDE.md) apontam para os documentos oficiais do professor no mesmo
commit da arena. A imagem antiga da arena foi apagada do Docker. Motivo de tudo isto, nas palavras
do Fred: organizar o trabalho final como uma entrega própria, separada das atividades menores do
semestre — não ignorar o repositório delas.

**Próximo.** Primeiro commit e push (Fred).

## 2026-11-01 — registro completo, especialistas (b5) e o ciclo de gerações

**O que motivou.** Três pedidos do Fred: (1) tudo o que as baterias testam tem de ficar registrado,
para saber o que foi tentado e repetir ou descartar com base nos gráficos; (2) a ideia de treinar um
time defensivo e um ofensivo e usá-los como adversários; (3) o self-play que "vai sempre melhorando"
a partir do melhor resultado das baterias.

**O que foi feito.**
- **Registro.** O lançador grava `hipotese.json` em cada run (bateria, hipótese, mudanças, YAML,
  hora). `bateria` e `hipotese` também vão para o `meta.json` e para o W&B (runs agrupados por
  bateria, hipótese nas notas). A avaliação periódica passou a medir **comportamento**: posse, bola
  parada com cada time, maior impasse, território, chutes e passes de quem está com a bola. O
  `resumir` mostra hipótese e comportamento no **fim** do run (o "melhor" tem viés de seleção) e, com
  `--diario`, escreve um rascunho de entrada aqui.
- **Adversários de outros runs** no `ppo.py`: `pool_fixos` (redes fixas, inclusive com outra versão
  de observação), `pool_p_fixos`, `avaliar_contra` e `criterio_melhor` (ia/template/soma).
- **`baterias/b5_estilos.yml`:** defensor (gol sofrido ×3, gol marcado 0,2, posse +, perder a bola −),
  atacante (só gols, sofrer não custa, checkpoints ×2, avanço), uma rodada de coevolução, o principal
  (pool com os 4 + snapshots, 20% template, 30% IA) e um controle sem especialistas.
- **`baterias/geracoes.py` + `geracoes.yml`:** ciclo treinar → portão → promover → repetir. O portão
  roda no cuju: confronto dos dois lados contra o campeão atual (IC 95% tem de ficar acima de zero)
  e contra cada campeão anterior (saldo ≥ 0), e não pode piorar mais que 0,25 contra o template nem
  contra a IA. Usa o `final.pt` dos candidatos. Gera `estado.json` (retomável), `historico.csv`,
  `RELATORIO.md` e, com `--diario`, uma entrada por geração.

**Verificado (no Mac, em miniatura).**
- PPO com pool fixo misturando uma rede `obs_v1` e uma `obs_v2`: o adversário trocou a cada update
  entre os dois fixos e os snapshots próprios.
- `b5` inteira pelo lançador: especialistas → coevolução → principal e controle, com as dependências
  e os caminhos entre runs.
- Gerações: caminho de promoção (2 gerações, o pool da 2ª com os campeões g000 e g001), caminho de
  reprovação com o portão de verdade (motivos registrados) e retomada.

**Incidente.** No 1º teste da b5 em miniatura esqueci de trocar `device`/`wandb` da `gpu_base`. Três
runs falharam e chegaram a ser criados no projeto público do W&B; foram apagados pela API e o
projeto voltou a ficar vazio.

`runs/campeao.pt` no Mac = v0 (provisório, para os testes).

## 2026-11-01 — repositório privado; posse, disputa e o "jogo físico" medidos

**Repositório.** `github.com/FredRelvas/anticuju` passou a **privado** (ainda vazio). O Fred vai
convidar os membros como colaboradores. Na máquina remota, o clone precisa de credencial (deploy
key só de leitura recomendada, ver `remoto/README.md`). O projeto do W&B continua público, e o link
foi para o topo do README.

**Métricas novas na avaliação** (`treino/avaliacao.py`), além da posse de cada time:
- **bola sem dono** dividida em *em voo* (> 0,5 m de altura ou > 8 m/s), *disputada* (no chão, com um
  jogador de cada time a < 2 m) e *solta*;
- **disputa física**: um de cada time a < 2 m da bola, com ou sem dono;
- **pressão** sobre a posse de cada lado;
- **trocas de posse** por partida e **duração média** das posses de cada time.

Conferido: posse nossa + deles + sem dono = 1, e em voo + disputada + solta = sem dono.

**v0 (`runs/campeao.pt`), 32 partidas no cuju contra cada adversário:**

| | x IA | x template |
|---|---|---|
| posse nossa / deles / sem dono | 25% / 48% / 27% | 26% / 48% / 26% |
| sem dono: em voo / disputada / solta | 20% / 0,4% / 6,5% | 16% / 1,1% / 9,0% |
| disputa física | 5,5% | 13,8% |
| nossa posse sob pressão / a deles sob pressão | 14,5% / **2,9%** | **37,6%** / 6,3% |
| trocas de posse por partida | 17 | 34 |
| duração média da posse: nossa / deles | 11 s / **22 s** | 6,6 s / 10,7 s |
| chutes / passes por partida (de quem está com a bola) | 21 / 0,1 | 37 / 1,3 |

**O que isso mostra.** Contra a IA quase não há jogo físico (disputa em 5,5% do tempo), e o v0
**não pressiona**: quando a IA tem a bola, em só 2,9% do tempo há um jogador nosso a menos de 2 m
dela. Por isso as posses dela duram 22 s em média e aparece o impasse do vídeo. Contra o template o
jogo é bem mais disputado (13,8%, 34 trocas de posse por partida) e é o v0 que sofre pressão (37,6%
da nossa posse). O v0 chuta muito e quase não passa: é um time de chutador solitário. (O saldo deste
teste, +1,00 contra a IA, usa as mesmas seeds da avaliação que escolheu o checkpoint, então tem viés
de seleção; a medida honesta é a da arena, −0,07.)

## 2026-11-01 — portabilidade: rodar fora das 4090 (Windows, RTX 50)

**O que motivou.** Um amigo do Fred com uma RTX da série 50 no Windows talvez rode baterias. O
modelo exato ainda não foi confirmado (02/11); o roteiro vale para qualquer RTX 50, porque todas são
sm_120 e só a memória muda.

**O que foi verificado e feito.**
- **4090 + Ubuntu:** o wheel do cuju traz kernels para sm_89, e o `remoto/setup.sh` vale como está.
- **RTX 50 (sm_120):** o wheel do cuju 0.1.0 só traz kernels de 7.5/8.0/8.6/8.9 (sem PTX) e falha com
  "no kernel image". O cuju precisa ser compilado do código-fonte com CUDA ≥ 12.8 e passar no
  `cuju.check --long` e no `pytest`. O torch tem de ser uma build CUDA ≥ 12.8.
- **Windows:** o torch do PyPI é só CPU (instalar a build CUDA do pytorch.org antes), os scripts `.sh`
  não rodam, e no WDDM a memória a mais da GPU transborda para a RAM (~10× mais lento). Recomendado o WSL2.
- **Bug de portabilidade corrigido:** 44 `open()` de texto do nosso código não fixavam a codificação.
  No Windows o padrão é cp1252, e os YAML/JSON/diário com acentos sairiam embaralhados ou quebrariam.
  Agora todos usam `encoding="utf-8"`, e o lançador força `PYTHONUTF8=1` nos runs. Testes, lançador,
  `resumir`, exportação (probe 800/800) e ciclo de gerações verificados de novo depois da mudança.
- Roteiro em `remoto/README.md`, seção "Outras máquinas". A chave do W&B não sai do grupo: o amigo
  roda com `WANDB_MODE=offline` e manda a pasta do run.

## 2026-11-02 — revisão para o primeiro commit

**O que motivou.** Revisão de tudo o que vai para o GitHub antes de convidar o grupo.

**O que foi verificado.** 84 arquivos (4,4 MB) copiados sozinhos para uma pasta limpa: `treino.testes`
passa, a sintaxe de todos os `.py`/`.sh`/`.yml` está ok e o `--dry-run` das 7 baterias monta todos os
comandos. Nenhuma chave, caminho local ou e-mail nos arquivos. `arena.check my_team`: **PASS** (7–0
contra `random`, 5–3 contra a IA, `act` médio 0,01 ms).

**O que mudou.**
- **Dados da preparação: só o mínimo vai para o git** (`relatorio/dados/preparacao/`, 0,8 MB, 3
  arquivos): o `v0.pt`, porque o enunciado pede o agente final contra as versões anteriores, e o
  `avaliacao.csv` do A e do B, as curvas de "PPO do zero × imitação + PPO" para redesenhar a figura no
  relatório final. Primeiro copiei tudo (CSVs, resumos e logs de todos os runs, 47 arquivos, 1,8 MB),
  mas o Fred pediu para não inflar o repositório: o resto já está aqui no diário em forma de números, e
  os runs completos continuam no `runs/` do Mac. Regra que ficou: tentativa se registra no diário;
  arquivo só entra em `relatorio/dados/` se sustentar uma figura ou tabela do relatório que o diário não
  substitui.
- **Vídeo:** o do v0 perdendo de 3–6 para o template, que ilustra até onde chegamos, foi para o
  Google Drive do Fred (8 MB a menos no git), com miniatura clicável no fim do README. As folhas de
  contato e o vídeo contra a IA ficam locais.
- **Mais 12 arquivos fora do git** (continuam no Mac): os `check_*` da arena (só dizem PASS e probe
  800/800, já anotados aqui), o `entrants.json`/`excluded.json` do torneio, o `relatorio/tempo_estimado.json`
  (os marcos já estão neste diário) e 2 figuras que o relatório da preparação não usa. O `.gitignore`
  passou a ignorar `check_*`, `entrants.json` e `excluded.json` em `relatorio/arena/`, e o
  `figuras_preparacao.py` deixou de gerar as 2 figuras.
- **`CLAUDE.md` para quem estiver operando**: qualquer um dos 4 pode usar o Claude Code no repositório,
  e as regras de trabalho (git só quando a pessoa pedir, commits sem co-autoria) valem para todos.
- **Este diário ganhou o índice "Em uma tela"**: o Fred notou que, do jeito que estava, ninguém do
  grupo ia ler. Os rascunhos automáticos (`baterias.resumir --diario`, `baterias.geracoes --diario`)
  passaram a ser curtos, com a tabela completa em `relatorio/dados/<bateria>/`, e acrescentam a linha
  do índice sozinhos.
- O amigo com placa da série 50: o roteiro de `remoto/README.md` vale para qualquer RTX 50 (todas
  sm_120); só muda a memória.
- **Fluxo para um colaborador com outra GPU** (o amigo do Fred, RTX 5070 Ti de 16 GB, Windows com
  WSL2). Ele vai entrar no repositório para rodar baterias, e a ideia é que só precise rodar comandos:
  - o `remoto/setup.sh` detecta a capacidade da placa e, fora do wheel (sm_120), confere o nvcc ≥ 12.8,
    compila o cuju `v0.1.0` para ela e roda o `cuju.check --long` e o pytest do cuju;
  - sem chave do W&B na máquina, o `treino.ppo` grava offline dentro do run (`wandb.init(dir=pasta)`;
    testado num clone sem chave: `runs/<b>/<run>/wandb/offline-run-*`);
  - `baterias.empacotar` gera um `.tar.gz` sem checkpoints periódicos nem `retomada.pt` (nem links);
    `baterias.receber` extrai em `runs/` sem sobrescrever run terminado e sobe as curvas com
    `wandb sync`. Testado ida e volta (o `wandb sync` não foi testado, para não criar runs no projeto
    público);
  - `baterias.lancar --set chave=valor` vale para todos os runs de PPO (ex.: `n_envs=2048`) e fica no
    `hipotese.json`.

  **Não testado:** o caminho da compilação do cuju numa RTX 50 (não há uma aqui). A primeira execução
  do `setup.sh` na máquina dele é o teste.

## 2026-11-02 — ideia: jogadores especializados (`b6_jogadores`)

**O que motivou.** Pergunta do Fred: os jogadores atuam como time, ou cada um "joga o seu jogo"? Hoje
os 4 usam a **mesma rede** (IPPO com parâmetros compartilhados). Cada um vê o campo inteiro (posições e
velocidades dos 10 jogadores, bola, posse) e sabe quem é (one-hot do ativo). Todos recebem a mesma
recompensa do time. Não veem o que os companheiros vão fazer, e a `obs_v2` não dá os companheiros
relativos a mim. A coordenação tem de surgir sozinha, e os dados dizem que ainda não surgiu: o v0 dá
0,1 passe por partida, e o template com 4 jogadores vira enxame (+0,78 contra +2,73 com 1).

**Decisão.** Bateria futura `b6_jogadores`, contraparte da `b5`. A `b5` especializa o time inteiro;
a `b6` especializa os jogadores dentro do time. Braços: rede compartilhada, papel como entrada,
cabeça por jogador e uma rede por jogador (copiada do campeão). Junto, a hipótese `obs_v3`
(companheiros relativos). Na mesma conversa, o Fred perguntou se uma rede "zagueira" permitiria
montar 3 zagueiros + 1 atacante. Só se o treino sortear a formação; uma rede treinada só em 2+2
estaria fora da distribuição. Daí o braço `b6_papel_sorteado` e a avaliação de cada modelo em 1+3,
2+2 e 3+1. O plano e o código que falta estão em `baterias/README.md`. Não entra antes
de existir um campeão.

## 2026-11-02 — métricas de jogo de time (enxame, papéis, passes)

**O que motivou.** A `b6_jogadores` precisa saber se os jogadores assumem papéis e se o time corre em
enxame. Medir isso já na `b1`/`b2` dá a referência desde o primeiro run.

**O que foi feito.** Em `treino/avaliacao.py`, só com jogadores de linha:
- `nossos_perto_bola` e `deles_perto_bola`: quantos estão a menos de 10 m da bola;
- `enxame`: fração do tempo com 3 ou mais dos nossos a menos de 10 m da bola;
- `dist_companheiros_m` e `dist_adversarios_m`: distância média entre companheiros;
- `x_j1`…`x_j4`: posição média de cada jogador, de −1 a +1;
- `amplitude_papeis`: a maior menos a menor;
- `passes_tentados`: passes que saíram do pé;
- `passes_certos`: fração dos passes que chegou a um companheiro.

As métricas vão para o CSV, o W&B, o console e o `resumir`. O cenário já define papéis:
`left_team_roles` dá j1 meia direita, j2 centroavante, j3 lateral esquerdo e j4 zagueiro. O CSV de um
run retomado mantém o cabeçalho original, para não desalinhar quando entram métricas novas.

**Verificado.**
- Política fixa "passa sempre": 26 passes saem do pé por partida e 50% chegam a um companheiro.
- Política "parado": 0 passes, e as posições médias são as da saída de bola (0; 0; −0,10; −0,10).
- Treino curto na CPU: as colunas novas aparecem no CSV e no `resumir`.

**O que os números mostraram no v0** (`relatorio/dados/preparacao/v0.pt`, 32 partidas no cuju):

| | x IA | x template |
|---|---|---|
| enxame | 5,8% | 5,2% |
| dos nossos / deles a < 10 m da bola | 0,78 / 1,36 | 0,84 / 1,55 |
| distância entre companheiros: nós / eles | 27 m / 22 m | 22 m / 21 m |
| x médio j1 / j2 / j3 / j4 | +0,21 / +0,06 / +0,17 / +0,14 | +0,19 / +0,12 / +0,02 / −0,03 |
| amplitude dos papéis | 0,15 | 0,21 |
| território (bola) | −0,11 | −0,03 |
| passes que saem do pé / certos | 0,03 / — | 0,31 / 70% |

O problema do v0 **não é enxame**, é o oposto: o time fica longe da jogada. Contra a IA, os 4 jogadores
ficam em média no campo de ataque (x entre +0,06 e +0,21), inclusive o zagueiro, enquanto a bola passa
a maior parte do tempo no nosso campo (−0,11). Por isso só 0,78 dos nossos estão perto da bola, contra
1,36 da IA, e por isso o v0 não pressiona (2,9% da posse dela, DIARIO 01/11). Os 4 jogam praticamente na
mesma faixa (amplitude 0,15, uns 8 m) e quase não passam (1 passe em 32 partidas).

**Decisão.** É uma hipótese concreta para a `b1` e a `b6`: um time sem recuo nem papel definido. A
métrica entra em todos os runs a partir da `b0`.

## 2026-11-02 — Setup na RTX 5070 Ti (colaborador, duas GPUs)

**O que foi rodado.** `bash remoto/setup.sh` no PC de um colaborador: duas RTX 5070 Ti de 16 GB
(sm_120), Windows com WSL2 (Ubuntu 24.04), driver 610.88, commit `13e1265`. Rodou na GPU 1 (a 0 tem o
monitor). O cuju 0.1.0 foi compilado do código-fonte com o CUDA toolkit 12.8.2; o torch é o 2.15.0+cu132
do PyPI, que já traz sm_120. É a primeira vez que o caminho de compilação roda numa RTX 50.

**O que os números mostraram.**
- `cuju.check --long`: 29 de 29. pytest do cuju: 326 passaram, 12 pulados e 1 falhou, o teste de CUDA
  graph com o inductor. Ele passou isolado depois de instalar o `python3.12-dev` (o Triton compila
  contra o `Python.h`). O nosso treino não usa `torch.compile`. `treino.testes`: ok.
- Vazão crua em `5_vs_5_l4_r0`, em passos de ambiente por segundo:

| ambientes | 5070 Ti | 4090 (medida do autor do cuju) |
|---|---|---|
| 1.024 | 7.875 | 9.900 |
| 2.048 | 12.081 | — |
| 4.096 | 15.140 | 22.700 |

Com 4.096 ambientes, a 5070 Ti faz 67% da 4090. Não há sinal de memória transbordando para a RAM,
que deixaria tudo ~10× mais lento. A memória ocupada não foi medida, porque o `nvidia-smi` do setup
rodava depois de a sonda terminar.

**Problemas do setup numa máquina limpa, corrigidos.**
- Sem o `gymnasium` (extra `spaces` do cuju), o pytest do cuju parava na coleta e o setup saía com
  erro. Agora o pytest roda com `uv run --with pytest --with gymnasium`, por cima do venv e sem
  instalar nada nele.
- O `python3.12-dev` entrou no `apt` do roteiro, e o setup confere o `Python.h` antes de compilar.

**Mudanças para uma máquina com duas GPUs.**
- O `baterias.lancar` fixa `CUDA_DEVICE_ORDER=PCI_BUS_ID`: `--gpus 1` é a GPU 1 do `nvidia-smi`. Com
  duas placas iguais, a ordem padrão do CUDA não é garantida.
- `--rotulo`: a `b0_infra` depende da máquina, então vai para `runs/b0_infra_<placa>/`. A das 4090 não
  sobrescreve a desta.
- A sonda e o `treino.ppo` medem a memória da placa: o pico vai para o `resumo.json`, e um aviso
  aparece perto do limite.

**Decisão.** OK para treinar. A `b0_infra` roda na GPU 1, sozinha, porque mede tempo:
`--gpus 1 --por-gpu 1 --rotulo 5070ti`. Da `b1`/`b2` em diante, as duas placas rodam um run cada
(`--por-gpu 1`). Pela estimativa de ~7 GiB por processo com 4.096 ambientes, dois processos por placa
não cabem com folga em 16 GB; a `b0` confirma. Comparar o `sps` da `b0_vazao_4k`, que roda sozinha,
com o dos primeiros runs da `b1`, nas duas placas ao mesmo tempo, mostra se uma atrapalha a outra.

## 2026-11-02 — b0 na 5070 Ti: a avaliação na GPU era 2/3 do tempo

**O que motivou.** O primeiro relato do colaborador sobre a `b0_infra_5070ti`, rodada na GPU 1
com o código do `2f23148`. O pacote ainda não chegou: os números abaixo são os do relato.

**O que o relato mostrou.**
- **A avaliação domina o tempo.** Projetando um run de 100M passos, com `avaliar_cada: 20`, que dá
  19 avaliações, 4k, 8k e 16k ambientes levam quase o mesmo tempo total, ~5 h. Desse total, as
  avaliações na GPU custam ~3,3 h, ~10 min cada.
- **16k ambientes**, num teste fora da `b0`: 20,4 mil passos/s, mas jogou pior em 10M passos (saldo
  −2,09, sem gols, 1 seed). Ele usou `T: 16`, então foram os mesmos 38 updates de 262 mil passos: a
  diferença é o rollout 4× mais curto. Com γ=0,993 e λ=0,95, o peso do GAE cai à metade em ~12
  passos, e cortar em 16 deixa a vantagem apoiada num V ainda ruim no começo do treino. Com uma seed,
  é hipótese, não conclusão; a `b1_rollout_longo` (1.024 × 256) testa o lado oposto.
- **Simulador na CPU com a rede na GPU**, numa cópia local sem commit: 16,5 mil passos/s com 8
  núcleos e ~2 min de preparação. Ainda sem avaliação nem teste de aprendizado.
- **Contaminação.** Os testes dele dividiram a CPU com o início da `b0_vazao_8k` por ~6 min e
  rodaram na GPU 0 enquanto a `b0` estava na GPU 1. A `b0_paridade` não mostrou perda de vazão, e o
  `sps` por update do `progresso.csv` permite descartar o trecho contaminado.

**Por que a avaliação é cara na GPU.** Na GPU, um passo do cuju custa quase o mesmo com 64 ou com
1.024 partidas. A sonda mostra isso: 1.024 partidas a 7.875 passos/s são ~0,13 s por passo do lote.
A avaliação joga 64 partidas inteiras (3.001 passos) três vezes (det, est, template): ~9 mil passos a
~0,07 s, uns 10 min. Na CPU, o lote pequeno é rápido: as mesmas três avaliações de 64 partidas levam
**45 s no M4**.

**Mudança.** `avaliar_na_cpu: true` (padrão): com o treino na GPU, a avaliação roda numa cópia da
rede na CPU, com todos os núcleos. Conferido que a cópia avalia igual ao original. Estimativa para
um run de 100M passos na 5070 Ti: de ~5 h para ~2–2,5 h, a confirmar nos primeiros runs da `b1`. A
preparação (`escalonar`, 3.001 passos do lote antes do treino) também é cara na GPU: 8,3 min por run
com 4.096 ambientes, medidos (eu tinha estimado 13). Fica como está: é ~6% de um run de 100M.

**Validado na 5070 Ti** (teste do colaborador numa cópia do `0b2589e`): as 3 avaliações levaram
**1,1 min na CPU com 7 núcleos, contra 10,3 min na GPU** (9,4×). Sem sorteio, o saldo foi idêntico
nas duas (−0,594 e −5,234); com sorteio, −1,938 contra −2,016, porque os geradores aleatórios da CPU
e da GPU são outros. Um run de 100M fica em ~2–2,3 h, contra ~5 h.

**Conferido para as 4090**, onde fica o treino principal. O problema é o mesmo lá: o autor do cuju
mede 9,9 mil passos/s com 1.024 partidas, ~0,1 s por passo do lote. Então a mudança vale para as duas
máquinas. O risco novo é a CPU: numa máquina de 4 GPUs com 2 runs por placa, 8 avaliações com todos
os núcleos disputariam a CPU entre si e com o lançamento dos kernels do treino. Por isso:
- o `baterias.lancar` divide os núcleos pelos runs simultâneos (`threads` e `torch_threads` =
  núcleos ÷ vagas; com uma vaga só, todos). O YAML ou o `--set` podem fixar outro valor, e o
  `config.yml` de cada run grava o usado;
- o portão do ciclo de gerações (`geracoes.yml`) também passa para a CPU;
- o lançador avisa quando a sessão já chega com `CUDA_VISIBLE_DEVICES` definido (máquina
  compartilhada), porque o `--gpus` substitui essa variável.

Nada muda na matemática do treino: só onde a avaliação roda e o que é registrado. Avaliar na CPU
também deixa os números das duas máquinas comparáveis, já que o cuju é o mesmo jogo bit a bit.
Testado no Mac: treino-miniatura com adversário fixo, cópia avaliando igual ao original e
`teste_local` do lançador.

**Decisão.** A `b1` espera esta mudança subir. O `n_envs` continua 4.096, como a `b1` foi desenhada.
Os 16k e o simulador na CPU ficam como ideias medidas, para olhar com os números do pacote.

## 2026-11-02 — Resultados da `b0_infra_5070ti`

**O que foi rodado.** `baterias/b0_infra.yml` com `--rotulo 5070ti`, na GPU 1 do colaborador (a
placa sem monitor), commit `2f23148` sem mudanças locais, máquina com 14 CPUs. O pacote foi recebido
com `baterias.receber` e a curva da paridade foi para o W&B. Tabela completa:
`relatorio/dados/b0_infra_5070ti/vazao.csv`.

**O que os números mostraram.** Passos de ambiente por segundo em `5_vs_5_l4_r0`; o treino é a
mediana por update:

| n_envs × T | cuju cru | treino PPO | memória (pico) | `escalonar` | uma avaliação na GPU |
|---|---|---|---|---|---|
| 1.024 × 128 | 7.962 | 7.122 | 7,2 GiB | 2,6 min | 9,6 min |
| 4.096 × 64 | 16.712 | 14.692 | 8,6 GiB | 8,3 min | 10,3 min |
| 8.192 × 32 | 20.552 | 18.059 | 10,1 GiB | 15,4 min | 10,3 min |
| 16.384 (só sonda) | 23.089 | — | 12,3 GiB | — | — |

- Com 4.096 ambientes, o treino faz 88% da vazão crua: na GPU o update pesa pouco (no M4, ~45%).
  Por placa, é ~2× o treino do M4 (~7,2 mil).
- Self-play (`l4_r4`) custa 3–5% a mais que jogar contra a IA.
- Memória: com 1.024 ambientes (0,39 GiB de lote) a placa já tem 6,6 GiB ocupados, quase tudo a
  reserva do cuju. É 1 processo por placa de 16 GB. Não houve transbordo para a RAM: a vazão sobe
  até 16k.
- Contaminação: nenhum update de nenhum run ficou abaixo de 85% da mediana. Os testes paralelos do
  colaborador não aparecem nos números.
- **Paridade CPU × GPU** (PPO do zero, uma seed de cada lado; saldo contra a IA, det / est):

| passos | GPU, 4.096 × 64 | CPU, 160 × 128 (run A) |
|---|---|---|
| ~5M | −1,19 / −2,23 | −0,88 / −1,09 |
| ~10M | −0,66 / −1,48 | −1,09 / −1,06 |
| ~15M | −0,59 / −1,23 | −1,00 / −0,84 |
| ~20M | −0,62 / −0,78 | −1,00 / −1,00 |
| ~25M | −0,36 / −0,69 | −0,50 / −0,97 |

  A GPU começa pior e, de 10M passos em diante, fica igual ou melhor no determinístico. Com uma seed
  de cada lado, a conclusão é paridade, não superioridade: o lote grande aprende por passo como o
  pequeno, e só o relógio muda.
- **Rollout curto aprende pior** (uma seed cada, os mesmos 38 updates em 10M passos): 4.096 × 64
  chegou a −0,59, 8.192 × 32 a −1,66, e o teste de 16.384 × 16 do colaborador a −2,09.

**Tempo de um run de 100M na 5070 Ti**, com a avaliação na CPU (`0b2589e`): ~1,9 h de treino, mais
8 min de `escalonar` e 19 avaliações de 1–2 min. Dá **~2,5 h**, contra ~5,3 h com a avaliação na GPU.

**Decisão.**
- 4.096 × 64 continua o padrão. Com 8k o run sairia ~12% mais rápido, mas o rollout de 32 passos
  mostrou sinal de aprender pior; com 16k, idem.
- 1 run por placa nas 5070 Ti. As 6 prioritárias da `b1` vão para as duas placas: ~8 h.
- A paridade vale: os runs da GPU se comparam por passo com os da CPU.
- Nas 4090, a `b0` mede de novo. Atenção à memória de 2 processos por placa: ~8,9 GiB de reserva
  cada, mais ~2,7 GiB de lote e rede, perto dos 24 GB.

## 2026-11-03 — Resultados da `b1_ppo`: controlar 1 jogador

**O que foi rodado.** As 6 prioritárias de `baterias/b1_ppo.yml` (uma seed, 100M passos cada), nas
duas RTX 5070 Ti do colaborador, um run por placa. Commit `c464833` sem mudanças locais, de 03/11
00h15 às 07h30 (7h15 no total). O pacote foi recebido com `baterias.receber` e as curvas
estão no W&B. Tabela completa: `relatorio/dados/b1_ppo/resumo.md`. Arena (GRF original):
`relatorio/arena/b1/`.

**Tempo de máquina.** Cada run levou ~2,3 h: 1h45–1h50 de treino, 8 min de `escalonar` e
16–24 min nas 20 avaliações na CPU (0,8–1,2 min cada). Com as duas placas ao mesmo tempo, a
vazão ficou em 15,3–15,8 mil passos/s, sem nenhum update abaixo de 85% da mediana: uma placa não
atrapalha a outra. O `b1_mb256` fez 12,9 mil. A memória teve pico de 8,6 de 16 GiB, também na GPU 0
(a do monitor).

**O que os números mostraram.** Saldo por partida no fim do treino (cuju, 64 partidas, det / est)
e na arena (`final.pt`):

| braço | × IA, cuju | × template, cuju | chutes/partida | × IA, arena (10) | rating da arena (IC 95%) |
|---|---|---|---|---|---|
| `b1_ref` | +0,98 / +0,80 | −3,83 | 0,9 | 6V 2E 2D, 11–7 | 1017 (913–1116) |
| **`b1_agentes1`** | **+6,78 / +6,47** | **−0,02** | **51,6** | **10V 0E 0D, 55–5** | **1149 (1055–1279)** |
| `b1_gamma997` | +2,55 / +2,42 | −3,84 | 24,7 | 8V 2E 0D, 41–12 | 1007 (925–1104) |
| `b1_shaping` | +1,05 / +1,70 | −3,09 | 0 | 5V 3E 2D, 21–12 | 985 (875–1097) |
| `b1_bootstrap` | +0,38 / +0,48 | −3,48 | 0,4 | — | — |
| `b1_mb256` | +0,61 / −0,03 | −4,27 | 1,6 | — | — |

No mesmo torneio, o template ficou com 1417 (1312–1662) e a IA com 898.

- **Com 4 jogadores, o PPO não aprende a chutar.** Os braços com 4 jogadores chutam de 0 a 1,6 vezes
  por partida. A exceção é o `b1_gamma997`, que começou a chutar depois de 68M passos e chegou a 25.
  A entropia deles fica em ~2,4 no fim (o máximo, com 19 ações, é 2,94).
- **Com 1 jogador, chutar aparece aos ~20M passos** (11 chutes por partida), e o saldo sobe sem parar
  até o fim: de +0,44 a 21M para +6,78 a 100M. A entropia cai para 1,8. Contra o template, o saldo
  fica entre −0,4 e +0,5 desde os 47M passos. Uma explicação compatível com os dados: o jogador
  controlado é sempre o mais próximo da bola, e todas as amostras do treino são lances com ela.
  Com 4, três em cada quatro amostras são de jogadores sem a bola, e a recompensa do gol é dividida
  entre os 4.
- **Contra o template, na arena, o `b1_agentes1` empata.** No torneio foram só 6 partidas (2V 4D,
  24–28), e por isso joguei mais 40: 17V 1E 22D, gols 176–181. Juntando as 46, o saldo médio é
  **−0,20 ± 0,47** (IC 95%: −1,1 a +0,7), igual ao −0,02 do cuju. São partidas de ~9 gols: o
  agente marca 4,5 por partida, mas sofre 4,7 do template, contra 1,2 da IA.
- O rating não mostra esse empate porque o template vence os nossos agentes de 4 jogadores por +3 a
  +4,5 gols por partida, e o `b1_agentes1` só por +0,5 a +0,8 (0,0 contra o `b1_gamma997`).
  Contra a IA é o inverso: o `b1_agentes1` faz +5,7 por partida, e o template, +2,3.
- **`b1_shaping` mudou o comportamento, mas não o saldo.** A bola parada no pé do adversário caiu
  de 32% do tempo (`b1_ref`) para 2%, e a nossa posse subiu de 23% para 42%. O saldo contra a IA e
  na arena ficou igual ao do `b1_ref`.
- **`b1_bootstrap` não fez diferença** (+0,38 contra +0,98 do `b1_ref`, dentro do ruído de uma
  seed).
- **`b1_mb256` foi pior e 20% mais lento.**
- `arena.check`: `PASS` nos 4 exportados, com o probe a 100% e `act()` a 0,04–0,08 ms. Nenhum
  agente nosso venceu o template ainda; o `b1_agentes1` é o primeiro que empata com ele.

**Bug encontrado.** O `treino/exportar.py` exportava com 4 jogadores quando ninguém passava
`--agentes`, e o `avaliar_arena.sh` não passava. O `b1_agentes1` teria ido para a arena controlando
4. Agora o exportador lê o número de jogadores do `cfg` do checkpoint. O `ppo.py` também passou a
avisar quando o `init` foi treinado com outro número de jogadores.

**Decisão.**
- 1 jogador passa a ser o ponto de partida: é o que aprende mais rápido. O template também controla
  1. Os 4 jogadores **não** estão descartados (entrada seguinte: o `b1_gamma997` vence o
  `b1_agentes1` no confronto direto).
- A segunda leva é a `baterias/b1c_um_jogador.yml`, com `agentes: 1` como referência. São 8 runs
  (~9 h nas duas 5070 Ti):
  - 1 ou 4 jogadores com o mesmo treino: três braços de 200M em duas fases de 100M (1→1, 1→4 e
    4→4), a primeira fase já rodada na `b1`. Na fase 2 a taxa de aprendizado volta de 3e-5 para
    3e-4 (não há warmup), então os três começam com 5 updates só do crítico (`aquecer_critico`,
    como na `b2`);
  - mais 2 seeds de confirmação do `b1_agentes1`;
  - 30% do lote contra o template (o ponto fraco é a defesa contra quem ataca);
  - 2 jogadores, para completar o eixo 1 / 2 / 4;
  - γ=0,997 com 1 jogador.
  O shaping saiu: ele foi criado contra a bola parada no pé do adversário, que com 1 jogador já
  quase não acontece (1,4% do tempo, contra 32% com 4). O `obs_v2` ficou para depois.
- Fim de partida continua **terminal** (o bootstrap não mostrou diferença).
- 256 minibatches está descartado.
- Os outros braços de 4 jogadores da `b1` (`b1_so_gol`, entropia, rede, `b1_rollout_longo`…) ficam
  para depois da `b1c`.
- O `b1_agentes1` ainda **não substitui** o `my_team/`: empata com o template, não vence.

## 2026-11-03 — Confronto direto: o `b1_gamma997` (4 jogadores) vence o `b1_agentes1` (1)

**O que foi rodado.** O colaborador testou, numa cópia, o `b1_agentes1` contra o `b1_gamma997`
no cuju. Foram 128 partidas, 64 de cada lado, cada time com o número de jogadores do próprio
treino (1 contra 4, como na arena). Reproduzi o JSON dele bit a bit no Mac com os `melhor.pt`:

    python -m treino.avaliacao runs/b1_ppo/b1_agentes1_s1/melhor.pt --confronto \
        --adversario runs/b1_ppo/b1_gamma997_s1/melhor.pt

**O que os números mostraram.**

| confronto (cuju, 128 partidas) | saldo do `b1_agentes1` | IC 95% | V E D |
|---|---|---|---|
| `melhor.pt` × `melhor.pt` (o do colaborador) | −0,38 | −0,64 a −0,13 | 38 31 59 |
| `final.pt` × `final.pt` (os da arena) | −0,47 | −0,76 a −0,18 | 39 27 62 |

- O resultado não é transitivo. O `b1_agentes1` faz +6,8 contra a IA (o `b1_gamma997`, +2,5) e empata
  com o template, que vence o `b1_gamma997` por +3 a +4 gols por partida. Mesmo assim, ele perde do
  `b1_gamma997`. Na arena, as 6 partidas entre os dois deram 0,0, pouco para separar.
- Contra 4 defensores treinados, os chutes do `b1_agentes1` caem de 52 para 8 por partida. Com 1
  jogador, os outros 3 são a IA 0,05: a defesa, a marcação e o posicionamento sem bola são dela.
- O mesmo `b1_agentes1` controlando os 4 jogadores, sem treino nenhum para isso, fez +0,30 contra o
  `b1_gamma997` (64 partidas, ele à esquerda). Com 1 jogador, no mesmo lado, fez −0,05.

**Bug encontrado.** O `treino.avaliacao.avaliar` e o `confronto` usavam o mesmo número de jogadores
para os dois times. O colaborador escreveu o próprio script com 1 contra 4. Agora:
- o `avaliar` aceita `agentes_adv`;
- o `confronto` aceita os jogadores de cada lado e devolve as duas metades;
- a linha de comando lê o número de jogadores de cada checkpoint e ganhou `--confronto` e `--json`;
- o `avaliar_contra` do `ppo.py` usa o número de jogadores de cada rede.

O `pool_fixos` do self-play ainda supõe o mesmo número dos dois lados.

**Decisão.** 1 jogador continua sendo o ponto de partida, porque aprende muito mais rápido. Mas os 4
jogadores não estão descartados: o teto de 1 jogador é a IA 0,05 nos outros 3, e com 4 a `b1`
parou em 100M quando eles começavam a aprender. A `b1c_um_jogador` passa a comparar os dois com o
mesmo treino: três braços de 200M (1→1, 1→4, 4→4), decididos por confronto direto entre eles,
contra o template e na arena.
Daqui em diante, comparar candidatos também por confronto direto entre eles, não só contra a IA e o
template.

## 2026-11-03 — Jogadores congelados contra a IA: ponto fixo da política determinística

**O que se viu.** Num vídeo do `b1_agentes1` contra a IA na arena (0-0, seed 915893021,
`relatorio/video/b1_agentes1_x_ia/`, fora do git), os jogadores ficam parados por minutos.

**O que os dados mostram.** No cuju (64 partidas, `final.pt`, determinístico), o trecho mais longo
durou 206 s, do passo 941 ao fim da partida:
- a IA adversária está com a bola, parada, perto do nosso gol (x = −0,74), em jogo normal;
- o nosso jogador ativo está a 9,3 m da bola, com velocidade 0;
- ele repete a ação 14 (`release_direction`, "pare de andar") em todos os 2.060 passos.

A IA 0,05 não sai do lugar com a bola se ninguém a pressiona, e a observação quase não muda (só o
relógio). Então a ação mais provável continua a mesma: a partida trava num ponto fixo. No treino,
o sorteio de ações tira o jogador desse ponto.

| maior trecho parado contra a IA, média das 20 avaliações | determinístico | com sorteio |
|---|---|---|
| `b1_agentes1` | 153 s | 11 s |
| `b1_ref` (4 jogadores) | 258 s | 267 s |

Com 4 jogadores o congelamento acontece mesmo com sorteio: é o impasse do v0 (01/11), os jogadores
longe da bola. Com 1, é um efeito de escolher sempre a mesma ação.

**Sortear custa algo?** 128 partidas novas no cuju (seed 777), determinístico / com sorteio:
contra a IA, +6,45 / +6,49 (maior trecho parado: 52 s / 16 s); contra o template, +0,35 ± 0,22 /
+0,46 ± 0,21. Dentro do ruído, o sorteio não custa nada.

A partida exata do vídeo não se reproduz no cuju (com a mesma seed, deu 9-2 sem congelar), o que é
esperado: a arena não promete repetir partidas.

**Na arena** (`teams/b1_agentes1_est`, mesmos pesos, só o sorteio ligado; `arena.check` `PASS`):

| `b1_agentes1` na arena | contra a IA (10) | contra o template (40) |
|---|---|---|
| determinístico | 10V, 55–5 | −0,12 ± 0,52 (17V 1E 22D, 176–181) |
| com sorteio | 10V, 74–16 | −0,80 ± 0,38 (13V 5E 22D, 183–215) |

O sorteio acabou com os congelamentos, mas deixou o jogo mais aberto: marca mais e **sofre mais**
(contra a IA, 16 gols contra 5; contra o template, 5,4 por partida contra 4,5). Contra o template, o
IC do sorteio fica todo abaixo de 0 (−1,55 a −0,05), e o do determinístico cruza o 0. A diferença
entre os dois (−0,7 ± 0,6) ainda não é conclusiva. No cuju não houve diferença.

O sorteio em todas as ações não fica. Testamos então um **meio-termo**: o agente segue
determinístico e só sorteia da própria política quando a bola está imóvel há 30 passos (3 s). É
o `--parado-max` do `treino/exportar.py`, com a mesma opção no `treino/avaliacao.py`.

- **No cuju** (as mesmas 128 partidas): contra a IA, o maior trecho parado caiu de 52 s para 4 s, com
  saldo e gols sofridos iguais (+6,48; 1,32). Contra o template, o resultado foi idêntico, partida a
  partida: lá a bola nunca fica 3 s parada.
- **Na arena** (`teams/b1_agentes1_ac`): `arena.check` `PASS`, com `deterministic: true` e o probe a
  100%. Contra a IA, 10V, 67–14, sem nenhum congelamento. Contra o template, −0,45 ± 0,41 (18V 3E 19D;
  IC 95% −1,25 a +0,35), dentro do ruído do determinístico (−0,12 ± 0,52). Como contra o template o
  meio-termo joga igual ao determinístico, as 86 partidas juntas dão **−0,32 ± 0,35**: empate.

**Decisão.** O anticongelamento entra no exportador **ligado por padrão** (`--parado-max 30`). Toda
submissão nova sai com ele. Ele só age na inferência: o treino e a avaliação periódica do treino
continuam sem ele, para as curvas seguirem comparáveis com as da `b1`. No relatório, ele entra na
seção do pipeline, com este motivo e estes dados.

## 2026-11-03 — Revisão das baterias: correções e cortes

**O que foi feito.** Revisão de todas as baterias à luz da `b1` (1 jogador aprende a chutar; o
resultado não é transitivo; o congelamento contra a IA). Achei 3 problemas de código e cortei o que
perdeu motivo. Os braços cortados foram para `baterias/adiadas/`, cada arquivo com o motivo.

**Correções** (testadas em miniatura, na CPU e sem W&B):
- **Número de jogadores ao partir de um checkpoint.** `b3`, `b5` e gerações partem de
  `runs/campeao.pt`, mas a config base diz 4 jogadores. Um campeão de 1 jogador viraria um run de 4 sem
  ninguém perceber. Nas gerações era pior: o portão usava os jogadores do campeão e os candidatos os
  da config. Agora o `baterias/lancar.py` lê o número do checkpoint do `init` quando o YAML não define
  `agentes`, e os candidatos das gerações herdam o do campeão. O teste de fumaça das gerações com um
  campeão de 1 jogador rodou com 1 jogador nos candidatos e no portão.
- **`treino/mundo.py` só suporta 4 jogadores** (cenário fixo no código): agora recusa outra política
  com uma mensagem clara. A `b4` passa a usar o `b1_gamma997`. Ela responde uma pergunta do relatório,
  porque o planejamento com o simulador não cabe na arena (sem simulador, 20 ms por ação).
- **Torneio do `avaliar_arena.sh` com 20 partidas por par** (antes 6), 4 em paralelo.
- **Portão das gerações com o anticongelamento** (`parado_max: 30`), como a submissão. O
  `confronto` e o `avaliar` aplicam o anticongelamento também na rede adversária.

**Cortes:**
- `b1_ppo`: os 12 braços que não rodaram (todos com 4 jogadores) vão para replanejar depois da `b1c`,
  com a receita vencedora. O `b1_agentes2` virou o `b1c_agentes2`.
- `b1b_confirma`: a reescrever (3 seeds da receita final).
- `b2_imitacao`: de 12 para 4 runs, só imitar o template com 1 jogador (obs v1 e v2) e partir dele no
  PPO. Imitar a IA (o IDM acertou 11–35% dos chutes e passes no Mac) e o template com 4 ficam adiados.
- `b3_selfplay`: de 7 para 2 runs, o controle (campeão contra a IA) e a liga (self-play + template +
  IA), que cabem numa rodada das duas placas. O self-play puro e a IA mais difícil só explicariam por
  que a liga ajudou; e o `b1_agentes1` já vence a IA 1,0 por +1,41 (entrada seguinte). A duração (100M
  ou 200M) sai da curva do `b1c_1para1`.
- `b5_estilos` e `b4_mundo`: adiadas inteiras. A `b5` volta se a liga vencer o controle. A `b4`
  responde uma pergunta do relatório que o piloto do Mac já responde, e no Mac disputaria a CPU com a
  arena que escolhe o campeão.
- `b1c`: sem mudança no arquivo, mas a 4ª rodada (`b1c_agentes2`, `b1c_gamma997`) é opcional.

**Critério** (Fred): os treinos levam horas mesmo nas 5070 Ti, então só fica na fila o que decide o
agente final ou responde uma pergunta do relatório; o que só vale dependendo dos resultados vai para
`adiadas/`. Depois da `b1c`, a fila das placas cai de ~34 h (`b2`, `b3`, `b5` e gerações) para ~5–7 h
(`b2` e `b3`), mais as gerações se a liga vencer.

**O panorama** fica em `baterias/README.md`: `b1c` → campeão → `b2` e `b3` → gerações, se a liga
vencer; nas 4090, a `b0`, a `b1b` reescrita e a `b1` refeita.

## 2026-11-03 — Contra a IA mais forte: o `b1_agentes1` vence a IA no nível máximo

**Por quê.** O enunciado pede, no fim da seção 3, o agente final contra "baselines de
dificuldade". Até aqui toda avaliação era contra a IA 0,05: a do treino, a do portão das gerações e
a âncora `builtin` da arena, que usa a dificuldade fixa do cenário. A IA mais forte só aparecia como
adversário de treino, no `b3_ia_dificil`.

**O que foi rodado.** No cuju, 64 partidas por nível (seed 12345), com os `final.pt` da `b1` e o
anticongelamento. Só a dificuldade do adversário muda; os nossos companheiros de IA continuam em
0,05, como no torneio. O comando é
`python -m treino.avaliacao <pt> --parado-max 30 --dificuldade 0.05 0.3 0.6 0.95 1.0`. Saldo por
partida (V E D):

| dificuldade da IA adversária | `b1_agentes1` (1 jogador) | `b1_gamma997` (4) | `b1_ref` (4) |
|---|---|---|---|
| 0,05 | +6,75 (63 1 0) | +2,50 (50 6 8) | +1,00 (44 10 10) |
| 0,30 | +4,19 (62 1 1) | +1,22 (36 8 20) | +0,25 (34 14 16) |
| 0,60 | +3,86 (60 4 0) | +0,20 (25 16 23) | +0,33 (26 23 15) |
| 0,95 | +2,27 (51 4 9) | −0,12 (23 17 24) | −0,39 (14 21 29) |
| 1,00 | **+1,41** (41 9 14) | 0,00 (21 19 24) | −0,48 (21 12 31) |

**O que os números mostraram.** O `b1_agentes1` vence a IA no nível máximo sem nunca ter treinado
contra ela. Os agentes de 4 jogadores empatam a partir de 0,6. Uma seed, erro-padrão de ~0,2–0,3
por nível.

**Bug encontrado no caminho.** O sorteio do anticongelamento na avaliação usava o gerador global do
PyTorch, sem seed, e o saldo mudava um pouco entre execuções (+6,81 numa, +6,95 noutra, no mesmo
nível). Agora ele tem um gerador próprio, com seed da avaliação, e as mesmas partidas se repetem.
Os números acima já são da versão corrigida. Os do anticongelamento no cuju, na entrada anterior,
vieram da versão antiga: a conclusão não muda, mas eles não se repetem exatamente.

**Decisão.** A varredura de dificuldade (0,05 / 0,3 / 0,6 / 0,95 / 1,0) entra na avaliação dos
finalistas e vira a tabela de "baselines de dificuldade" do relatório. Ela roda no cuju, que é o GRF
bit a bit, porque a arena não muda a dificuldade.

## 2026-11-03 — As 4090 do professor (LAB150): primeira hora

**O que é.** O LAB150 é uma fila SLURM: 16 PCs da sala, cada um com 16 núcleos, 126 GB e uma RTX 4090,
e uma máquina de acesso sem GPU. Cada pessoa tem 1 job por vez, com 1 placa e até 2 dias; o máximo
por job é 12 núcleos. Nesta noite só 1 dos 16 PCs estava no ar. Scripts: `remoto/lab150/`; roteiro:
`remoto/README.md`.

**Ambiente.** O torch 2.15.0 do PyPI é a build CUDA 13 (driver ≥ 580), e não há build CUDA 12.6 dele.
Como o driver dos PCs não aparece na máquina de acesso e o container do laboratório é CUDA 12.6, o
venv de lá usa o torch 2.14.1 + CUDA 12.6. O cuju não depende disso (o kernel dele fala direto com o
driver). Na 4090 (job 154): GPU visível, `cuju.check` 24/24 bit a bit, `treino.testes` ok.

**Vazão crua do cuju** (`5_vs_5_l4_r0`, `checar.sh`):

| lote | passos/s | memória na placa |
|---|---|---|
| 1.024 partidas | 10.841 | 9,8 GB |
| 4.096 partidas | 25.136 | 11,0 GB |
| 2 processos × 4.096 | 11.678 + 11.691 = 23.369 | 21,8 GB |

O autor do cuju mede 9,9 mil e 22,7 mil numa 4090. Dois processos na mesma placa rendem 7% menos que
um sozinho e, só com o jogo, já ocupam 21,8 dos 23,5 GB; com o PPO por cima (~2 GB por processo,
estimado pela 5070 Ti), passariam do limite.

**Decisão.** Um run por placa no LAB150 (`--por-gpu 1`). A `b2` já tinha sido lançada com
`--por-gpu 2`; para os dois PPO não dividirem a placa, um passo dentro do próprio job
(`srun --overlap`) segurou o `resumo.json` da imitação v2 até o PPO v1 sair da placa.

**O que deu errado.** Quando o PPO v1 terminou, nada estava rodando e o PPO v2 esperava um arquivo que
"não existia" (o segurado). O lançador trata isso como impasse e encerra a bateria, então o job acabou
sem o PPO v2. Lição: não segurar dependências por fora no meio de uma bateria. O treino do PPO na 4090
fez ~25 mil passos/s (100M em 87 min com as avaliações), 1,6x a 5070 Ti.

**Job longo com fila dinâmica.** O gargalo do laboratório é conseguir a placa: só 1 PC ligado, outro
job de até 2 dias na frente, 1 job por pessoa; o limite do laboratório é 2 dias por job (as 8 h eram
um padrão nosso). Então o job 160 (`remoto/lab150/fila.sbatch`, até 2 dias) roda os comandos de
`~/fila/fila.txt`, faz `git pull` a cada passada e termina quando a fila não muda: o PPO v2 da `b2` e
depois a `b2b` com a versão da imitação escolhida pela regra (`remoto/lab150/b2b_pela_regra.sh`). A `b3`
entra na fila quando o campeão for escolhido, sem voltar para a fila do laboratório.

## 2026-11-03 — `b2`: imitar o template e depois PPO (v1, 1 jogador)

**O que foi rodado.** `baterias/b2_imitacao.yml` no LAB150 (job 154, commit `a8f4bfa`, uma 4090). A
imitação do template com 1 jogador (`b2_tpl_bc1`: 256 partidas de coleta com ruído DART 0,2, 15 épocas)
acertou 91,4% e já fez +0,34 / +1,23 contra a IA (ação mais provável / sorteando). Depois, 100M de
PPO a partir dela (`b2_tpl_ppo1_s1`), com 5 updates só do crítico e âncora KL 0,2 decaindo até os 20M:
67 min de treino (~25 mil passos/s). A imitação v2 (`obs_v2`) acertou 99,0% (+1,41 / +1,61), mas o PPO
dela não rodou neste job (ver a entrada do LAB150) e está no job 160. Resultados de confronto e
varredura em `relatorio/dados/b2_imitacao/`; arena em `relatorio/arena/b2/`.

**O que os números mostraram** (saldo por partida; cuju com 64 partidas e anticongelamento nos
confrontos e na varredura):

| | `b1_agentes1` (do zero) | `b2_tpl_ppo1_s1` |
|---|---|---|
| × IA, fim (det / est) | +6,78 / +6,47 | +6,77 / +8,06 |
| × template, fim (média das 3 últimas avaliações) | −0,02 (+0,11) | **+0,50 (+0,81)** |
| gols sofridos do template | 4,7 | 4,0 |
| 1º passo com × IA ≥ 6 | 89M | 58M |
| maior trecho de bola parada (det) | 206 s | 2,6 s |
| entropia no fim | 1,87 | 0,79 |
| varredura × IA 0,3 / 0,6 / 0,95 / 1,0 | +4,19 / +3,86 / +2,27 / +1,41 | +5,38 / +5,09 / +1,42 / +1,03 |
| arena × IA (10) | 10V, 55–5 | 10V, 77–8 |
| arena × template | −0,20 ± 0,47 (46 partidas) | +0,10 ± 0,68 (40; 16V 7E 17D, 178–174) |

Confronto direto no cuju (128 partidas, cada um com os seus jogadores): **+0,31** contra o
`b1_agentes1` (IC 95% −0,06 a +0,69) e **−0,41** contra o `b1_gamma997` (4 jogadores; IC −0,67 a
−0,15), quase igual ao −0,38 do `b1_agentes1`.

- **A imitação melhorou o ponto de chegada, não a velocidade.** A entropia começou em 0,05 (a rede
  imita um script determinístico) e o saldo contra a IA ficou entre +0,2 e +0,9 até os 26M; ele só
  decolou depois que a âncora acabou (20M). Daí em diante chegou a +6 aos 58M e terminou acima do
  agente do zero contra o template, sofrendo menos gols. Pista para a próxima: sem âncora, ou com ela
  mais curta.
- **Não congela**: herdou do template o "vá na bola" (2,6 s de maior bola parada, contra 206 s).
- **Na arena, empata com o template**, como o `b1_agentes1`: a diferença entre os dois cabe nos
  intervalos.
- **Os 4 jogadores continuam vencendo**: o `b1_gamma997` vence os dois agentes de 1 jogador. A
  pergunta 1 × 4 da `b1c` segue decisiva.

**Decisão.** O `b2_tpl_ppo1_s1` é candidato a campeão, junto com os braços de 200M da `b1c`. A escolha
espera a `b1c` e o PPO v2 da `b2`.

## 2026-11-03 — Contra estátuas e contra 4 jogadores: os nossos agentes decoraram a IA 0,05

**Por quê.** Duas observações do Fred nos vídeos (`relatorio/video/b1_gamma997_x_agentes1/`): os
agentes correm reto rumo ao gol e perdem a bola pela linha de fundo; e os agentes de 4 jogadores não
parecem defensivos, os 4 avançam. E uma sugestão: testar contra um time parado ("estátuas") para achar
comportamento estranho. O professor recomendou também testar contra oponentes publicados (GRF MARL).

**O que foi feito.** Em `treino/avaliacao.py`: o adversário `estatua` (os 4 jogadores de linha deles
com a ação 0 sempre; o goleiro continua com a IA) e duas métricas, `linha_fundo` (bolas que mandamos
pela linha de fundo deles, ou seja, tiros de meta para eles) e `escanteios` (a favor). Cuju, 64
partidas, `final.pt`. Dados em `relatorio/dados/b2_imitacao/estatua_e_linha_fundo.json`.

**Contra estátuas** (anticongelamento de 30 passos ligado ou não, dá o mesmo):

| agente | gols por partida | bola parada no pé deles | maior bola parada |
|---|---|---|---|
| template (1 jogador) | **7,4** – 0 | — (nossa posse 44%) | — |
| `b2_tpl_ppo1_s1` | 0,4 – 0 | 90% | 298 s |
| `b1_agentes1` | 0,6 – 0 | 86% | 289 s |
| `b1_gamma997` | 0,5 – 0 | 94% | 289 s |
| `b1_ref` | 0,4 – 0 | 94% | 289 s |

Quando as estátuas ficam com a bola (a saída de bola delas, ou depois do nosso primeiro gol), nenhum
agente nosso vai buscar: o jogo trava até o fim. Não é o motor: com o template, o jogo corre normal
(96% do tempo em jogo corrido). O anticongelamento não ajuda, porque sortear da política só repete o
que ela já faz ali (a ação mais usada contra as estátuas é a 0, "parado"). É o mesmo defeito do 0-0
congelado contra a IA, em forma extrema. No torneio, um adversário que segure a bola parada depois de
marcar nos venceria assim.

**Contra o `b1_gamma997`** (confronto, 128 partidas):

| | chutes por partida | pela linha de fundo deles | x médio dos jogadores |
|---|---|---|---|
| `b1_agentes1` × IA | 52 | 0,3 | — |
| `b1_agentes1` × `b1_gamma997` | 8 | **3,7** | — |
| `b2_tpl_ppo1_s1` × IA | 64 | 0,3 | — |
| `b2_tpl_ppo1_s1` × `b1_gamma997` | 20 | **6,2** | — |
| `b1_gamma997` (os 4 jogadores dele) | 17 | 2,0–2,5 | **+0,14 a +0,28** (campo de ataque) |

O Fred estava certo e eu errado: o `b1_gamma997` não defende recuado, os 4 avançam. O que muda é o
adversário: contra a IA 0,05, que vem na bola, os nossos agentes chutam dezenas de vezes; com o campo
vazio na frente (os 4 dele estão lá na frente), eles correm reto e saem pela linha de fundo, sem
chutar. O template, que chuta por distância ao gol ("chute perto"), não tem esse problema e massacra o
`b1_gamma997`. Leitura: **as nossas políticas decoraram situações da IA 0,05** e não generalizam para
adversários que se posicionam de outro jeito.

**Decisão.** Testar contra adversários diferentes vira parte da avaliação: estátuas e linha de fundo
em todo run (as métricas já entram nas avaliações periódicas) e, quando batermos IA e template com
folga, os agentes publicados do GRF MARL (5 contra 5). Correções a testar: treinar contra adversários
variados (a liga da `b3`, com estátuas no pool) e um anticongelamento que, com a bola parada no pé deles,
age como o template (vai na bola) em vez de sortear da própria rede.

## 2026-11-04 — Receita v2 (imitar o template com `obs_v2` + PPO): o melhor agente, confirmado com 3 seeds

**O que foi rodado.** Job 160 no LAB150 (fila dinâmica, commit `9c4d4db`, uma 4090, 6h20): o PPO v2 da
`b2` (`b2_tpl_ppo1_v2_s1`) e a `b2b` com a versão escolhida pela regra (v2 venceu: +2,31 contra +0,50
do v1 no template): as seeds 2 e 3 do PPO a partir da mesma imitação e o PPO do zero com `obs_v2`. Cada
run de 100M levou 94–95 min. O quarto run (+100M) falhou ao começar: o PyTorch não achou a GPU naquele
instante, e o job terminou com a fila vazia. Ele voltou para a fila (job 178).

**O que os números mostraram** (cuju, 64 partidas, última avaliação; × template com a ação mais provável):

| run | × IA | × template (média das 3 últimas) | chutes | 1º passo com × IA ≥ 6 |
|---|---|---|---|---|
| `b2_tpl_ppo1_v2_s1` (seed 1) | +7,50 | +2,31 (+2,68) | 55 | 73M |
| `b2b_ppo_v2_s2` | +7,59 | +2,23 (+2,19) | 62 | 58M |
| `b2b_ppo_v2_s3` | +8,00 | +2,70 (+2,76) | 64 | 63M |
| `b2b_zero_v2_s1` (PPO do zero, `obs_v2`) | +7,34 | +0,28 (+0,76) | 43 | 79M |
| `b1_agentes1` (PPO do zero, `obs_v1`) | +6,78 | −0,02 (+0,11) | 52 | 89M |
| `b2_tpl_ppo1_s1` (imitação v1 + PPO) | +6,77 | +0,50 (+0,81) | 64 | 58M |

- **A receita se repete:** as 3 seeds ficam a 0,47 gol uma da outra contra o template, abaixo de 0,5
  (a regra das seeds): paramos em 3.
- **O ganho é da imitação com `obs_v2`.** A `obs_v2` sozinha (PPO do zero) melhora um pouco (+0,3 a
  +0,8 contra o template, +7,3 contra a IA); imitar com a `obs_v1` também (+0,5); juntas, +2,2 a +2,7.
  A imitação v2 acerta 99% das ações do template, a v1 91%.

**Contra os outros agentes e os testes de adversário** (seed 1, cuju, anticongelamento v2;
`relatorio/dados/b2_imitacao/analise_v2.json`):

| adversário | saldo |
|---|---|
| `b1_gamma997` (4 jogadores), confronto 128 partidas | **+0,34** (IC 95% +0,06 a +0,61), 62V 29E 37D |
| `b1_agentes1`, confronto | +1,74 (IC +1,32 a +2,17) |
| `b2_tpl_ppo1_s1` (v1), confronto | +3,62 (IC +3,04 a +4,20) |
| estátuas / aleatório | +4,23 / +6,27 |
| IA 0,05 / 0,3 / 0,6 / 0,95 / 1,0 | +7,50 / +5,73 / +5,08 / +1,78 / +1,41 |

É o primeiro agente de 1 jogador a vencer o `b1_gamma997`. Contra ele, ainda chuta pouco (3 por
partida) e manda a bola pela linha de fundo 5,8 vezes: o defeito de generalização continua lá.

**Decisão.** A receita v2 é a candidata a campeã. Falta confirmar na arena (40+ partidas contra o
template; o Docker do Mac travou depois de o Mac dormir e precisa de um reinício do OrbStack). Próximo
no LAB150 (job 178): +100M da v2 com 1 jogador e as seeds 2 e 3 do PPO padrão; depois, a v2 com 4
jogadores (1→4), para responder 1 × 4 a partir do melhor agente.

**Liga com estátuas e time aleatório (04/11).** O ambiente de treino ganhou dois adversários,
`frac_estatua` (os 4 de linha deles parados) e `frac_aleatorio` (ações uniformes), no lote junto com
IA, template e self-play (`treino/ambiente.py`; miniatura na CPU ok; as estátuas se mexem em 3,6% dos
passos, só nos reposicionamentos de bola parada). A liga da `b3` passa a ser 40% self-play, 25%
template, 5% estátuas, 5% aleatório e 25% IA. Se o campeão for a receita v2, o +100M dela que já
está no job 178 é o controle da `b3`, que fica só com a liga.

## 2026-11-04 — Arena: a receita v2 vence o template por ~3 gols por partida

**O que foi rodado.** No Mac, na arena oficial (GRF original), os `final.pt` exportados com o
anticongelamento v2 (agora o padrão): as 3 seeds da receita v2, a v1, o `b1_agentes1` e o
`b1_gamma997`. Para cada um, `arena.check` (todos PASS, probe 100%) e 10 partidas contra a IA. Depois,
um torneio de 7 times (os 6 e o template, mais IA e `random` como âncoras), 20 partidas por par, e mais
40 partidas de cada seed da v2 contra o template, o `random` e as estátuas. Resultados em
`relatorio/arena/campeao/`.

**Torneio** (rating Bradley–Terry, IC 95%):

| # | time | rating | V-E-D |
|---|---|---|---|
| 1 | v2 seed 1 (`b2_tpl_ppo1_v2_s1`) | 1292 (1241–1365) | 114-17-29 |
| 2 | v2 seed 2 (`b2b_ppo_v2_s2`) | 1281 (1229–1341) | 108-25-27 |
| 3 | v2 seed 3 (`b2b_ppo_v2_s3`) | 1186 (1126–1249) | 95-15-50 |
| 4 | `b1_gamma997` (4 jogadores) | 1150 (1098–1225) | 76-39-45 |
| 5 | template | 1110 (1056–1176) | 78-19-63 |
| 6 | `b2_tpl_ppo1_s1` (v1) | 1110 (1062–1183) | 74-27-59 |
| 7 | `b1_agentes1` | 1052 (1004–1116) | 66-21-73 |
| 8 | IA (`builtin`) | 663 | |
| 9 | `random` | 157 | |

Saldo por partida das seeds da v2 contra o `b1_gamma997`: +0,55 / −0,30 / −1,50. O `b1_gamma997`
perde do template por 4,3 e compete com a v2: o ciclo continua.

**Contra o template, 60 partidas por seed** (as 20 do torneio e mais 40):

| seed | saldo por partida (IC 95%) | V-E-D |
|---|---|---|
| 1 | **+3,02 ± 0,81** | 48-4-8 |
| 2 | +2,60 ± 0,73 | 50-4-6 |
| 3 | +2,73 ± 0,78 | 47-5-8 |

Contra o `random`: 30V em 30 (98–0, 109–0, 119–0 em 10 partidas cada). Contra as estátuas: 28V 2E 0D.
Contra a IA: 30V em 30 (79–4, 78–6, 84–4).

**O que mostra.** É o primeiro agente nosso que vence o template na arena, e com folga: as 3 seeds,
com o intervalo inteiro acima de zero e a 0,42 gol uma da outra (a regra das seeds vale também na
arena). O cuju tinha previsto +2,2 a +2,7; a arena deu +2,6 a +3,0.

**Decisão (confirmada pelo Fred em 04/11).** Campeã: a seed 1 (`runs/b2_imitacao/b2_tpl_ppo1_v2_s1/final.pt`,
cópia versionada em `relatorio/dados/b2_imitacao/campeao_v2_s1.pt`; `runs/campeao.pt` aqui e no LAB150),
a de maior rating e a única que vence todos os adversários do torneio, inclusive o `b1_gamma997`. Pela
regra do projeto, um agente que vence o template no torneio da arena pode substituir o `my_team/`. A
`b3` (liga) parte dela; o número de jogadores sai do 1→1 × 1→4 do job 178.

**LAB150, 04/11 à tarde.** O job 178 (+100M da v2, 1→4, seeds do PPO padrão) falhou nos testes da placa
em 45 s: no PC `b4`, o único ligado, o PyTorch dá "CUDA unknown error" (provavelmente o mesmo defeito que
derrubou o último run do job 160 às 9h31 UTC). A `b3` entra na mesma fila, depois do 1→4:
`remoto/lab150/b3_pela_regra.sh` decide 1 ou 4 jogadores pelo confronto direto entre o 1→4 e o 1→1 (4 só
se o 1→4 vencer com IC 95% > 0) e roda a liga a partir do campeão, com 100M. Um vigia na máquina de
acesso reenvia o job de hora em hora até ele rodar de verdade.

## 2026-11-04 — O `my_team/` passa a ser o campeão

**O que mudou.** Pela regra do projeto (um agente substitui o `my_team/` quando vence o atual no
torneio da arena), a submissão deixa de ser o template do professor. Agora é a receita v2 seed 1
(`relatorio/dados/b2_imitacao/campeao_v2_s1.pt`), exportada com
`python -m treino.exportar relatorio/dados/b2_imitacao/campeao_v2_s1.pt --saida my_team --time anticuju`:
`agent.py` em numpy, `weights/politica.npz` e `probe.pkl` (0,6 MB no total), 1 jogador, determinístico
com o anticongelamento v2. O nome `anticuju` é provisório, e os membros continuam em aberto.

`arena.check my_team`: **PASS** (probe 200/200, 13–0 contra `random`, 5–2 contra `builtin`, `act` com
média de 0,06 ms e máximo de 1,2 ms; o limite é 20 ms de média).

O template foi para `experimentos/adversarios/template/` (também PASS), e os scripts que o usavam como
"o `my_team`" passaram a apontar para lá: `baterias/avaliar_arena.sh`, `experimentos/scripts/video_partida.sh`
e os comentários do exportador e da imitação.

## 2026-11-05 — Job 193: com 4 jogadores, o campeão vira o melhor agente; a liga caiu no início

**LAB150.** Depois da falha da GPU do PC `b4` (04/11), o reenvio automático tentou de hora em hora: 8
jobs (180 a 190) morreram em ~45 s com "CUDA unknown error". Na manhã de 05/11 o laboratório voltou
com 14 PCs, e o job 193 pegou a 4090 do `b6` às 07h53 (commit `4b20721`). A fila: o 1→1, o 1→4, a liga
`b3` e as seeds 2 e 3 do PPO padrão (`b1_ref`).

**O que foi rodado.** Dois runs de +100M a partir da receita v2 seed 1 (`b2_tpl_ppo1_v2_s1/final.pt`),
com 5 updates só do crítico (`baterias/b2b_imitacao.yml`): `b2b_v2_fase2_s1` (1 jogador, 1→1) e
`b2b_v2_1para4_s1` (4 jogadores, 1→4). Cada um levou ~1h30: 66–68 min de treino a ~25 mil passos/s e
~21 min de avaliação. Resultados em `runs/b2b_imitacao/` (trazidos por rsync).

**No cuju** (64 partidas por avaliação):

| run | contra a IA, 5M → 100M | contra o template, 5M → pico → 100M |
|---|---|---|
| 1→1 | +6,98 → +8,41 | +1,28 → +3,09 (89M) → +2,56 |
| 1→4 | +2,38 → +7,97 | +1,08 → +4,52 (89M) → +4,06 |

O 1→4 começa pior (ao assumir os 4 jogadores, cai de ~+7 para +2,4 contra a IA) e leva ~60M para
voltar, mas termina melhor contra o template. Confronto direto no cuju
(`runs/b2b_imitacao/confronto_1para4_x_fase2.json`): **1→4 × 1→1 = +2,32 (IC 95% +1,79 a +2,85)**,
91V 13E 24D em 128 partidas. Pela regra da fila (`remoto/lab150/b3_pela_regra.sh`), a liga usa 4 jogadores.

**Na arena** (`bash baterias/avaliar_arena.sh b2b ...`, com o campeão atual e o template; 20 partidas
por par; `relatorio/arena/b2b/`): os dois passam no `arena.check` (probe 100%, `act` de 0,05 e 0,13 ms)
e fazem 10V em 10 contra a IA (88–3 e 78–7).

| # | time | rating (IC 95%) | V-E-D |
|---|---|---|---|
| 1 | 1→4 (`b2b_v2_1para4_s1`) | **1552** (1470–1669) | 90-3-7 |
| 2 | 1→1 (`b2b_v2_fase2_s1`) | 1328 (1252–1416) | 69-6-25 |
| 3 | campeão (receita v2 s1, o `my_team/`) | 1233 (1161–1310) | 60-5-35 |
| 4 | template | 1131 (1060–1217) | 48-9-43 |
| 5 | IA (`builtin`) | 645 | |
| 6 | `random` | 111 | |

Saldo por partida (IC 95% por bootstrap, 20 partidas): o 1→4 vence o 1→1 por +2,85 (+1,70 a +3,95),
o campeão por **+3,80 (+2,85 a +4,70)** e o template por +2,90 (+1,80 a +3,95). O 1→1 vence o template
(+2,10) mas só empata com o campeão (+0,70, −0,55 a +1,75).

**O que mostra.** Mais 100M contra a IA quase não melhora o agente de 1 jogador; passar a controlar os
4 melhora muito, a ponto de o intervalo de rating do 1→4 não encostar no de nenhum outro time. É o
inverso do que a `b1` mostrou do zero (lá o PPO com 4 jogadores perdia do template): partindo de uma
política que já sabe jogar (a imitação do template), controlar os 4 vale a pena. Uma seed só.

**A liga caiu no início.** O `b3_liga_s1` morreu no init em 0 min: o `b3_selfplay.yml` foi escrito
quando o campeão era o v0 e não pedia `obs_versao: 2` ("init com dim_obs=141 mas obs_versao=1"). A fila
seguiu para o `b1_ref`. Correção: `obs_versao: 2` e `aquecer_critico: 5` (como os controles da `b2b`) no
YAML (commit `1a5cbee`) e uma linha explícita no `~/fila/fila.txt` do lab (miniatura na CPU passou). A
liga roda no mesmo job, depois do `b1_ref`; o controle dela é o próprio 1→4 (mesmo ponto de partida e
orçamento, só contra a IA).

**Decisão (confirmada pelo Fred em 05/11).** Campeão: o 1→4 (`runs/b2b_imitacao/b2b_v2_1para4_s1/final.pt`,
cópia versionada em `relatorio/dados/b2b_imitacao/campeao_1para4_s1.pt`), que cumpre a regra (vence o
campeão com IC 95% > 0 e vence o template na arena). Antes de afirmar no relatório que 4 jogadores
vencem 1, faltam as seeds 2 e 3 do 1→4: entraram na fila do job 193, depois da liga, cada uma partindo
da seed correspondente da receita v2 (`b2b_v2_1para4_s2` e `_s3`, commit `f7bb688`). No LAB150, o
`runs/campeao.pt` continua sendo a receita v2 até a liga terminar, porque é o ponto de partida dela e
do controle.

## 2026-11-05 — O `my_team/` passa a ser o 1→4

**O que mudou.** A submissão passa a ser o 1→4 exportado
(`python -m treino.exportar relatorio/dados/b2b_imitacao/campeao_1para4_s1.pt --saida my_team --time anticuju`):
**4 jogadores controlados**, determinístico, com o anticongelamento v2; 1,0 MB. `runs/campeao.pt` no Mac
também passou a ser ele (a receita v2 ficou em `runs/campeao_v2_s1.pt` e em
`relatorio/dados/b2_imitacao/campeao_v2_s1.pt`).

`arena.check my_team`: **PASS** (probe 800/800, 11–0 contra `random`, 6–0 contra `builtin`, `act` com
média de 0,12 ms para os 4 jogadores e máximo de 0,7 ms; o limite é 20 ms de média).

**Vídeos** (`relatorio/video/campeao_1para4_x_template/`, fora do git). Gravadas 12 partidas contra o
template: **12V em 12, 102–41**. Para ter uma derrota, rejogamos a seed de uma do torneio (template 5–3)
pela biblioteca da arena (`play_specs(..., seed=)`): sem render, o placar se repetiu (5–3); com o vídeo,
a partida divergiu, mas ainda foi derrota (5–6).

## 2026-11-05 — Varredura de dificuldade: o enxame do 1→4 sofre mais contra a IA forte

**Motivo.** Nos vídeos do 1→4 contra o template, o Fred viu os 4 jogadores correndo juntos atrás da
bola e o time com dificuldade para voltar nos contra-ataques; a hipótese dele é que um adversário que
toque a bola puna esse enxame. As métricas confirmam o enxame: contra o template, 3 ou mais dos nossos
ficam a menos de 10 m da bola em 50% do tempo (11% no 1→1), e o zagueiro (j4) sobe de x = −0,18 para
−0,01 (a amplitude entre os papéis cai de 0,15 para 0,09: os 4 fazem a mesma coisa). O adversário mais
forte que temos à mão é a IA do jogo em dificuldade alta.

**O que foi rodado.** No Mac, `python -m treino.avaliacao <pt> --partidas 64 --parado-max 30
--parado-modo template --dificuldade 0.05 0.3 0.6 0.95 1.0` (a dificuldade é a do time adversário; os
nossos jogadores de IA ficam em 0,05, como no torneio), para o 1→4, o 1→1, o campeão anterior (receita
v2 s1) e o `b1_gamma997` (4 jogadores do zero). ~5 min, os 4 em paralelo. Resultados em
`relatorio/dados/b2b_imitacao/varredura_*.json`.

| IA adversária | 1→4 | 1→1 | receita v2 s1 | `b1_gamma997` |
|---|---|---|---|---|
| 0,05 | +7,95 (8,52–0,56) | +8,41 (8,88–0,47) | +7,50 | +2,97 |
| 0,3 | +5,36 (6,19–0,83) | +6,19 (6,72–0,53) | +5,73 | +1,34 |
| 0,6 | +5,16 (6,17–1,02) | +5,91 (6,72–0,81) | +5,08 | −0,05 |
| 0,95 | +3,05 (4,23–1,19) | +3,28 (4,03–0,75) | +1,78 | −0,16 |
| 1,0 | **+2,75 ± 0,47** (4,11–1,36), 58V 2E 4D | **+2,91 ± 0,44** (3,83–0,92), 59V 3E 2D | +1,41 ± 0,40 | −0,03 ± 0,42 |

Saldo por partida (gols pró–contra), 64 partidas por ponto; ± é o IC 95%.

**O que mostra.** A hipótese se confirma em parte: contra a IA forte, o 1→4 sofre **~50% mais gols**
que o 1→1 (1,19 contra 0,75 em 0,95; 1,36 contra 0,92 em 1,0; em 0,05 a diferença é só 0,09), e perde
4 partidas contra 2. Ele compensa marcando mais, e o saldo empata. Ou seja, a vantagem de +2,85 do 1→4
sobre o 1→1 na arena é contra adversários parecidos com os nossos (que correm para a bola), não contra
um time melhor. O enxame se mantém em todas as dificuldades (28–33%). Os dois +100M melhoram muito o
campeão anterior contra a IA forte (+1,41 → +2,75 / +2,91). O `b1_gamma997` (4 jogadores do zero) é o
oposto do enxame (0,03): o zagueiro fica em x = +0,30, e ele empata com a IA a partir de 0,6.

**Decisão.** O 1→4 continua campeão (vence o 1→1, o campeão anterior e o template na arena, e empata
com o 1→1 contra a IA forte). O teste da defesa é a liga, que treina contra adversários que
contra-atacam (25% template, 40% self-play). Se ela não ensinar a voltar, o caminho é a `obs_v3`
(companheiros relativos) e a `b6` (papéis).

## 2026-11-05 — Fim do job 193: a liga vence todos os nossos agentes por ~8 gols, mas quase empata com a IA forte

**O que rodou.** O job 193 terminou às 19h10 (11h20 no PC `b6`), todos os runs `ok`: as seeds 2 e 3
do PPO padrão (`b1_ref`, 94 min cada), a liga `b3_liga_s1` (103 min, 22,8 mil passos/s) e as seeds 2 e
3 do 1→4 (95 min cada). Trazidos por rsync. No Mac, o torneio de `relatorio/arena/b2b/` foi retomado com
os 3 times novos (420 partidas novas, 20 por par, ~20 min), e a varredura de dificuldade rodou para eles
(`relatorio/dados/b2b_imitacao/varredura_{liga,1para4_s2,1para4_s3}.json`).

**No cuju (última avaliação, 64 partidas):**

| run | contra a IA 0,05 | contra o template | enxame |
|---|---|---|---|
| 1→4 s1 / s2 / s3 | +7,97 / +9,12 / +9,28 | +4,06 / +3,83 / +4,62 | 0,33 / 0,31 / 0,31 |
| liga | +3,20 | **+9,19** | 0,56 |
| `b1_ref` s1 / s2 / s3 (PPO padrão) | — / +0,77 / +0,53 | — / −3,53 / −4,20 | 0,03 |

As 3 seeds do 1→4 ficam a 0,79 gol uma da outra contra o template: acima de ~0,5, a regra das seeds
pede a 4ª e a 5ª (job 199).

**Na arena** (Bradley–Terry, IC 95%; 20 partidas por par):

| # | time | rating |
|---|---|---|
| 1 | **liga** | **1872** (1726–2093) |
| 2 | 1→4 s3 | 1257 (1192–1331) |
| 3 | 1→4 s1 (o `my_team/`) | 1214 (1152–1281) |
| 4 | 1→4 s2 | 1149 (1085–1217) |
| 5 | 1→1 | 1118 |
| 6 | campeão anterior (receita v2 s1) | 1103 |
| 7 | template | 901 |

A liga vence **todas** as 20 partidas contra o 1→4 s1 (+8,00, IC +6,90 a +9,15), o template (+9,55) e
o campeão anterior (+7,25). Entre as seeds do 1→4, a s1 perde das outras duas (−1,00 contra a s2 e −0,85
contra a s3; os dois IC encostam no zero).

**Contra a IA do jogo** (saldo por partida, 64 partidas):

| IA adversária | liga | 1→4 s1 | 1→4 s2 | 1→4 s3 | 1→1 s1 |
|---|---|---|---|---|---|
| 0,05 | +3,20 (3,7–0,48) | +7,95 | +9,12 | +9,28 | +8,41 |
| 0,6 | +1,88 | +5,16 | +8,02 | +7,53 | +5,91 |
| 1,0 | **+0,66** (1,4–0,70) | +2,75 (4,1–1,36) | +4,80 (5,5–0,70) | **+5,39** (6,3–0,94) | +2,91 |

**O que mostra.** A liga é o caso mais forte de não transitividade até aqui: massacra todos os times da
nossa família (os agentes que correm para a bola e o template, que ela enfrentou no treino), mas contra
a IA forte quase empata, porque marca pouco (1,4 gol). Sofre pouco (0,70, metade do 1→4 s1), mas o
enxame ficou ainda maior (54–56% em todas as dificuldades). Ou seja, ela aprendeu a vencer o nosso estilo
de jogo, não a jogar melhor em geral. O torneio de verdade é contra times de outras equipes, que não
sabemos de que família são. O 1→4 s3 é o mais equilibrado: 2º na arena e o melhor contra a IA em todas
as dificuldades. O PPO padrão (`b1_ref`), agora com 3 seeds, perde do template por 3,5 a 4,2 gols.

**Decisão (pendente com o Fred).** O `my_team/` continua o 1→4 s1 por enquanto. As candidatas são a liga
(domina a nossa família) e o 1→4 s3 (o mais robusto contra a IA). O job 199 (1→1 s2/s3 e as seeds 4 e 5
da receita) segue no lab.

## 2026-11-07 — Job 199 (seeds) e o estilo da liga; `b3b_adversarios` preparada

**Job 199** (05/11 19h45 a 06/11 04h55, PC `e6`, todos `ok`, 91–94 min por run; YAML em
`baterias/b2b_imitacao.yml`): as seeds 2 e 3 do 1→1 e a receita inteira com as seeds 4 e 5 (fase 1 com
1 jogador e o 1→4 a partir dela). Contra o template, no cuju (última avaliação):

| receita | s1 | s2 | s3 | s4 | s5 | média |
|---|---|---|---|---|---|---|
| receita v2 (fase 1, 1 jogador) | +2,31 | +2,23 | +2,70 | +2,66 | +2,91 | +2,56 |
| 1→1 (+100M com 1) | +2,56 | +3,31 | +4,19 | | | +3,35 |
| 1→4 (+100M com 4) | +4,06 | +3,83 | +4,62 | +5,22 | +4,45 | **+4,44** |

O 1→4 vence o 1→1 nos 3 pares de seeds (+1,50, +0,52, +0,43). Contra a IA 0,05, o 1→4 fica entre +7,97
e +9,44. A arena e a varredura das seeds novas estão rodando no Mac.

**O estilo da liga.** Confronto no cuju contra o 1→4 s1 (`relatorio/dados/b2b_imitacao/confronto_liga_x_1para4_s1.json`):
+7,39 (IC +6,93 a +7,85), 128V em 128. Métricas do confronto (liga × 1→4): posse 45% × 19%; posse média
5,1 s × 2,2 s; com a bola no pé do adversário, um jogador da liga a < 2 m em 48% do tempo (× 17%); 3,0
jogadores perto da bola (× 2,1), 6,6 m entre companheiros; os 4 jogadores em x = +0,05 a +0,08 (o 1→4 em
−0,06 a −0,10); 87 chutes por partida × 5,7. Ações na arena: mais "para a frente" (30,6% × 22,5%), sprint
(3,7% × 0) e menos chutão (passe longo 1,7% × 7,0%; alto 1,0% × 3,9%). É uma **pressão alta em bloco**:
sobe compacta, cerca o dono da bola e fica com ela. Contra a IA não funciona: a IA espalha os jogadores
(20 m entre eles) e segura a bola ~12 s, a liga só chega a < 2 m em 8% das posses dela, tem 27% da posse
e marca 3,7. Ela aprendeu a vencer a nossa família, não a jogar melhor em geral (leitura do Fred).
Vídeos da liga contra o 1→4 em `relatorio/video/liga_x_1para4_s1/` (fora do git).

**Decisão.** Treinar contra a própria família especializa. Próxima bateria, só de configuração:
`baterias/b3b_adversarios.yml`, a partir do 1→4 s3 (o melhor na arena e contra a IA 1,0 até aqui):
controle (só a IA 0,05), IA difícil (0,05 / 0,3 / 0,6 / 1,0 no mesmo lote) e liga equilibrada (55% IA
nessas dificuldades, 20% self-play, 15% template, 5% estátuas, 5% aleatório), 100M cada. Miniatura na
CPU da liga equilibrada passou. Critério: melhorar contra a IA 1,0 sem perder para o ponto de partida na
arena.

## 2026-11-07 — Arena e varredura das 5 seeds do 1→4: a s4 lidera a arena, a s3 é a melhor contra a IA forte

**O que rodou.** No Mac, o torneio de `relatorio/arena/b2b/` com as seeds 4 e 5 do 1→4 e as 2 e 3 do
1→1 (840 partidas novas, 20 por par, ~50 min; todos PASS e 10V em 10 contra a IA), e a varredura de
dificuldade deles (`relatorio/dados/b2b_imitacao/varredura_{1para4_s4,1para4_s5,1para1_s2,1para1_s3}.json`).

| time | rating arena (IC 95%) | IA 0,05 | IA 0,6 | IA 1,0 |
|---|---|---|---|---|
| liga | 1944 (1819–2141) | +3,20 | +1,88 | +0,66 |
| 1→4 s4 | **1299** (1255–1348) | +8,06 | +5,61 | +2,95 |
| 1→4 s3 | 1209 (1162–1257) | +9,28 | +7,53 | **+5,39** |
| 1→1 s3 | 1183 | +8,39 | +5,97 | +3,75 |
| 1→4 s1 (o `my_team/`) | 1175 | +7,95 | +5,16 | +2,75 |
| 1→1 s2 | 1137 | +8,66 | +5,80 | +2,20 |
| 1→4 s5 | 1074 | +9,47 | +7,98 | +4,56 |
| 1→4 s2 | 1056 | +9,12 | +8,02 | +4,80 |
| 1→1 s1 | 1018 | +8,41 | +5,91 | +2,91 |
| campeão anterior | 1010 | +7,50 | +5,08 | +1,41 |
| template | 784 | | | |

Confrontos: a s4 vence a s3 por +1,20 (IC +0,25 a +2,05) e o template por +4,90 (19V 1E). A s5 vence o
template por +4,95 (20V) mas perde da s3 (−4,05) e da s4 (−5,55): seeds da mesma receita com estilos que
se anulam. Contra a IA 1,0, a média do 1→4 é +4,09 (5 seeds, +2,75 a +5,39) e a do 1→1 +2,95 (3 seeds).

**O que mostra.** De novo, a ordem na arena (a nossa família) não é a ordem contra a IA: a s4 lidera a
arena e é das mais fracas contra a IA 1,0; a s3 é a 2ª do 1→4 na arena e a melhor contra a IA. A
dispersão entre seeds é grande (contra a IA 1,0, de +2,75 a +5,39; dentro do 1→4, confrontos de até 5
gols): uma seed só não decide nada.

**Decisão.** O `b3b_adversarios` (job 219, esperando PC) segue a partir da s3, a mais robusta contra a
IA, que é o que a bateria mede. **O `my_team/` passa a ser o 1→4 s3** (decisão do Fred, 07/11): a mais
robusta contra a IA forte e a 2ª do 1→4 na arena, porque não sabemos como as outras equipes jogam. Na
arena ela vence o template por +3,50, o 1→4 s1 (o `my_team/` anterior) por +0,85 e a receita v2 s1 por
+1,60 (20 partidas por par). Exportada de `runs/b2b_imitacao/b2b_v2_1para4_s3/final.pt` (os mesmos pesos
do torneio), `arena.check` PASS (probe 800/800, 15–1 contra `builtin`, `act` 0,12 ms); cópia em
`relatorio/dados/b2b_imitacao/campeao_1para4_s3.pt`.

## 2026-11-07 — Diagnósticos da rede do `my_team`: a 2ª camada do ator está saturada; jogar na direita não é um problema nosso

Motivo: ideias da turma (quinta, 05/11) sobre neurônios mortos e sobre jogar "espelhado".

**A rede.** É uma MLP. Ator e crítico são separados, cada um com 2 camadas de 256 (tanh), sobre a
`obs_v2` (141, normalizada). O ator tem 107.027 parâmetros e é o que vai na submissão. O crítico tem
102.401 e só existe no treino. No `arena.check` o `act` dos 4 jogadores leva 0,12 ms (máximo 0,4 ms),
contra o limite de 20 ms de média: a folga é de ~160×.

**Saturação** (tanh não "morre" como ReLU; o equivalente é \|h\| ≈ 1, onde o gradiente 1 − h² some).
Medida nas 800 observações do probe (2 trechos de partida, amostra pequena):

| checkpoint | ator, camada 2: ativações com \|h\| > 0,99 | gradiente médio que passa (1 − h²) | neurônios saturados > 50% do tempo |
|---|---|---|---|
| imitação v2 (`b2_tpl_bc1_v2/bc.pt`) | 67% | 0,13 | 235/256 |
| 1→4 s3 (`my_team/`) | 76% | 0,09 | 252/256 |

A camada 1 do ator e as duas do crítico estão saudáveis (nenhum neurônio saturado mais de 95% do tempo
nem constante). A saturação nasce na imitação (99% de acerto empurra os logits) e cresce com o PPO. A
política funciona (a s3 subiu +100M em cima disso), mas as camadas de baixo do ator recebem ~9% do
gradiente: é o que a literatura chama de perda de plasticidade (Sokar et al. 2023; Lyle et al. 2023), e
pesa nas fases longas que vêm (liga, memória).

**Esquerda × direita** (1.560 partidas do torneio de `relatorio/arena/b2b/`). Os nossos 9 agentes vão
melhor na esquerda: +2,24 contra +1,85, diferença +0,39 ± 0,24. Mas o template, o `builtin` e o
`random` também (o time da esquerda faz +0,17 ± 0,16 no geral). É do motor ou do sorteio, não da rede.

**Decisão.** Nada muda no `my_team/`. A saturação vira hipótese para o próximo treino longo (medir em
rollouts de verdade e testar um remédio, como ReLU com LayerNorm ou reinicializar os neurônios
saturados). O espelho de cima para baixo (y → −y, com as direções das ações trocadas) ainda não foi
testado.

## 2026-11-07 — Espelho de cima para baixo: a s3 vence a IA atacando 97% pelo lado de baixo

Motivo: a turma comentou que, jogando "espelhado", a rede nem sempre era tão boa quanto parecia. A
leitura testada: refletir o campo de cima para baixo (y → −y).

**Como.** `teams/espelho_s3` é a s3 (o `my_team/`) com um invólucro. Ele espelha a observação bruta
(posições, velocidades, bola e `sticky_actions`) e devolve a ação espelhada (cima ↔ baixo). No cuju, é o
`treino.avaliacao --espelho` (`treino/espelho.py`), que dá as mesmas ações do invólucro em 800/800
observações do probe. Conferências:
- espelhar duas vezes dá o original;
- o template, simétrico por construção, decide igual em 800/800 observações;
- a s3 decide igual em só 166/400 passos.

| saldo por partida | s3 | s3 espelhada |
|---|---|---|
| arena, contra o `builtin` (40 partidas, IC 95%) | **+9,47 ± 0,73** (40V 0E 0D) | **+0,30 ± 0,40** (17V 12E 11D) |
| arena, contra o template | +3,52 ± 0,79 | +4,03 ± 0,80 |
| arena, contra o `random` | +10,70 | +10,45 |
| arena, s3 espelhada contra a s3 | | −0,28 ± 0,74 |
| cuju, IA 0,05 (64 partidas) | +9,28 | +0,59 |
| cuju, IA 0,6 | +7,53 | −0,33 |
| cuju, IA 1,0 | **+5,39** | **−0,59** |

(Arena: `relatorio/arena/espelho/torneio/`. Cuju: `relatorio/dados/b2b_imitacao/varredura_1para4_s3_espelho.json`.)

**Por quê.** Medido em 32 partidas contra a IA 0,05 no cuju, a s3 conduz a bola no terço final 97% do
tempo pelo lado de baixo (y > 0), e 97% dos gols saem de lá. Espelhada, ataca 96% por cima e faz 60 gols
em vez de 316. O jogo só deixa de ser simétrico por causa do cenário. A IA de cada time tem GK, RM, CF,
LB e CB (`5_vs_5.py`: CB a y = +0,1, LB a y = −0,1, RM do lado do CB e CF do lado do LB). Com a
observação do adversário virada em 180°, o nosso lado de baixo tem o LB e o CF deles. Um centroavante
não volta para defender, então ali fica um defensor só. Contra o template, que não defende por posição,
o lado não importa.

**O que mostra.** Todo o saldo da s3 contra a IA, inclusive o +5,39 contra a IA 1,0 que a escolheu
para o `my_team/`, vem de atacar sempre o mesmo flanco da formação da IA. É uma exploração desse
adversário, não uma habilidade geral. Times treinados (os das outras equipes) não têm esse buraco fixo.

**Decisão.** O `my_team/` fica: contra o template, que é a referência fora da IA, o espelho não muda
nada. Hipóteses que saem daqui:
- **espelhar metade do lote no treino** (data augmentation de graça). No mundo espelhado o buraco da IA
  muda de lado, então a rede tem de aprender a achar o lado fraco olhando a defesa, em vez de decorar
  um flanco;
- **o critério de "robusto contra a IA" tem de incluir o espelho:** a varredura de dificuldade sozinha
  premia quem decorou o flanco;
- rodar o espelho na liga e nas outras seeds do 1→4.

## 2026-11-07 — Adversários externos (GRF MARL): os 9 vencem a s3 e a liga

Motivo: a turma conhece as políticas pré-treinadas do GRF_MARL (github.com/jidiai/GRF_MARL), e algumas
equipes devem usá-las como base. A pergunta: onde estamos contra redes de fora?

**Como.** O `experimentos/adversarios/grf_marl/montar.py` baixa os 9 modelos 5 contra 5 do repositório
(commit `6cf67a5`) e monta cada um como pasta de submissão em `teams/grf_<nome>/`, fora do git.
- Os pesos saem do `actor.pt` sem executar o pickle (unpickler restrito).
- O `agent_grf.py` é o codificador de observação e a máscara de ações deles, copiados para numpy (Apache 2.0).
- São MLPs ReLU 256-128-64 (128-64 no `defense_v3`), com LayerNorm na entrada.
- Há dois codificadores: 133 entradas (`3-1_*`, `defense_v3`) e 192 (`GKBug_*`, `PassingMain_*`, com
  impedimento e estado da partida).
- Todos controlam 4 jogadores e passam no `arena.check` (sem probe), a ~1 ms por `act`.

Torneio na arena com 10 partidas por par, 910 partidas no total (`relatorio/arena/grf_marl/torneio/`):

| # | time | rating (IC 95%) | saldo da s3 contra ele |
|---|---|---|---|
| 1 | `GKBug_v0` | 1301 (1237–1368) | −3,7 |
| 2 | `GKBug_v1` | 1256 | −3,0 |
| 3 | `GKBug_v3` | 1172 | −4,1 |
| 4 | `PassingMain_v2` | 1155 | −4,2 |
| 5 | `defense_v3` | 1151 | **−8,5** |
| 6 | `3-1_LongPass` | 1131 | −3,7 |
| 7 | `GKBug_v2` | 1096 | −1,4 |
| 8 | liga (`b3_liga_s1`) | 964 | −9,2 |
| 9 | `PassingMain_v1` | 948 | −1,4 |
| 10 | template | 877 | +4,6 |
| 11 | **s3 (`my_team/`)** | **848 (786–906)** | — |
| 12 | `3-1_formation` | 837 | −0,5 |
| 13 | `builtin` | 814 | +8,2 |

**O que mostra.** O `my_team/` só vence o template, o `builtin` e o `random`, e perde de todas as redes
de fora. A liga vai um pouco melhor (8ª), mas também perde dos 9. O nosso rating vinha de uma família
(os nossos agentes, o template e a IA) que não contém nenhum desses estilos. Junto com o espelho: a
nossa força era específica dos adversários do treino.

**Decisão.** Os adversários do GRF MARL entram no treino, como pool fixo da liga. O cuju expõe no lote
todos os campos que o codificador deles usa (papéis, cansaço, cartões, impedimento), então dá para
portar o codificador para torch. Até lá, eles são a régua da arena: um agente novo só substitui o
`my_team/` se subir neste torneio.

## 2026-11-07 — cuju 0.2.0 e o GRF MARL dentro do treino; `b4_destilacao` preparada

**cuju 0.2.0** (lançado hoje): um renderizador 3D no navegador (`cuju render serve`), gravação de partidas
(`cuju.render.Recorder`) e partidas entre pastas no formato do Kaggle. O changelog diz que, com as
opções padrão, as saídas são as da 0.1.0 bit a bit. Conferido no Mac: 8 partidas inteiras da s3 contra a
IA (seed 777) dão os mesmos placares e o mesmo hash de posições e ações nas duas versões. O `cuju.check`
passa (24/24 na CPU), e o `treino.testes` também. O `requirements-treino.txt` passa a fixar a 0.2.0. O
LAB150 fica na 0.1.0 até o job 219 acabar (mesmas saídas). Gravações:
`experimentos/scripts/gravar_partida.py` (a s3 fez 8–1 contra a IA e 1–4 contra o `GKBug_v0`).

**O GRF MARL dentro do treino.**
- **Em lote:** o `treino/grf_marl.py` é o codificador e a máscara deles em torch, vetorizado. Contra a
  versão numpy da arena, dá a mesma ação em 100% de 48.016 passos de partidas inteiras, nos três
  professores (`GKBug_v0`, `PassingMain_v2`, `defense_v3`), com a memória do impedimento.
- **Como adversário:**
  - no lote do treino: `frac_grf` + `adversarios_grf`, o lote dividido entre as pastas;
  - na avaliação: `treino.avaliacao --adversario teams/grf_<nome>`, e `avaliar_grf` no treino, com
    `criterio_melhor: grf`.
  - No cuju, a s3 perde do `GKBug_v0` por −4,59 ± 0,64 (32 partidas); na arena foi −3,7 (10 partidas).
- **Como professor (`professor`, `destilar_passos`):**
  - a loss é KL(professor ‖ aluno) nos estados que o aluno visita, mais o crítico;
  - com DAgger: com probabilidade que cai de `dagger_ini` a zero na metade da fase, a partida joga a ação
    do professor;
  - nas partidas espelhadas, o alvo é a distribuição do professor refletida;
  - depois vem o PPO com `kl_prof` decaindo em `kl_prof_passos`.

Miniaturas na CPU, sem W&B: destilação, PPO com KL para o professor e um run com as opções padrão
(regressão) rodam de ponta a ponta. Em 32 mil passos, o acerto do aluno em partidas novas é de 31–35%,
jogue o aluno ou o professor. O acerto do log do treino (46%) é medido no próprio lote e sai otimista.

**Decisão.** `baterias/b4_destilacao.yml`: dois alunos, o `GKBug_v0` (bug do goleiro, 1º no torneio) e o
`PassingMain_v2` (passes, 4º).
- Fase 1: 50M de destilação, metade das partidas contra os 9 do GRF MARL.
- Fase 2: 100M de PPO com KL para o professor caindo em 20M, metade espelhada, e a liga com 40% de GRF
  MARL, 10% de template e a IA em 4 dificuldades.
- Critério: subir no torneio da arena contra o GRF MARL.
- Na fila do job 219 depois da `b3c`, com o `montar.py` antes (o lab baixa os pesos).

## 2026-11-07 — `b3b_adversarios` (seed 1): só a liga equilibrada melhora sem perder para o ponto de partida; o ganho contra a IA é o flanco

**O que rodou.** Job 219 no LAB150 (PC c4, RTX 4090), commit `b665371`. São 3 runs de 100M a partir da
s3 do 1→4 (`baterias/b3b_adversarios.yml`). Cada um levou ~65 min de treino e ~21 min de avaliação,
a 24,6–25,9 mil passos/s, e terminaram às 18h45, 20h15 e 21h55.

**Como foi medido:**
- arena no Mac: torneio com 20 partidas por par, contra a s3 (o ponto de partida), a liga `b3_liga_s1`
  e o template (`relatorio/arena/b3b/`);
- torneio contra o GRF MARL, 10 partidas por par (`relatorio/arena/grf_marl/`);
- varredura no cuju, 64 partidas por dificuldade, com e sem espelho
  (`relatorio/dados/b3b_adversarios/`).

| run | IA 1,0 | IA 1,0 espelhada | rating arena | × s3 | × template | × liga | GRF MARL: rating (saldo × os 9) |
|---|---|---|---|---|---|---|---|
| s3 (ponto de partida) | +5,39 | −0,59 | 1202 | — | +4,00 | −8,65 | 880 (−3,39) |
| controle (IA 0,05) | +6,17 | −0,14 | 1018 | −1,80 | +3,25 | −8,25 | 805 (−3,87) |
| IA difícil (4 dificuldades) | +9,38 | +0,45 | 1013 | −2,15 | +4,80 | −7,20 | 805 (−3,72) |
| liga equilibrada | +6,19 | −0,55 | 1745 | +5,50 | +10,35 | −3,50 | 1014 (−2,71) |
| liga (`b3_liga_s1`) | +0,66 | −0,14 | 2260 | +8,65 | +9,95 | — | 1053 (−1,94) |

**O que os números mostram:**
- **IA difícil:** foi o maior ganho contra a IA 1,0 (+5,39 → +9,38). Mas perde do ponto de partida na
  arena (−2,15) e reprova no critério. Espelhada, cai para +0,45: o ganho é o flanco de baixo,
  aprofundado.
- **Controle:** também perde da s3 (−1,80). Mais 100M só contra a IA 0,05 não ajudam na arena.
- **Liga equilibrada:** é a única que passa no critério. Faz +6,19 contra a IA 1,0, vence a s3 por
  +5,50 e o template por +10,35, e 10 em 10 contra o `builtin`. Perde da liga por −3,50; a s3 perdia
  por −8,65. O self-play (20%) e o template (15%) no lote seguraram o estilo contra a nossa família.
- **Espelho:** espelhados, os três caem para perto de zero contra a IA (−0,55 a +0,45), como a s3.
  Nenhum aprendeu a achar o lado fraco olhando a defesa, e é isso que a `b3c_espelho` testa.
- **GRF MARL:** o torneio ganhou os 3 braços (17 times, 1360 partidas), e os ratings de todos se mexem um
  pouco (a s3 foi de 848 para 880).
  - A liga equilibrada sobe para 9º (1014, IC 968–1066), acima da s3 (880, IC 831–931). É a única das
    nossas que vence algum deles: o `3-1_formation` por +0,4 e o `PassingMain_v1` por +0,3, empates na
    prática.
  - O controle e a IA difícil caem para 805, abaixo do template (831). Treinar só contra a IA piorou
    contra times de outro estilo.
  - A liga continua a melhor das nossas contra eles: 1053, −1,94 gol por partida.
- **Contra os times fracos:** contra `random`, `builtin` e o template, a liga, a liga equilibrada e a s3
  vencem quase todas as partidas nos dois torneios (a liga empatou 2 de 30 com o `builtin`).

**Isso revê o motivo do `my_team/` de 07/11.** A s3 foi escolhida por ser a mais robusta contra a IA
forte, porque não sabemos como as outras equipes jogam. Na época, a liga parecia ter aprendido só a
vencer a nossa família. Os dois apoios caíram:
- contra a IA 1,0 espelhada, a s3 faz −0,59 e a liga −0,14;
- contra o GRF MARL, que é de fora da nossa família, a liga é a melhor das nossas (1053 contra 880 da
  s3), e na arena ela vence a s3 por +8,65.

**Decisão.**
- **O `my_team/` passa a ser a liga `b3_liga_s1`** (decisão do Fred, 08/11). Ela é a melhor na arena e
  contra o GRF MARL, e empata com as outras na IA espelhada.
- Exportada de `runs/b3_selfplay/b3_liga_s1/final.pt`, com os mesmos pesos do torneio.
- `arena.check` PASS: probe 800/800, 13–0 contra `random`, 6–0 contra `builtin`, `act` 0,12 ms.
- Cópia em `relatorio/dados/b3_selfplay/campeao_liga_s1.pt`.
- A IA difícil e o controle saem da corrida. A liga equilibrada fica como candidata: a seed 2 dela e a
  `b3c` dizem se o espelho a ajuda.

## 2026-11-08 — Ideias da turma ainda sem código: memória em várias escalas e principal com exploiter

Motivo: da conversa da turma (05/11) saíram cinco ideias. Três já viraram teste: neurônios saturados,
espelho e GRF MARL (entradas de 07/11). As outras duas ainda não têm código e ficam aqui para a revisão e
para a seção 4 do relatório.

**Memória para reconhecer o adversário** (ideia do Fred). Hoje a rede vê só o passo atual.
- **O que entra na observação:** médias de ~20–30 features (adversários, bola, posse) em janelas que
  dobram: o último passo, 2–8, 8–16, e assim por diante, até ~512 passos (~51 s), 8 blocos. Uma
  alternativa mais barata são médias exponenciais com taxas que dobram.
- **Partida do checkpoint:** os pesos novos da 1ª camada começam em zero, então a rede começa igual ao
  checkpoint de onde parte.
- **Cabeça auxiliar:** prevê contra quem é a partida. O ambiente sabe qual adversário cada partida
  enfrenta (cada um dos 9 do GRF MARL, a IA, o template, o self-play), então o rótulo sai de graça.
- **Na submissão:** o estado da memória vai dentro do `agent.py` e zera no `reset()`. São somas por
  passo, longe dos 20 ms.
- **Teste:** só faz sentido com adversários de estilos diferentes no lote, que é o que a `b4` traz. O
  teste é um braço da fase 2 da `b4`: PPO com e sem memória, a partir do mesmo aluno.

**Principal com exploiter** (como o AlphaStar). Uma segunda rede treina só para vencer a principal, e a
principal joga contra ela uma partida a cada duas. O objetivo é fechar os buracos que o exploiter acha sem
a principal virar especialista contra a liga inteira. O custo é dobrar o treino de uma fase.

**Ordem combinada** (do mais barato ao mais caro):
1. espelho: feito, `b3c` na fila;
2. GRF MARL: feito, `b4` na fila;
3. memória;
4. exploiter.

## 2026-11-08 — `b3b` seed 2 e `b3c_espelho`: a seed 2 repete a 1; espelhar o treino corrige o flanco, mas não sobe na arena

**O que rodou.** Job 219 no LAB150 (PC c4, RTX 4090), na fila da seed 1. São 5 runs de 100M a partir
da s3 do 1→4, entre 21h55 de 07/11 e 05h39 de 08/11:
- as seeds 2 da `b3b_adversarios` (commit `a676a28`);
- os 2 braços da `b3c_espelho` (commit `03b0b68`), que repetem o controle e a IA difícil com metade das
  partidas espelhadas (`frac_espelho: 0.5`).

Cada um levou ~65 min de treino e ~21 min de avaliação, a 24,7–25,8 mil passos/s. A medição foi a mesma
da seed 1:
- arena com 20 partidas por par (`relatorio/arena/b3b/`, `relatorio/arena/b3c/`);
- GRF MARL com 10 partidas por par, agora com 27 times (`relatorio/arena/grf_marl/`);
- varredura no cuju (`relatorio/dados/b3b_adversarios/`, `relatorio/dados/b3c_espelho/`).

| run | IA 1,0 | IA 1,0 espelhada | × s3 | × liga | × template | GRF MARL: rating (saldo × os 9) |
|---|---|---|---|---|---|---|
| controle s2 | +5,00 | −0,53 | −3,30 | −6,85 | +3,60 | 753 (−3,17) |
| IA difícil s2 | +8,78 | +0,23 | −1,90 | −6,60 | +4,65 | 808 (−3,80) |
| liga equilibrada s2 | +7,31 | −0,91 | +5,55 | −3,40 | +8,40 | 1014 (−2,09) |
| `b3c` espelho (× controle s1: +1,35) | +4,23 | +2,94 | −1,35 | −5,85 | +2,75 | 783 (−4,08) |
| `b3c` espelho + IA difícil (× IA difícil s1: +1,70) | +7,80 | +1,36 | +1,20 | −6,60 | +3,00 | 821 (−3,64) |

**O que os números mostram:**
- **A seed 2 repete a seed 1.**
  - Só a liga equilibrada vence a s3: +5,55, contra +5,50 na seed 1. As duas seeds empatam entre si
    (−1,15).
  - O controle e a IA difícil perdem da s3 nas duas seeds.
  - Espelhados, os três voltam para perto de zero contra a IA 1,0 (−0,91 a +0,23).
- **Espelhar o treino corrige o flanco.** Contra a IA 1,0 espelhada:
  - o controle vai de −0,14/−0,53 (seeds 1 e 2) para +2,94;
  - a IA difícil vai de +0,45/+0,23 para +1,36.
  - O preço aparece do lado normal: +4,23, contra +5,00 a +6,17 do controle.
- **Na arena, ajuda pouco.**
  - Cada braço vence o seu controle, por +1,35 e +1,70.
  - Só o da IA difícil vence a s3 (+1,20), e os dois perdem da liga por ~6.
  - Contra o GRF MARL ficam no grupo de baixo (783 e 821), junto com o controle e a IA difícil.

**Decisão.**
- A `b3c` confirma a hipótese: o ganho contra a IA era o flanco, e espelhar o treino o corrige. Mas
  nenhum braço é candidato a `my_team`.
- O espelho fica como ingrediente: a fase 2 da `b4` já espelha metade das partidas.
- A liga equilibrada, com 2 seeds, é a 2ª das nossas na arena da `b3b`. Contra o GRF MARL, fica atrás da `b4`.

## 2026-11-08 — `b4_destilacao`: imitar o GRF MARL é o primeiro salto contra times de fora; o aluno do PassingMain_v2 é o 1º no torneio

**O que rodou.** Job 219, commit `03b0b68` (`baterias/b4_destilacao.yml`), entre 05h40 e 12h01 de 08/11.
- **Fase 1, destilação.** São 50M passos com `obs_v2` e 4 jogadores. O aluno aprende o KL professor ‖
  aluno nos estados que ele mesmo visita (DAgger: no começo, metade das partidas joga a ação do
  professor). Metade das partidas é contra os 9 do GRF MARL e metade contra a IA (0,05, 0,6 e 1,0).
  Há dois professores, o GKBug_v0 e o PassingMain_v2. Cada aluno levou ~35 min de treino e ~22 min de
  avaliação, a ~23 mil passos/s.
- **Fase 2, PPO.** São 100M passos a partir de cada aluno. O KL para o professor cai a zero em 20M,
  metade das partidas é espelhada, e o lote tem 40% de GRF MARL, 10% de template e a IA em 4
  dificuldades. Cada run levou ~71 min de treino e ~46 min de avaliação.
- **Medição:**
  - torneio da arena com a liga e o template (`relatorio/arena/b4/`, 20 partidas por par);
  - GRF MARL (27 times, contando `builtin` e `random`; 3510 partidas);
  - varredura e curvas de avaliação do cuju (`relatorio/dados/b4_destilacao/`).
  - Também entra o `melhor.pt` do PPO do GKBug, aos 15M, o melhor saldo médio no cuju contra 3 do GRF
    MARL.

| run | IA 1,0 | IA 1,0 espelhada | rating arena `b4` | × liga | × template | × `builtin` | GRF MARL: rating (saldo × os 9, vence) |
|---|---|---|---|---|---|---|---|
| destilação passe | +0,02 | −0,17 | **1391** | +2,15 (19V 1E 0D) | +2,50 | +1,40 | **1365, 1º de 27** (+1,07, 6/9) |
| destilação GKBug | +3,16 | +2,62 | 1239 | +4,70 | +4,05 | +2,80 | 1274 (+1,17, 6/9) |
| PPO GKBug | **+8,17** | **+6,73** | 1213 | +4,00 | +5,00 | +10,25 (20V) | 1255 (+0,89, 5/9) |
| PPO GKBug, `melhor.pt` (15M) | +4,17 | +3,97 | 1210 | +3,55 | +3,10 | +4,15 | 1247 (+1,10, 5/9) |
| PPO passe | +0,86 | +0,88 | 1157 | −0,20 | +4,60 | +2,45 | 1150 (−0,84, 1/9) |
| liga (`my_team`) | +0,66 | −0,14 | 1074 | — | +9,15 | +2,65 | 1093 (−1,94, 0/9) |

**O que os números mostram:**
- **É o primeiro salto contra times de fora da nossa família.** A liga perde dos 9 do GRF MARL
  (−1,94 por partida), enquanto 4 dos 5 da `b4` vencem 5 ou 6 deles. O aluno do passe é o 1º dos 27
  (1365), acima do GKBug_v0 (1328), e vence a liga 19 de 20.
- **Na arena, o aluno vai melhor sem o PPO.** A fase 2 baixou o rating dos dois alunos:
  - o do passe caiu de 1391 para 1157 na arena e de 1365 para 1150 no GRF MARL;
  - o do GKBug caiu de 1239 para 1213;
  - o aluno do passe vence o PPO do GKBug por 17V 3E 0D.
  - Nas curvas do cuju, o PPO do passe melhora contra o template (+3,1 → +5,0) e piora contra o
    GKBug_v0 (+0,3 → −1,3) e o defense_v3 (−0,7 → −2,3).
- **Contra a IA é o contrário.**
  - O aluno do passe faz +0,02 contra a IA 1,0 e só +1,40 por partida contra o `builtin` (17V 2E 1D).
  - O PPO do GKBug faz +8,17 (+6,73 espelhado) e vence o `builtin` nas 20 partidas, por +10,25.
  - Com metade do lote contra a IA, o PPO aprende a vencer a IA.
- **Espelho:** o aluno do GKBug e o PPO dele ganham dos dois lados do campo (+2,62 e +6,73
  espelhados). O estilo veio de fora e, ao contrário do das nossas redes, não depende do flanco.
- **Probe:** o `arena.check` reprova o aluno do GKBug (600/800) e o `melhor.pt` (712/800).
  - A rede está certa: sem o anticongelamento, os dois dão 800/800.
  - O estilo GKBug deixa a bola parada mais de 3 s nas partidas do probe. Nesses trechos o `agent.py`
    joga como o template, mas o probe é gravado só com a rede.
  - Os outros 3 passam (800/800). Se um desses dois virar candidato, o `exportar.py` precisa gravar o
    probe com o anticongelamento.
- **Regra:** o enunciado diz que o treino é livre, e os professores são públicos (GRF MARL). O relatório
  tem de dizer claramente que o aluno imita o PassingMain_v2.

**Decisão.**
- O `my_team/` continua a liga até as seeds 2 das destilações. Os candidatos são:
  - o aluno do passe: 1º no GRF MARL e vence todas as nossas;
  - o PPO do GKBug: o mais regular contra times fracos e contra a IA.
- Fila do job 220 (pedido do Fred, 08/11), nesta ordem:
  1. seeds 2 e 3 da liga (`baterias/b3_liga_seeds.yml`);
  2. seeds 2 das duas destilações;
  3. `b1c_4para4` e `b1c_1para4`, o PPO padrão com 200M e o 1→4 sem imitação. O resto da `b1c` repete
     o que a `b2b` respondeu.
- Se o aluno do passe se confirmar, falta testar uma fase 2 que não perca o que a destilação trouxe: sem
  a IA no lote, ou com o KL que não cai a zero.

## 2026-11-08 — Seeds 2 e 3 da liga e seeds 2 das destilações: as duas receitas se repetem; nenhum dos nossos vence os 9 do GRF MARL

**O que rodou.** Job 220 no LAB150 (PC c4), entre 12h25 e 18h00 de 08/11:
- `baterias/b3_liga_seeds.yml`: a liga da s1 a partir da receita v2 seeds 2 e 3. Cada run levou ~70 min de
  treino e ~22 de avaliação.
- as seeds 2 das destilações (`baterias/b4_destilacao.yml`). Cada uma levou ~35 min de treino e ~22 de
  avaliação.

A medição foi a de sempre:
- torneio das 3 ligas com o template (`relatorio/arena/b3_liga_seeds/`, 20 partidas por par);
- as destilações s2 no torneio da `b4` (`relatorio/arena/b4/`);
- o GRF MARL, agora com 31 times (`relatorio/arena/grf_marl/`, 10 partidas por par, 4650 partidas);
- a varredura do cuju (`relatorio/dados/b3_liga_seeds/`, `relatorio/dados/b4_destilacao/`).

| run | IA 1,0 | IA 1,0 espelhada | rating na arena | × liga s1 | × template | GRF MARL: rating (saldo × os 9, vence) |
|---|---|---|---|---|---|---|
| liga s1 (`my_team`) | +0,66 | −0,14 | 1536 (ligas) | — | +9,70 | 1098 (−1,94, 0/9) |
| liga s2 | **+2,92** | −0,36 | 1300 (ligas) | −1,30 | +8,70 | 1014 (−2,22, 1/9) |
| liga s3 | +0,97 | −0,38 | 1549 (ligas) | +0,05 | +6,45 | 1062 (−2,57, 0/9) |
| destilação passe s1 | +0,02 | −0,17 | 1335 (`b4`) | +2,15 | +2,50 | **1346, 1º de 31** (+1,07, 6/9) |
| destilação passe s2 | −0,12 | −0,30 | 1272 (`b4`) | +1,65 | +3,10 | 1319, 2º (+0,89, 6/9) |
| destilação GKBug s1 | +3,16 | +2,62 | 1187 (`b4`) | +4,70 | +4,05 | 1288 (+1,17, 6/9) |
| destilação GKBug s2 | +3,27 | +2,41 | 1154 (`b4`) | +5,45 | +2,85 | 1264 (+1,01, 6/9) |

**O que os números mostram:**
- **As duas receitas se repetem.**
  - As 3 ligas vencem o template por 6 a 10 gols e perdem dos 9 do GRF MARL (−1,9 a −2,6 por partida).
  - Os dois alunos do passe são o 1º e o 2º de 31 no GRF MARL e empatam entre si (−0,10 na arena).
- **A liga s2 é a melhor contra a IA e a pior das ligas na arena.** Faz +2,92 contra a IA 1,0 (a s1 faz
  +0,66), mas perde da s1 (−1,30) e da s3 (−1,70). É o padrão da `b3b` e da `b4`: ganhar da IA não vira
  ganhar dos outros times.
- **Nenhum dos nossos vence os 9.** Cada aluno perde de times diferentes:
  - o do passe perde do próprio professor (−0,50 e −1,00 nas duas seeds) e do defense_v3 (−0,80 e −0,60);
  - o do GKBug perde da família GKBug e vence o defense_v3 (+2,70) e o PassingMain_v1 (+2,60).
- **Probe:** o aluno do GKBug s2 reprova com 45% (a s1 tinha 75%), pela mesma causa (anticongelamento).
  O aluno do passe s2 passa com 800/800.

**Decisão.**
- O `my_team/` continua a liga s1 até o Fred decidir. O candidato é o aluno do passe: 2 seeds no topo do
  GRF MARL, vence a liga nas duas e passa no `arena.check`.
- O Fred não quer mais seeds do que já foi testado: o que falta é um time que vença todos. Na fila do job
  220, depois da `b1c`, entrou a `baterias/b4b_fase2.yml` (4 runs, todas a partir do aluno do passe s1):
  - `b4b_kl_cai`: a fase 2 com 50% GRF MARL, 30% self-play, 10% template e 10% IA 0,05, sem a IA forte.
    O KL cai a zero em 20M, como na `b4`.
  - `b4b_kl_fixo`: o mesmo lote, com o KL fixo.
  - `b4x_exploiter`: 50M treinando só para vencer o aluno congelado.
  - `b4x_principal`: o `b4b_kl_cai` com o exploiter no pool em metade dos updates.
- O `b4b_kl_cai` é o controle das duas perguntas: a queda da `b4` vinha da IA no lote? E o exploiter
  ajuda?

## 2026-11-08 — Planejador com o simulador contra o GRF MARL: planejar 1,6 s transforma as derrotas do aluno em vitórias

**Motivo.** O Fred perguntou se o modelo de mundo (DIARIO, 31/10) foi abandonado e se as funções de valor
de agora já servem para testá-lo. No piloto de 31/10, com a política B (+0,56 contra a IA), o MPC com o
próprio simulador como modelo (H=16) foi a +1,06; o modelo aprendido derrubou a política. Os críticos de
hoje explicam bem mais do retorno (variância explicada no fim do treino: 0,69 no aluno do passe, 0,84 no do
GKBug e na liga, 0,90 no PPO do GKBug, 0,94 no 1→4 s3).

**O que rodou.** `python -m treino.mundo oraculo --politica <aluno>/final.pt --adversario teams/grf_<time>
--H 16 --partidas-mpc 32 --threads 4`, no Mac (CPU), sem commit (o `treino/mundo.py` ganhou a `obs_v2` e o
adversário do GRF MARL dentro da simulação, com o estado do impedimento copiado). O planejador só decide
pelo jogador com a bola: 8 candidatas (as 4 mais prováveis da rede + passe longo, alto, curto e chute),
cada uma jogada de verdade por 16 passos numa cópia do estado, com o resto do time e o adversário seguindo
as próprias redes, e o crítico do aluno no fim. A linha de base é a política pura nas mesmas 32 partidas,
sem o anticongelamento. Dados: `relatorio/dados/mpc_oraculo/`.

| aluno × adversário | política pura | com o planejador (H=16) | decisões trocadas | ms por decisão |
|---|---|---|---|---|
| passe × defense_v3 | −0,63 (5V 12E 15D) | **+2,38** (29V 3E 0D) | 25% | 87 |
| passe × PassingMain_v2 | +0,22 (12V 10E 10D) | **+1,81** (25V 5E 2D) | 22% | 76 |
| GKBug × GKBug_v2 | −0,03 (2V 27E 3D) | **+0,81** (20V 9E 3D) | 11% | 112 |

**O que os números mostram.**
- **O planejamento vira as partidas que o aluno perde.** Contra o defense_v3, o pior adversário do aluno do
  passe, a derrota de −0,63 vira +2,38, sem nenhuma derrota em 32 partidas. O ganho é maior que o do piloto
  (+0,50) com metade das trocas em proporção (25% contra 15%): a função de valor de agora fecha bem o horizonte.
- **O ganho depende de um modelo perfeito, inclusive do adversário.** O planejador simula o defense_v3
  exatamente (é determinístico). No torneio os adversários são desconhecidos, e a arena não tem simulador e
  dá 20 ms por ação: isto não vai para a submissão como está.

**Decisão.** O caminho é a iteração de especialista (o "próximo passo" de 31/10, estilo AlphaZero): gerar
com o planejador, no cuju, as ações escolhidas contra os adversários de treino e destilá-las na rede, que
continua cabendo nos 20 ms. A dúvida que o teste não responde é se o que a rede aprende generaliza para
adversários que o planejador não simulou. Ainda sem código; depende do Fred.

## 2026-11-08 — Seletor de estilo: o aluno do GKBug e, contra quem segura a bola parada, o do passe

**Motivo.** Era a ideia de memória do Fred, na versão mais barata. Os dois alunos da `b4` perdem de times
diferentes: o do passe perde do PassingMain_v2 e do defense_v3, e o do GKBug perde da família GKBug.
Escolher, contra cada adversário, o melhor dos dois venceria os 9 do GRF MARL nas duas seeds. Uma
submissão com as duas redes e uma memória que escolhe qual delas joga cabe com folga nos 20 ms.

**O sinal** (`relatorio/dados/seletor/`, cuju, 32 partidas por confronto, cada agent.py jogado de verdade
por `python -m treino.seletor avalia`). Com o aluno do GKBug em campo, a bola fica parada nos pés do
adversário:
- em 30–56% dos passos contra a família GKBug;
- em 84% contra estátuas;
- em no máximo 3% contra os outros (IA, template, liga, `random`, os outros 5 do GRF MARL).

Contra quem segura a bola parada, o aluno do GKBug trava (0,00 contra o GKBug_v2 e +2,19 contra estátuas,
contra +2,28 e +9,22 do aluno do passe). Contra os outros, ele é o melhor dos dois.

**O agente** (`treino/seletor.py`, sem commit). O aluno do GKBug joga até a bola ficar 50 passos (5 s)
**seguidos** parada nos pés do adversário; daí até o fim joga o aluno do passe. A troca não volta, porque
com o aluno do passe o sinal some: ele toma a bola. O anticongelamento é o de sempre.
- A v1 somava os passos desde o início (limiar de 100) e disparava contra a IA em 16% das partidas.
- Com a sequência, nenhuma troca contra a IA, a liga, o template, o `random` ou o LongPass. Contra o
  PassingMain_v2 e o defense_v3, 9%.
- O probe é gravado pelo próprio agent.py, passo a passo, contra a IA e contra estátuas, onde a troca
  acontece. Isso resolve o FAIL do aluno do GKBug (45% na s2).

| no cuju, saldo por partida | aluno do GKBug | aluno do passe | seletor v2 (partidas com troca, passo mediano) |
|---|---|---|---|
| GKBug_v0 | −0,09 | −0,03 | **+0,56** (72%, 783) |
| GKBug_v1 | −0,50 | +0,84 | −0,12 (81%, 1240) |
| GKBug_v2 | 0,00 | +2,28 | +1,41 (97%, 674) |
| estátua | +2,19 | +9,22 | +8,09 (97%, 346) |
| defense_v3 | +5,16 | −0,47 | +4,91 (9%) |
| IA / liga / template | +4,22 / +5,72 / +3,94 | +1,66 / +1,91 / +2,50 | iguais ao aluno do GKBug (0%) |

**Na arena** (`relatorio/arena/seletor/`, `relatorio/arena/grf_marl/`):
- `arena.check` PASS (probe 4800/4800); contra o `builtin`, 8V 2E 0D (53–0).
- No torneio do GRF MARL (32 participantes, 4960 partidas), o seletor é o 6º (1266). É também o de melhor
  saldo médio contra os 9 entre todos os times (+1,76, contra +1,07 do aluno do passe e +1,17 do aluno do
  GKBug).
  - Vence 6 dos 9 e empata com o GKBug_v1.
  - Perde do GKBug_v0 (−1,20) e do PassingMain_v2 (−0,10).
  - Perde também dos nossos dois alunos (−0,40 e −0,60), e é isso que o deixa abaixo deles no rating.
- **Vídeo** (`relatorio/video/seletor/`, fora do git): uma partida inteira contra o GKBug_v0, 3–0. A troca
  acontece aos 2 min (passo 1195), com o estilo em campo escrito na tela
  (`experimentos/scripts/video_seletor.py`).

**Decisão.**
- O seletor entra como candidato a `my_team`, junto com o aluno do passe:
  - o seletor tem o melhor saldo contra os times de fora;
  - o aluno do passe tem o melhor rating e vence o seletor.
- O ponto fraco é a demora: contra o GKBug_v0 e o v1 o sinal só aparece depois de 1 a 2 min.
- Quando a fase 2 da `b4b` sair (o aluno do GKBug está na fila), o seletor é gerado de novo com os alunos
  melhores.

## 2026-11-08 — `my_team` passa a ser o aluno do PassingMain_v2; o "time do passe" passa pouco

**Decisão (Fred, 08/11, noite).** O `my_team/` passa a ser o aluno do passe da seed 1
(`runs/b4_destilacao/b4_dest_passe/final.pt`, cópia em `relatorio/dados/b4_destilacao/campeao_dest_passe_s1.pt`;
no Mac, `runs/campeao.pt`, e a liga ficou em `runs/campeao_liga_s1.pt`). Motivo:
- é o 1º de 32 no torneio contra o GRF MARL (1342), e a seed 2 é a 2ª;
- vence a liga, o `my_team` anterior, por 19V 1E 0D;
- passa no `arena.check` (800/800, contra `random` 3V 16–0, contra `builtin` 3V 5–0).

O seletor (melhor saldo contra os 9 do GRF MARL) fica como candidato até a fase 2 da `b4b`. O manifest diz
que o agente imita uma política pública do GRF_MARL, e o relatório tem de dizer o mesmo.

**Quanto o aluno passa.** No vídeo do seletor (DIARIO, 08/11), depois da troca o aluno do passe corria
para o lado direito do ataque e conduzia a bola até o gol, sem passar. Medimos professores e alunos
jogados pelo próprio agent.py no cuju (`python -m treino.seletor avalia`, 32 partidas por adversário;
`relatorio/dados/b4_destilacao/passes_*.json`). Os passes são os pedidos do jogador com a bola que chegam
a outro dono; "chutes" conta os passos em que ele pede o chute.

| por partida: passes (certos) / pedidos de chute | IA | template | defense_v3 | liga |
|---|---|---|---|---|
| PassingMain_v2 (professor) | 7,5 (81%) / 14,5 | 7,1 (58%) / 21,3 | 14,2 (62%) / 9,3 | 15,6 (74%) / 23,7 |
| aluno do passe s1 | 4,3 (82%) / 23,7 | 4,5 (58%) / 30,2 | 11,9 (62%) / 8,8 | 15,2 (71%) / 31,2 |
| aluno do passe s2 | 3,5 (74%) / 25,2 | 3,0 (72%) / 33,4 | 9,6 (63%) / 6,2 | 12,1 (68%) / 22,8 |
| GKBug_v0 (professor) | 6,9 (31%) / 1,2 | 27,0 (46%) / 2,5 | 30,1 (51%) / 4,3 | 31,5 (51%) / 3,7 |
| aluno do GKBug | 13,0 (27%) / 3,4 | 24,3 (44%) / 4,2 | 34,2 (52%) / 5,3 | 32,4 (50%) / 4,6 |

- **O PassingMain_v2 passa pouco.** São de 7 a 16 passes por partida: ele conduz e chuta, que é o que o
  vídeo mostra. O nome não descreve o estilo que medimos. Quem passa é a família GKBug (27 a 34 por
  partida, metade certos), que quase não chuta.
- **O aluno copia o resultado do professor, mas passa menos contra times fracos.** O saldo é o mesmo ou
  melhor (contra a IA, +1,66 contra +1,34; contra o template, +2,50 contra +2,25). Contra a IA e o template,
  porém, ele faz 4 a 5 passes contra 7 do professor e pede mais chutes. Contra o defense_v3 e a liga, os
  números ficam próximos.
- O aluno do GKBug copia bem o professor dele contra os times fortes (24 a 34 passes contra 27 a 32).

## 2026-11-09 — O exploiter treinou contra uma versão mais fraca do aluno; corrigido (`pool_fixos_det`) e refeito

**O que se viu.** O `b4x_exploiter` (job 220, terminou às 02h11 de 09/11) treinou 50M só contra o aluno do
passe congelado, mas na avaliação do cuju o saldo contra o aluno caiu de −0,22 (5M) para −1,47 (50M).

**Causa.** No treino, a rede do `pool_fixos` jogava sorteando da política (`set_adversario` com
`deterministico=False`). Na avaliação e no torneio, o aluno joga com a ação mais provável e o
anticongelamento. As duas versões não são o mesmo adversário (64 partidas no cuju, anticongelamento de
30 passos como no `agent.py` exportado):

| partida | saldo do 1º |
|---|---|
| aluno sorteando × aluno sorteando (o início do treino) | −0,03 ± 0,16 |
| exploiter sorteando × aluno sorteando (o treino, no fim) | +0,81 ± 0,22 |
| exploiter determinístico × aluno sorteando | +0,97 ± 0,27 |
| aluno determinístico × aluno sorteando | +1,31 ± 0,16 |
| exploiter determinístico × aluno determinístico (o torneio) | **−1,45 ± 0,24** |

O exploiter aprendeu a vencer o adversário do treino (de −0,03 para +0,81), mas esse adversário é fraco:
o próprio aluno o vence por +1,31. Contra o aluno do torneio, o exploiter não achou nada. O
`b4x_principal` treinou contra esse exploiter, que também jogava sorteando no pool dele. Então o
principal mede "a fase 2 com um adversário fraco no pool", e não o teste do AlphaStar.

**Correção.** Com a opção `pool_fixos_det` (`treino/ppo.py` e `treino/ambiente.py`; desligada por padrão),
as redes fixas jogam como o `agent.py` exportado: ação mais provável e, com a bola imóvel há 30 passos, o
template. Para conferir, jogamos o exploiter (sorteando, como no treino) contra o aluno com a opção, em
128 partidas por linha e duas seeds. No ambiente de treino deu −1,18 ± 0,15 e −1,30 ± 0,16; na avaliação,
−1,67 ± 0,16 e −1,38 ± 0,16. Sem a opção, +0,99 e +0,73. A miniatura do treino na CPU rodou.

**Decisão (Fred, 09/11).**
- O `b4x_exploiter_gkbug`, que ainda estava na fila, sai com a opção.
- Entra o `b4x_exploiter_det`: o do passe refeito com a opção, 50M.
- Os dois arquivos foram copiados para o lab sem commit, porque o job só faz `git pull` entre as passadas
  da fila; o `meta.json` de cada run registra a diferença. O fim da fila passa de ~14h para ~15h.
- Um principal treinado contra o exploiter corrigido fica para depois do resultado.

## 2026-11-09 — `b4b_fase2` (5 de 9 runs): com o KL fixo, a fase 2 passa o aluno do passe; com o KL caindo, perde dele

**O que rodou.** Job 220 no LAB150 (PC c4), `baterias/b4b_fase2.yml` (commit `46459c0`), entre a noite de 08/11 e
a manhã de 09/11:
- treino de 70–74 min por 100M e 34 min pelos 50M do exploiter;
- avaliação de 45–55 min por run.

A medição foi no Mac:
- o torneio da `b4b` (`relatorio/arena/b4b/`, 20 partidas por par, 1320 partidas, 65 min);
- o GRF MARL, agora com 34 times (`relatorio/arena/grf_marl/`, 10 partidas por par);
- a varredura do cuju (`relatorio/dados/b4b_fase2/`).

| run | IA 0,05 / 1,0 | IA 1,0 espelhada | passes / chutes por partida (IA 0,05) | torneio `b4b` | × o próprio aluno | × template | GRF MARL: rating (saldo × os 9, vence) |
|---|---|---|---|---|---|---|---|
| aluno do passe (ponto de partida) | +1,77 / +0,02 | −0,17 | 22 / 23 | 1269 | — | +2,10 | 1311 (+1,07, 6/9) |
| `b4b_kl_fixo` | +1,84 / −0,30 | +0,17 | 13 / 23 | **1332, 1º** | **+0,30** | +3,90 | **1344, 1º de 34** (+0,70, 5/9) |
| `b4b_kl_cai` | +2,88 / +0,00 | +0,20 | 2 / 42 | 1176 | −0,60 | +5,65 | 1150 (−0,26, 3/9) |
| `b4x_principal` | +2,27 / +0,19 | +0,31 | 4 / 36 | 1191 | −0,30 | +7,55 | 1176 (−0,09, 4/9) |
| `b4x_exploiter` | — | — | — | 874 | −1,65 | −0,30 | — |
| aluno do GKBug (ponto de partida) | +4,47 / +3,16 | +2,62 | 78 / 3 | 1186 | — | +2,95 | 1230 (+1,17, 6/9) |
| `b4b_gkbug_kl_cai` | +4,58 / +2,50 | +1,55 | 95 / 9 | 1028 | +2,35 | +2,25 | 1053 (+0,49, 7/9) |

**O que os números mostram:**
- **O KL fixo é a primeira fase 2 que não perde o que a destilação trouxe.**
  - O `b4b_kl_fixo` passa no critério da bateria: fica acima do aluno no GRF MARL e não perde dele nem do
    template.
  - É o primeiro dos nossos sem derrota clara no GRF MARL. Contra os 9 só perde do GKBug_v0 (−0,2), do
    GKBug_v1 (−0,2) e do defense_v3 (−0,1), e vence o PassingMain_v2 (+0,6), de quem o aluno perde (−1,0).
    No torneio da `b4b` vence todos.
  - Mantém o estilo do aluno contra a IA (mesmo saldo e mesmos chutes, metade dos passes).
  - A margem é pequena: os IC 95% se sobrepõem (1305–1382 contra 1270–1358), +0,30 em 20 partidas, uma seed.
- **Com o KL caindo a zero, os dois alunos caem.** A resposta à pergunta do `b4b_kl_cai`:
  - tirar a IA forte do lote ajudou pouco: o PPO do aluno do passe vai de 1084 na `b4` para 1150;
  - sem o KL, o PPO volta a chutar muito e quase não passa: 2 passes e 42 chutes por partida, contra 22 e 23 do aluno.
  - O do GKBug mantém o estilo (95 passes) e vence o próprio aluno por +2,35. Mesmo assim cai no GRF MARL
    (1230 → 1053), com −1,6 contra o GKBug_v0 e −1,7 contra o PassingMain_v2.
- **O principal não se distingue do controle.** O `b4x_principal` vence o `b4b_kl_cai` por +0,20, e as
  diferenças de rating ficam dentro do IC. O exploiter dele perde do aluno por −1,65 na arena (−1,45 no
  cuju), o que confirma o bug de 09/11 no GRF original: não havia buraco para fechar.

**Decisão.**
- O `b4b_kl_fixo` é o candidato a `my_team`. A troca fica com o Fred, depois da seed 2 (`b4b_kl_fixo_s2`, na
  fila até ~13h).
- O teste do principal espera o `b4x_exploiter_det`, e refazer o principal contra ele ainda não foi decidido.

## 2026-11-09 — `b1c` (s1): 200M de PPO padrão não chegam ao template

**O que rodou.** Job 220 no LAB150 (PC c4), `baterias/b1c_um_jogador.yml` (commit `46459c0`), seed 1. Cada run são 100M com os 4
jogadores a partir de um run de 100M da `b1_ppo`, 200M no total. Levaram 63–66 min de treino e 20 de avaliação.
- `b1c_4para4`: parte do `b1_ref` (4 jogadores).
- `b1c_1para4`: parte do `b1_agentes1` (1 jogador).

A medição foi o torneio com os 3 runs da `b1` e o template (`relatorio/arena/b1c/`, 20 partidas por par, 560
partidas) e a varredura do cuju (`relatorio/dados/b1c_um_jogador/`).

| run | IA 0,05 / 1,0 | IA 0,05 espelhada | chutes / passes por partida | rating | × template | × builtin |
|---|---|---|---|---|---|---|
| template | — | — | — | **1405, 1º** | — | +1,95 |
| `b1c_4para4` | +1,73 / +0,17 | +0,16 | 0 / 0,2 | 1194, 2º | −3,25 | +1,65 |
| `b1c_1para4` | +12,66 / +7,31 | −0,19 | 52 / 0 | 1102 | −2,45 | +12,05 |
| `b1_agentes1` (100M, 1 jogador) | | | | 1088 | −0,55 | +5,75 |
| `b1_ref` (100M, 4 jogadores) | | | | 1076 | −4,20 | +1,15 |
| `b1_gamma997` (100M, 4 jogadores) | | | | 1050 | −3,90 | +2,35 |

**O que os números mostram:**
- **Nenhum PPO sem imitação vence o template.** A receita v2 (imitar o template e depois PPO) o vence por
  +3,02 (DIARIO, 04/11). É o dado para a pergunta do enunciado ("por que não um PPO padrão?").
- **No confronto, 4 jogadores vencem o 1→4.** O 4→4 vence o 1→4 por +1,35 e fica acima no rating. O 4→4
  quase não usa as ações de chute e de passe (0 e 0,2 por partida) e faz os gols sem elas.
- **O 1→4 vence a IA por um flanco.** Faz +12,66 contra a IA 0,05 e −0,19 espelhado (y → −y), e 134–2 em 10
  partidas contra o `builtin` na arena. É o mesmo flanco da s3 (07/11).

**Decisão.** Nada muda no `my_team`. A `b1c` vira a baseline de PPO padrão da seção 3 do relatório.

## 2026-11-09 — `b4b_fase2` completa: o KL fixo se repete na seed 2 e é o 1º no GRF MARL; o exploiter não acha buraco no aluno do passe, só no do GKBug

**O que rodou.** Os 4 últimos runs da bateria e o exploiter refeito, no job 220 (LAB150, PC c4). O job terminou às
14h37 de 09/11, depois de 26h15.
- `b4b_gkbug_kl_fixo`, `b4b_kl_cai_s2` e `b4b_kl_fixo_s2`: 70–74 min de treino e 44–47 de avaliação cada.
- `b4x_exploiter_gkbug` e `b4x_exploiter_det`: 31–35 min de treino e 14–15 de avaliação cada. Os dois saíram
  com o `pool_fixos_det` (commit `3830811`).

A medição foi no Mac, de 14h41 a 17h36:
- o torneio da `b4b` retomado com os 5 e o aluno do passe s2 (16 times, 20 partidas por par, 3060 partidas);
- o GRF MARL com os 3 braços novos (37 times, 10 partidas por par);
- a varredura do cuju (`relatorio/dados/b4b_fase2/`).

Os ratings da `b4b` foram recalculados com os 16 times, por isso diferem da 1ª rodada (DIARIO, 09/11).

| run | IA 1,0 / espelhada | passes / chutes (IA 0,05) | torneio `b4b` | × `my_team` (`b4b` / GRF) | × template | GRF MARL: rating (saldo × os 9, vence, pior) |
|---|---|---|---|---|---|---|
| aluno do passe s1 (`my_team`) | +0,02 / −0,17 | 22 / 23 | 1230 | — | +2,10 | 1299 (+1,07, 6/9, −1,0) |
| aluno do passe s2 | −0,12 / −0,30 | 20 / 24 | 1242 | −0,45 / −0,2 | +3,75 | 1284 (+0,89, 6/9, −0,8) |
| `b4b_kl_fixo` | −0,30 / +0,17 | 13 / 23 | 1279, 2º | +0,30 / +1,3 | +3,90 | 1319, 2º (+0,70, 5/9, −0,2) |
| `b4b_kl_fixo_s2` | −0,02 / +0,31 | 13 / 30 | **1287, 1º** | +0,05 / −0,5 | +4,25 | **1360, 1º de 37** (+1,56, **8/9, 0,0**) |
| `b4b_kl_cai` | +0,00 / +0,20 | 2 / 42 | 1112 | −0,60 / −0,7 | +5,65 | 1136 (−0,26, 3/9, −1,9) |
| `b4b_kl_cai_s2` | −0,12 / −0,27 | 7 / 46 | 1035 | −0,95 / −1,3 | +5,85 | 1100 (−0,84, 3/9, −2,7) |
| aluno do GKBug | +3,16 / +2,62 | 78 / 3 | 1116 | −0,30 / −0,7 | +2,95 | 1215 (+1,17, 6/9, −2,5) |
| `b4b_gkbug_kl_cai` | +2,50 / +1,55 | 95 / 9 | 968 | −2,25 / −1,9 | +2,25 | 1031 (+0,49, 7/9, −1,7) |
| `b4b_gkbug_kl_fixo` | **+3,64 / +3,28** | 82 / 5 | 1139 | −0,55 / −0,4 | +2,15 | 1237 (+1,47, 7/9, −1,0) |

| exploiter (`b4b`, 20 partidas por par) | × o alvo | × `seletor_v2` | × o aluno do outro estilo | × template | rating |
|---|---|---|---|---|---|
| `b4x_exploiter` (alvo sorteando) | −1,65 (passe) | −1,85 | −3,00 | −0,30 | 876 |
| `b4x_exploiter_det` | −0,80 (passe) | −2,00 | −3,00 | +2,55 | 980 |
| `b4x_exploiter_gkbug` | **+1,60** (GKBug) | **+1,05** | −5,40 | −5,60 | 658 |

**O que os números mostram:**
- **O KL fixo se repete.** As duas seeds são as duas primeiras nos dois torneios.
  - O `b4b_kl_fixo_s2` é o primeiro dos nossos sem derrota contra nenhum dos 9: vence 8 e empata com o
    GKBug_v0, com +1,56 de saldo médio.
  - Nos dois torneios juntos, a única derrota dele é para o `my_team` (−0,5 em 10 partidas). No torneio da
    `b4b` vence o `my_team` por +0,05 em 20. Contra ele, são 30 partidas com saldo de −0,13: um empate.
  - Entre as seeds do KL fixo, a s2 vence a s1 (+0,20 em 20 partidas e +1,1 em 10).
- **O KL caindo também se repete.** As duas seeds perdem dos dois alunos e ficam abaixo deles no GRF MARL.
- **No aluno do GKBug, o KL fixo também ajuda.**
  - Sobe de 1215 para 1237 no GRF MARL. A pior derrota contra os 9 cai de −2,5 para −1,0.
  - É o nosso melhor agente contra a IA forte (+3,64 e +3,28 espelhado).
  - Perde dos dois alunos do passe (−0,55).
- **O `my_team` resistiu a 50M de exploiter.** Contra o aluno do passe determinístico, o exploiter corrigido
  perde por −0,80.
- **O aluno do GKBug tem buraco.**
  - O exploiter dele vence o aluno por +1,60 e o `seletor_v2` por +1,05, que joga quase sempre com essa rede.
  - O mesmo exploiter perde de todo o resto, até do `builtin`.
  - A fase 2 com o KL fixo fecha o buraco: o `b4b_gkbug_kl_fixo` vence o exploiter por +0,75.

**Decisão.**
- O candidato a `my_team` é o `b4b_kl_fixo_s2`:
  - é o 1º nos dois torneios e não perde de nenhum dos 9;
  - vence a outra seed e o template (+4,0 e +4,25);
  - empata com o `my_team` atual no confronto direto.
- A troca é decisão do Fred.
- Refazer o principal contra o exploiter do passe não se justifica, porque ele não achou buraco.

## 2026-11-09 — `my_team` passa a ser o `b4b_kl_fixo_s2`

**Decisão do Fred** (noite de 09/11), pelos torneios da `b4b_fase2` completa (entrada anterior):
- o `b4b_kl_fixo_s2` é o 1º de 37 no GRF MARL (1360), sem derrota contra nenhum dos 9;
- vence a seed 1 do KL fixo e o template;
- empata com o aluno do passe, que era o `my_team` (−0,13 em 30 partidas).

**Como.**
- Exportado com `python -m treino.exportar runs/b4b_fase2/b4b_kl_fixo_s2/final.pt --saida my_team --time
  anticuju` e a descrição do pipeline no `manifest.yml`.
- `arena.check my_team`: PASS, com probe 800/800, 3V contra o `random` (18–0) e 3V contra o `builtin` (9–1).
  O `act()` leva em média 0,13 ms (máximo 6,1 ms).
- O checkpoint fica versionado em `relatorio/dados/b4b_fase2/campeao_kl_fixo_s2.pt`. O do aluno anterior
  continua em `relatorio/dados/b4_destilacao/campeao_dest_passe_s1.pt`.

O `manifest.yml` continua com `team: anticuju` e `members: []`: falta a equipe definir o nome e os membros
antes da entrega.

## 2026-11-09 — Próxima leva: `b4c_kl_fixo` na fila do LAB150 e a destilação do planejador no Mac

**Motivo.** Pedido do Fred, depois da troca do `my_team`: testar as quatro ideias que saíram dos resultados da
`b4b_fase2`.

**No LAB150** (job 231, submetido às 18h; na fila atrás de dois jobs de outros usuários de até 2 dias, com só o
PC c4 no ar). `baterias/b4c_kl_fixo.yml`, cerca de 12h de GPU:
1. `b4c_exploiter`: 50M contra o `my_team`, que joga como no torneio. O `my_team` é explorável?
2. `b4c_geracao2`: 100M a partir do `my_team` com a receita do KL fixo. Em metade dos updates do self-play, o
   adversário é uma rede fixa: as duas seeds do KL fixo, o KL fixo do GKBug ou o exploiter do item 1.
3. Seeds 3 a 5 da receita inteira: a destilação do PassingMain_v2 e 100M de KL fixo a partir dela. Com as
   seeds 1 e 2 da `b4b`, são as 5 que os slides de boas práticas pedem.

A geração 2 passou numa miniatura na CPU, inclusive no caminho com as redes fixas jogando como no torneio.

**No Mac** (CPU, começou às 18h05): a destilação do planejador (`treino/destila_plano.py`, sem commit).
- O planejador com o simulador (H=16) joga com o `my_team` 16 partidas contra cada um dos 9 do GRF MARL e
  contra a IA, e a rede aprende as escolhas dele.
- Só o ator muda: cross-entropy nas decisões do portador e KL para a própria política nos outros estados.
- Depois vem a política pura original × ajustada no cuju e a arena (torneios da `b4b` e do GRF MARL).
- Risco: o planejador conhece o adversário exatamente, e a rede pode decorar respostas a esses 10 times.

## 2026-11-10 — A destilação do planejador não melhora o `my_team`

**O que rodou** (Mac, CPU, 09/11 das 18h05 às 19h10; `treino/destila_plano.py`, sem commit; saída em
`runs/b4c_plano/plano_kl_fixo_s2/`). O planejador com o simulador (H=16) jogou com o `my_team` 16 partidas contra
cada um dos 9 do GRF MARL e contra a IA: 95.365 decisões do portador, 23% delas trocadas pelo planejador. Depois,
5 épocas só no ator: cross-entropy nas escolhas do planejador e KL para a própria política em 120 mil estados de
âncora.

**O que os números mostraram.**
- O planejador é bem melhor que a rede no cuju: saldo médio de **+3,69** contra os 10, contra **+1,21** da política pura.
- A rede não aprendeu as trocas. Na validação (10% separados), a ajustada reproduz só **2,9%** das jogadas
  trocadas, e o acerto nas que o planejador manteve cai de 78,5% para 70,1%. As trocas não parecem previsíveis
  pela observação: o planejador decide sabendo exatamente o que o adversário vai fazer.
- Política pura no cuju (32 partidas por adversário): **+1,21 → +1,27**, com ganho contra os GKBug v2/v3
  (+1,22 → +1,78) e o 3-1_formation, e perda contra o GKBug_v1 (+0,69 → −0,09).
- Arena, `arena.check` PASS (`relatorio/arena/b4c/`):
  - torneio da `b4b` (20 partidas por par): 1º com 1303 [1263–1339], o `my_team` 2º com 1278; −0,3 no
    confronto direto;
  - GRF MARL (10 por par, 38 times): 1º com 1362 [1319–1405], o `my_team` 2º com 1352 [1318–1400]; 0,0 no
    confronto direto; saldo médio contra os 9 de **+1,40** (o `my_team` faz +1,56); pior contra o defense_v3 (+0,2).
  - O torneio foi interrompido às 19h50 (o Fred precisou fechar o Mac) e retomado em 10/11 pelo `matches.jsonl`,
    sem nenhuma derrota por erro.

**Decisão.** Não troca o `my_team`: o rating sobe dentro do intervalo, mas o saldo contra os 9 e o confronto direto
não melhoram. Uma rodada de imitação não transfere a vantagem do planejador para a rede reativa. A informação que
falta à rede, quem é o adversário e como ele joga, é a que a memória da partida tenta dar (próxima entrada).

## 2026-11-10 — Memória da partida implementada; braço `b4c_memoria` na bateria do job 231

**Motivo.** Pedido do Fred. O `my_team` só vê o instante atual e não tem como reconhecer o estilo do adversário.
No campeonato, os adversários são desconhecidos; o `seletor_v2`, com uma memória que troca de rede, teve o
melhor saldo médio contra os 9 (DIARIO, 08/11). A destilação do planejador (entrada anterior) também apontou
para a mesma falta.

**O que foi feito** (`treino/memoria.py`, sem commit).
- **A. Médias em várias escalas.** 22 sinais do time: bola (posição, altura, velocidade), posse, adversário
  parado com a bola, linha deles (x médio, mínimo e máximo, largura, velocidade, goleiro), distâncias até a
  bola e o x médio nosso. Cada sinal vira médias móveis com meias-vidas de 4, 16, 64, 256 e 1024 passos e
  a média da partida inteira: 132 entradas no fim da observação, as mesmas para os 4 jogadores. Cada média
  começa como média simples (alfa = max(alfa_h, 1/n)), e a memória zera a cada partida (`reset()` na arena).
  Os sinais não mudam no espelho de cima para baixo, então as partidas espelhadas do treino continuam valendo.
- **B. Cabeça auxiliar.** Sobre a última camada oculta do ator, uma saída que adivinha contra quem é a partida:
  a IA, cada um dos 9 do GRF MARL ou o template. A loss é cross-entropy com peso 0,05. O self-play fica de
  fora, porque o adversário dele muda a cada update. A cabeça não vai para a submissão.
- **A rede parte do `my_team`.** `rede.amplia` acrescenta as entradas com pesos zero, e a política fica
  idêntica até o treino mexer nelas. A normalização das entradas novas sai do primeiro rollout. O PPO não
  muda: a memória é parte da observação.

**Testes.**
- `treino/testes.py`: a memória do `agent.py` (numpy) é igual à do treino (torch) bit a bit, dos dois lados,
  em 700 passos. Os sinais não mudam no espelho. A rede ampliada dá os mesmos logits e o mesmo valor que a
  original.
- Miniatura na CPU (4 updates com a receita da geração 2): o self-play jogou contra snapshots com memória, a
  loss da cabeça caiu de 1,61 para 1,47, e os pesos da memória saíram do zero.
- `arena.check` da miniatura exportada: PASS, probe **3200/3200**. Com memória, o probe grava todos os passos,
  porque o estado anda um passo por `act`. A média de `act` é 0,16 ms.
- O que já existia não mudou: o probe do `my_team` atual dá 800/800 com o `agent.py` novo, e o treino sem
  memória roda igual.

**Na fila.** `b4c_memoria` em `baterias/b4c_kl_fixo.yml`, logo depois da `b4c_geracao2`. É a mesma
configuração (100M a partir do `my_team`, KL fixo, pool com os nossos melhores e o exploiter), com
`memoria=true` e `aux_adv=0.05`. A comparação direta com a geração 2 isola o efeito da memória. Para rodar no
job 231, o código precisa estar no GitHub antes da passada: o `fila.sbatch` faz `git pull` no começo.

**Atualização, 12h55.** O job 231 começou às 11h59 no a4, que nunca tinha rodado o cuju: o autoteste levou 25
min (50 s no c4). Às 12h33 o a4 e o a3 pararam de responder ao SLURM, e o job travou nos testes antes de
qualquer treino. Com o ok do Fred, ele foi cancelado e reenviado sem as máquinas da fileira "a" como **job 233**,
que começou na hora no c3 com a mesma fila (commit 34254d8).
O 233 falhou em 1 min, nos testes do projeto: o `testa_rede_ampliada` exigia logits iguais bit a bit, e no x86
do LAB150 a camada mais larga soma em outra ordem (diferença de 4e-9 nos logits e 2e-7 no valor, a mesma ação).
O teste passou a aceitar diferença de arredondamento (< 1e-5) com a mesma ação. Reenviado como **job 234** (c3, commit
166e733) às 13h20: os testes passaram e a fila seguiu para os runs.

## 2026-11-10 — O Omega Student, do André, vence os nossos no cuju

**O que é.** O melhor modelo do André (Omega Student, recebido pelo Fred em 10/11) é uma rede do time destilada num
aluno MLP com memória: o estado atual e o de 1, 2, 4… 128 passos atrás, com camadas int8, sorteando à
temperatura 0,5. O zip veio **sem `weights/team_network.pt`**, e o `agent.py` dele quebra ao carregar. Pelo
`decision.json` e pelo manifest, o aluno joga a partida inteira depois do primeiro passo. Aqui ele jogou todos os
passos, por um wrapper fora do repositório que reproduz o `act` dele. O código foi lido antes de rodar: só numpy
e torch, e os pesos são carregados com `weights_only=True`.

**Como medimos.** No cuju, com as nossas pastas exportadas do torneio (determinísticas, com o anticongelamento),
16 partidas de cada lado contra cada adversário, com as mesmas seeds nas duas metades. Saldo do ponto de vista do
Omega, com IC 95%:

| contra | saldo do Omega | gols | V-E-D do Omega |
|---|---|---|---|
| `my_team` (`b4b_kl_fixo_s2`) | +0,66 [−0,06, +1,37] | 2,28–1,62 | 19-5-8 |
| planejador destilado (`b4c_plano_kl_fixo_s2`) | +0,47 [−0,07, +1,01] | 1,91–1,44 | 16-7-9 |
| KL fixo s1 (`b4b_kl_fixo`) | +1,28 [+0,55, +2,01] | 2,69–1,41 | 21-3-8 |
| aluno do passe (`b4_dest_passe`) | +1,12 [+0,54, +1,71] | 2,34–1,22 | 22-4-6 |
| **média contra os 4** | **+0,88 [+0,56, +1,21]** | | 78-19-31 em 128 |
| template | +3,53 [+2,85, +4,21] | 4,56–1,03 | 29-3-0 |

No renderizador (gravações de uma partida cada; 2 seeds por lado), o placar oscilou muito. Uma partida ao vivo
`my_team` × Omega terminou 0–1. Com poucas seeds, as gravações à esquerda pareceram favorecer os nossos. O teste com
o controle padrão mostrou que é sorteio: as mesmas seeds repetem os placares, e as novas dão vitória ao Omega.

**Leitura.** É o primeiro adversário de fora que vence o `my_team` com consistência: o `my_team` não perde de nenhum
dos 9 do GRF MARL. Os dois que resistem melhor são o `my_team` e o planejador destilado, ambos com IC que ainda
toca o zero. Ressalvas:
- é o cuju, não a arena;
- o Omega sorteia à temperatura 0,5;
- é o aluno, não a rede do time, que deve ser mais forte.

O que fazer com isso: medir na arena; pôr o Omega como adversário fixo (`pool_fixos`) ou como adversário de
avaliação numa próxima geração. A memória dele (128 passos) é do mesmo tipo da que entrou no `b4c_memoria`.

**Na arena** (torneio do GRF MARL com o Omega como 39º time, 10 partidas por par, saída em `runs/arena_omega/`,
fora do git; `arena.check` PASS, 0,87 ms por `act`, nenhuma derrota por erro):
- o Omega fica em 1º com 1418 [1376–1463]; depois vêm o planejador destilado (1354), o `my_team` (1342) e o KL
  fixo s1 (1304);
- contra os 9 do GRF MARL ele faz **+3,10** em média e vence todos (o pior é o GKBug_v0, +1,5). O `my_team` faz
  +1,56 e empata com o GKBug_v0;
- no confronto direto, perto de zero: +0,4 contra o `my_team`, −0,4 contra o planejador, +0,1 contra o KL fixo
  s1 e +2,1 contra o aluno do passe;
- contra a IA (builtin), +3,9.

**Decisão.** O André permitiu treinar contra o modelo dele (10/11). Próximo passo: a `b4d_omega`, uma geração a
partir do `my_team` com o Omega como adversário, com e sem memória.

## 2026-11-10 — `b4d_omega`: treinar contra o Omega Student

**Motivo.** O Omega Student é o único adversário conhecido que vence o `my_team` (entrada anterior), e o André
permitiu treinarmos contra ele. O Fred quer focar no melhor time; as seeds 3 a 5 ficam para depois.

**O que foi feito.**
- `treino/omega.py` (`PoliticaOmega`): o aluno do André em lote no cuju, com a interface da `PoliticaGRF`. A rede
  é montada do nosso lado e os pesos vêm com `weights_only=True`; nenhum código dele roda no treino.
  - A saída é igual à da `StudentNetwork` dele (diferença 0,0).
  - As entradas (estado do time, defasagens de 1 a 128 passos, visão de cada camisa) são iguais às do numpy dele,
    bit a bit, dos dois lados (`treino/testes.py`, só onde a pasta existe).
  - `grf_marl.politica_externa` escolhe entre ela e a `PoliticaGRF` pela pasta, no ambiente, na avaliação e no PPO.
- **Contra o `my_team`, a versão em lote joga como a original:** nas mesmas seeds (3 × 32 partidas, o Omega à
  direita), o `my_team` faz −0,25/−0,25/−0,12 contra a versão em lote (float) e −0,91/−0,19/−0,19 contra a
  original (int8, um dict por jogador). Médias de −0,21 e −0,43, dentro do erro.
- `baterias/b4d_omega.yml`: 100M a partir do `my_team`, com a receita da `b4c_geracao2`, mas com o Omega em ~17% do
  lote. Ele é listado 4 vezes entre os 13 adversários do GRF MARL, que somam 55%; o resto é 30% self-play, 10%
  template e 5% IA. O pool fixo usa só checkpoints do git, e a avaliação inclui o Omega. São dois braços:
  `b4d_omega` (sem memória) e `b4d_omega_memoria`. Os dois passaram na miniatura (CPU, 4 updates): o Omega joga no
  lote e na avaliação, e a cabeça auxiliar vê 12 classes, com o Omega entre elas.

**Plano.** O braço sem memória roda na conta do Daniel e o com memória na do Fred. A pasta `teams/omega_aluno`
é copiada à mão em cada conta.

**Na fila, 16h55.** Com o ok do Fred, o job 234 foi cancelado e a fila reenviada sem as seeds 3 a 5 como **job
239** (c3, commit 4585f8f). O cancelamento foi logo depois do `retomada.pt` da `b4c_memoria`, então quase nada se
perdeu. A fila agora é: o resto da `b4c_memoria` e depois o `b4d_omega_memoria`. A `b4c_geracao2` já tinha
terminado.
- `teams/omega_aluno` foi copiada para a conta do Fred, com o mesmo SHA-256 do `student.pt`.
- Os testes do job passaram, inclusive o do Omega, bit a bit também no x86 do lab.
- **Primeiro sinal da memória:** na `b4c_memoria`, com 17M de passos, a cabeça auxiliar acerta **80%** de quem é
  o adversário. Por sorteio seriam ~9%, com 11 classes. A memória reconhece o adversário; falta saber se vira gol.
- **A retomada falhou no job 239.** A `b4c_memoria` quebrou em 0 min ao continuar do `retomada.pt`: "RNG state must
  be a torch.ByteTensor". O arquivo é carregado na GPU, e o estado do gerador do torch precisa estar na CPU. É a
  primeira retomada de verdade na GPU, e o bug era antigo. A fila seguiu para o `b4d_omega_memoria`. Corrigido no
  `ppo.py` (`.cpu()`). A próxima passada da fila retoma a memória dos 17,8M e depois roda a `b5_grande`.

## 2026-11-10 — Jogar sorteando (T=0,3) ou com a média de 3 redes sobe contra o GRF MARL no cuju

**Motivo.** Pedido do Fred: o que ainda não exploramos, começando pelo que não precisa de treino. O Omega Student,
que nos vence, sorteia as ações à temperatura 0,5; o nosso agente sempre joga a mais provável.

**Como medimos** (Mac, cuju, `scratchpad/ajuste_jogo/avalia_variantes.py`, fora do repositório). São 32 partidas
contra cada um dos 9 do GRF MARL, o Omega e o template, com as mesmas seeds para todas as variantes, e o confronto
direto com o `my_team` (32 partidas, os dois lados). O anticongelamento ficou igual.

| variante | média x 9 | − base | Omega | template | x `my_team` |
|---|---|---|---|---|---|
| base (`my_team`, a ação mais provável) | +1,12 | | −0,25 | +4,16 | |
| T=0,3 | +1,54 | +0,42 | −0,56 | +4,25 | +0,16 [−0,33, +0,65] |
| T=0,5 | +1,17 | +0,04 | −1,06 | +3,41 | −0,03 |
| T=1,0 | −0,63 | −1,76 | −2,81 | +1,22 | −1,62 |
| conjunto `my_team` + planejador | +1,19 | +0,07 | −0,62 | +3,81 | +0,34 |
| conjunto `my_team` + KL fixo s1 | +1,38 | +0,25 | −0,75 | +4,25 | −0,31 |
| conjunto dos 3 | +1,47 | +0,35 | −0,50 | +4,72 | −0,19 |

**Leitura.**
- Sortear pouco (T=0,3) e a média de 3 redes sobem contra o GRF MARL, cerca de 3 erros-padrão acima da base.
- Sortear muito (T=1,0) piora tudo.
- Contra o Omega nenhuma variante melhora: as diferenças ficam dentro do erro, de ±0,45.

**Exportação.** O `treino/exportar.py` agora aceita várias redes (um conjunto) e `--temperatura`. Com temperatura,
o gerador é semeado a cada partida e o probe é gravado pelo próprio `agent.py`, em todos os passos. A rede é
conferida antes contra o torch, na ação mais provável. O `my_team` exportado de novo reproduz o probe antigo
800/800. As três variantes passam no `arena.check`: `jogo_T03` (3200/3200, 0,16 ms), `jogo_conj3` (800/800,
0,21 ms) e `jogo_conj3_T03` (3200/3200, 0,24 ms). Um torneio da arena com elas, o GRF MARL, o Omega, o `my_team`,
o planejador e o template está rodando (`runs/arena_jogo/`).

**Na arena** (16 times, 10 partidas por par; 480 partidas das variantes, nenhuma derrota por erro):

| time | rating [IC 95%] | média x 9 | Omega | template | x `my_team` |
|---|---|---|---|---|---|
| Omega (referência) | 1321 [1270, 1380] | +3,10 | | +3,2 | +0,4 |
| planejador destilado | 1233 [1185, 1290] | +1,40 | +0,4 | +2,2 | 0,0 |
| conjunto dos 3, T=0,3 | 1227 [1183, 1278] | +1,47 | −0,9 | +4,0 | +0,3 |
| `my_team`, T=0,3 | 1219 [1174, 1277] | +1,33 | +0,2 | +4,0 | +0,7 |
| `my_team` | 1197 [1150, 1254] | **+1,56** | −0,4 | +4,0 | |
| conjunto dos 3 | 1188 [1138, 1240] | +1,30 | −0,6 | +3,1 | −0,4 |

**Decisão.** O ganho do cuju não se repetiu na arena. Contra os 9, o `my_team` continua o melhor (+1,56), e os
ratings dos nossos se sobrepõem. O T=0,3 vence o `my_team` por +0,7 e o Omega por +0,2, mas são 10 partidas
(erro de ~±0,5). Sem evidência para trocar: o `my_team` fica. Sortear e juntar redes não é o caminho para vencer o
Omega; a aposta segue nos treinos (memória, Omega no lote e a rede grande).

**Também pronto: `baterias/b5_grande.yml`**, com a `obs_v3` em `treino/features.py`.
- **A `obs_v3`:** a `obs_v2` mais a posição relativa dos 10 jogadores e a distância até cada um. Testada bit a bit
  e no espelho.
- **A bateria:** uma rede de 3 x 512 com memória aprende a jogar como o `my_team` (o professor agora pode ser um
  `.pt` nosso) e depois faz 100M de PPO com KL fixo para ele, contra os adversários da `b4d`.
- **Miniaturas:** as duas fases rodaram na CPU.

## 2026-11-10 — O exploiter não acha buraco no `my_team`; a geração 2 vence o `my_team`; liga com exploiters, rodada 1

**Motivo.** O André (de outra equipe) avisou o Fred que o nosso time ainda se parece muito com os modelos do GRF
MARL. Quem treinar com base neles, como nós, pode explorar o nosso estilo. A sugestão dele: um ciclo de exploiters
contra a nossa rede, que obriga o time a fechar os buracos e criar um estilo próprio que ainda vence.

**O que os runs da `b4c` (LAB150, job 220/234, 09–10/11) já mostram,** na arena, com 20 partidas cada:

| partida | V-E-D | gols | saldo |
|---|---|---|---|
| `b4c_exploiter` × `my_team` | 6-5-9 | 33–35 | −0,10 |
| `b4c_geracao2` × `my_team` | 11-4-5 | 27–12 | **+0,75** |
| `my_team` × Omega | 7-5-8 | 35–40 | −0,25 |
| `b4c_geracao2` × Omega | 7-4-9 | 25–34 | −0,45 |

- **O exploiter não achou buraco.** Ele perdeu do `my_team` durante todo o treino no cuju (de −0,2 a −0,6) e
  também na arena. Mas ele partiu do próprio `my_team`. Hipótese do Fred: uma política convergida, com pouca
  exploração e a taxa de aprendizado caindo, não arrisca. O exploiter do aluno do GKBug, que também partiu do
  alvo, achou buraco (+1,60), mas aquele alvo era fraco. No AlphaStar, os exploiters partem da versão por imitação.
- **Uma rodada do ciclo já funcionou.** A geração 2, que teve o exploiter e os nossos melhores como adversários,
  vence o `my_team`. Contra o Omega ela não melhora (dentro do erro).
- **Estilo:** o `my_team` concorda com o PassingMain_v2 em ~42% das ações (`acerto_prof` nos treinos da `b4c`).
  Não é cópia, mas segue ancorado nele (KL 0,2 fixo) e é escolhido pelo saldo contra o GRF MARL.

**A rodada 1 (`baterias/b8_liga.yml`, para a conta do Daniel).** O principal de partida (M0) é a geração 2,
versionada em `relatorio/dados/b4c_kl_fixo/campeao_geracao2.pt`.
- **Dois exploiters de M0** (75M cada, todas as partidas contra M0 jogando como no torneio, entropia 0,01 em vez
  de 0,005, taxa de aprendizado constante):
  - um parte do aluno do passe s1, antes de qualquer PPO;
  - o outro parte da liga s1, de outra linhagem, que nunca imitou o GRF MARL.
- **O principal** (100M a partir de M0): os exploiters, M0, o `my_team` e o aluno do passe somam 60% do self-play.
  O GRF MARL fica com 30% do lote (era 50–55%) e o Omega com 10%. O KL para o PassingMain_v2 cai de 0,2 para 0,1.
  O `acerto_prof` mede o estilo se afastando.
- **Portão:** o principal só substitui M0 se vencer M0 na arena sem piorar contra o Omega, o template e o GRF MARL.
- **Miniaturas:** os três rodaram na CPU.

## 2026-11-11 — Job 239: a memória, o treino contra o Omega e a rede grande destilada não passam da geração 2

**O que rodou.** O job 239 (LAB150, c3, 10/11 16h55 → 23h08 BRT) terminou a fila: a retomada da `b4c_memoria` (de 17,8M,
depois da correção do gerador do torch), a `b4d_omega_memoria` e a `b5_grande`. Cada run de 100M levou ~78 min de
treino e 48–66 min de avaliação. A `b5_grande_dest` (50M) levou 42 + 40 min. Os runs estão no Mac, sem os
checkpoints intermediários:
- `runs/b4c_kl_fixo/b4c_memoria`: a receita da geração 2 com memória, a partir do `my_team`;
- `runs/b4d_omega/b4d_omega_memoria`: o Omega em ~17% do lote, com memória;
- `runs/b5_grande/b5_grande_dest`: rede de 3 x 512 com `obs_v3` e memória, destilada do `my_team`.

**A `b5_grande` (o PPO da rede grande) caiu em 9 min,** depois de escalonar:
`TypeError: unsupported operand type(s) for -: 'str' and 'float'` no cálculo da taxa de aprendizado.
- **Causa:** o lançador passa cada valor como `json.dumps(valor)`, e o `ppo.py` lia com `yaml.safe_load`. O
  `lr_final: 0.00003` vira `3e-05`, e o YAML 1.1 só lê número com ponto: virou texto.
- **Por que só agora:** é o primeiro run com um valor abaixo de 1e-4 no `set` da bateria. O mesmo valor no
  `gpu_base.yml` é lido direto do arquivo, como número.
- **Correção:** o `--set` do `treino/ppo.py` tenta `json.loads` antes do YAML (`--set lr=3e-4` também passa a dar
  número). Os testes passaram. Uma miniatura da `b5_grande` com o argv exato do lançador rodou, com
  `lr_final: 3.0e-05` no `config.yml`.

**Cuju, com o anticongelamento do `agent.py`.** Confronto direto com os dois lados (64 partidas); contra o Omega,
32 partidas com a seed 7 do Omega e, depois, 96 (3 seeds):

| candidato | × `my_team` | × geração 2 | × Omega (32) | × Omega (96) |
|---|---|---|---|---|
| `b4c_memoria` | +0,16 [−0,17, +0,49] | +0,03 [−0,24, +0,30] | −0,44 ± 0,38 | |
| `b4d_omega_memoria` | +0,14 [−0,23, +0,51] | −0,06 [−0,46, +0,34] | −0,31 ± 0,30 | |
| `b5_grande_dest` | +0,02 [−0,32, +0,35] | −0,42 [−0,75, −0,10] | +0,66 ± 0,32 | −0,36 |
| `b4c_geracao2` | **+0,53 [+0,15, +0,91]** | | −0,53 ± 0,25 | 0,00 |
| `my_team` | | | | −0,27 |

**Arena, 20 partidas cada:**
- `b5_grande_dest` × `my_team`: 9-3-8, gols 35–30, saldo +0,25;
- `b5_grande_dest` × Omega: 5-3-12, gols 35–46, saldo −0,55. Na mesma arena, o `my_team` fez −0,25 e a geração 2
  fez −0,45 (10/11).

`arena.check` da rede grande: PASS, probe 3200/3200, `act()` 0,52 ms.

**O que os números mostram.**
- **A memória não acrescenta:** com a mesma receita, ela empata com a geração 2 sem memória (+0,03). A cabeça
  auxiliar acerta o adversário em 81% das partidas (86% na `b4d`), mas a política não usa isso para jogar melhor.
- **Treinar contra o Omega não ensina a vencê-lo,** mesmo com ele em ~17% do lote. Na avaliação do treino, o saldo
  contra ele foi de −0,28 (5M) para −0,36 (100M).
- **A rede grande aprende a jogar como o `my_team`:** 85% das ações iguais e KL 0,03 no fim da destilação, e empate
  no confronto direto, no cuju e na arena. Sem o PPO, ela ainda não mostra se a capacidade e a visão a mais rendem.
- **O +0,66 da rede grande contra o Omega era seed.** Com 96 partidas, ela fica em −0,36. A avaliação do treino,
  sem anticongelamento, dava −0,52.
- **Ninguém vence o Omega com segurança.** A geração 2 é a única que empata em 96 partidas (0,00), mas na arena faz
  −0,45 em 20.

**Decisão.**
- Nenhum dos três substitui o `my_team`. A geração 2 segue como a candidata: vence o `my_team` no cuju (+0,53, IC
  acima de zero) e na arena (+0,75). Falta o torneio GRF MARL dela na arena para fechar o portão.
- A `b5_grande` volta para a fila do LAB150 depois do commit da correção.

## 2026-11-11 — O PPO da rede grande sobe no fim; os exploiters da liga não acham buraco na geração 2; torneio no cuju no LAB150

**`b5_grande` (job 250, c3, 11/11 12h43 → 15h41 BRT).** São 100M de PPO a partir da destilação, com KL 0,2 para o
`my_team`; levou 173 min (85 de treino). Run em `runs/b5_grande/b5_grande`. Avaliação do treino (32 partidas, sem
anticongelamento):

| | 5M | 31M | 58M | 84M | 100M |
|---|---|---|---|---|---|
| × `my_team` | −0,14 | −0,39 | −0,06 | +0,48 | +0,44 |
| × Omega | −0,91 | −0,33 | −0,33 | −0,27 | −0,06 |
| média × 3 do GRF MARL | +0,03 | +0,31 | +0,18 | +0,37 | +0,60 |

Ainda subia no fim, com a taxa de aprendizado já no mínimo (3e-5). Com o mesmo protocolo, o `my_team` fez +0,46
contra os 3 do GRF MARL e a geração 2, +0,71.

**Liga, rodada 1 (`b8_liga`, conta do Daniel, job 255, c4, desde 15h26 BRT).** Os dois exploiters treinaram 75M cada,
em 76 min, só contra M0 (a geração 2). Na avaliação do treino:
- **`b8_exp_aluno`** (parte do aluno do passe): piora contra M0, de −0,61 (5M) para −1,72 (75M);
- **`b8_exp_liga`** (parte da liga, outra linhagem): melhora, mas segue perdendo, de −2,33 para −1,52.

É o terceiro exploiter que não acha buraco nos nossos (depois do `b4x_exploiter` e do `b4c_exploiter`). Partir de
uma versão anterior, de outra linhagem, com o dobro da entropia e a taxa de aprendizado constante não bastou. O
principal (`b8_principal_r1`) começou às 18h04. Nos 5M: −0,28 contra M0 e +1,39/+1,62 contra os exploiters.

**Como lemos os runs do Daniel.** A pasta `~/anticuju` dele no lab é legível para a nossa conta, e o `.env` não é
(`-rw-------`, como o nosso). Os runs dele também vão para o nosso projeto no W&B. Nada precisa passar por fora.

**Torneio para escolher o `my_team`, no cuju e no lab.**
- **Por que não a arena no lab:** o LAB150 não tem Docker, nem Apptainer/Singularity, nem as bibliotecas de
  sistema para compilar o GRF. A arena no Mac (4 workers, ~16 s por partida em cada um) levaria ~55 min para 3
  candidatos com 20 partidas por par, e o Mac do Fred não pode ficar ligado tanto tempo.
- **Como roda no cuju:** o cuju é o mesmo motor, bit a bit. O `experimentos/scripts/torneio_cuju.py` joga cada
  candidato contra os 9 do GRF MARL, o Omega e o template (4 seeds × 32 partidas por par) e contra cada outro
  candidato (4 × 64, os dois lados). Os nossos jogam como o `agent.py` exportado. O torneio retoma de onde parou.
  A arena fica para confirmar o vencedor (`arena.check` + 20 partidas contra o `my_team` e o Omega).
- **Candidatos:** `my_team`, geração 2, `b5_grande`, `b8_principal_r1` (lido da pasta do Daniel) e
  `b5_grande_geracao2`.

**`b5_grande_geracao2` (novo, mesma bateria).** São mais 100M para a rede grande, com a taxa de aprendizado
recomeçando em 3e-4. Em metade do self-play, ela joga contra a geração 2, o `my_team`, o aluno do passe e a própria
`b5_grande`, todos jogando como no torneio. O resto do lote é o da `b5_grande`. Miniatura na CPU ok.
- **Fila do LAB150 (1 job por pessoa):** primeiro `b5_grande_geracao2` (~3h), depois o torneio (~1h, só CPU). O
  principal do Daniel deve acabar por volta das 21h, antes do torneio começar.

## 2026-11-12 — Torneio no cuju: o principal da liga (rodada 1) é o melhor em tudo e vence o `my_team` também na arena

**O que rodou.**
- **Job 260** (nossa conta, PC b6, 11/11 18h48 → 22h40 BRT):
  - `b5_grande_geracao2`: 173 min (85 de treino, 88 de avaliação);
  - o torneio no cuju (`experimentos/scripts/torneio_cuju.py`): 260 tarefas em 40 min, 6 processos × 2 threads.
- **Job 255** (conta do Daniel, PC c4, 11/11 15h26 → 20h55): a `b8_liga` inteira. Pelo relatório do Daniel:

| run | passos | treino | avaliação | total |
|---|---|---|---|---|
| `b8_exp_aluno` | 75M | 51,5 min | 16,8 min | 76 min |
| `b8_exp_liga` | 75M | 50,8 min | 16,7 min | 76 min |
| `b8_principal_r1` | 100M | 75,1 min | 87,8 min | 172 min |

Os runs da liga foram copiados da pasta dele no lab para `runs/b8_liga/`, e o W&B tem os runs `obln797f`,
`q3sotf1b` e `wsro869u`. Os checkpoints dele abrem com `weights_only=True`, ou seja, só com tensores e tipos simples.

**O torneio** (`relatorio/dados/torneio_cuju/resumo_1111.md`). É o saldo por partida do candidato da linha, com IC
95%. Contra cada externo foram 128 partidas (4 seeds × 32); entre os candidatos, 256 (os dois lados):

| candidato | × 9 GRF MARL | pior dos 9 | × Omega | × template | × `my_team` | × geração 2 | × principal |
|---|---|---|---|---|---|---|---|
| `my_team` | +1,26 [+1,16, +1,37] | +0,03 (defense_v3) | −0,39 [−0,73, −0,05] | +4,09 | — | −0,16 | −0,66 |
| geração 2 | +1,32 [+1,21, +1,43] | +0,01 (defense_v3) | −0,05 [−0,34, +0,25] | +3,59 | +0,16 [−0,02, +0,35] | — | −0,48 |
| `b5_grande` | +1,28 [+1,17, +1,38] | +0,03 (defense_v3) | +0,05 [−0,24, +0,35] | +4,58 | +0,30 [+0,13, +0,47] | 0,00 | −0,17 |
| `b5_grande_geracao2` | +1,21 [+1,10, +1,32] | +0,12 (defense_v3) | −0,05 [−0,36, +0,27] | +4,41 | +0,23 [+0,06, +0,41] | +0,19 | −0,21 |
| **`b8_principal_r1`** | **+1,48 [+1,36, +1,59]** | +0,06 (defense_v3) | **+0,45 [+0,14, +0,75]** | +4,42 | **+0,66 [+0,48, +0,84]** | **+0,48 [+0,30, +0,67]** | — |

**Confirmação na arena** (Mac, 20 partidas cada). O `arena.check` do principal deu PASS (probe 800/800, `act()`
0,14 ms):
- × `my_team`: 12-5-3, gols 36–19, **+0,85 [+0,29, +1,41]**;
- × Omega: 7-5-8, gols 38–38, **0,00 [−0,88, +0,88]**. Na mesma arena, o `my_team` fez −0,25, a geração 2 −0,45 e a
  rede grande destilada −0,55.

**O que os números mostram.**
- **A ordem é transitiva e cada geração soma:** `my_team` < geração 2 ≈ `b5_grande` < principal. A geração 2 fica
  +0,16 acima do `my_team` no cuju (+0,75 na arena), e o principal fica +0,48 acima da geração 2.
- **O principal é o primeiro dos nossos a vencer o Omega com o IC acima de zero** no cuju (+0,45), e na arena
  empata. É também o melhor contra os 9 do GRF MARL e não perde de nenhum deles: o pior é defense_v3, com +0,06.
- **O ganho não veio dos exploiters.** Eles já perdiam da geração 2, e o principal treinou contra sparrings fracos.
  O que mudou em relação à geração 2:
  - o GRF MARL ocupa 30% do lote, e não 50–55%;
  - o Omega entra com 10% do lote;
  - o KL para o PassingMain_v2 cai de 0,2 para 0,1;
  - o `my_team` e a geração 2 entram no pool.

  O estilo não se afastou do PassingMain_v2: o `acerto_prof` foi de 0,40 para 0,44. Na leitura do Daniel, o que
  segura o estilo é o ponto de partida e o GRF MARL no lote, mais que o KL.
- **Os exploiters se desfizeram em vez de se especializar** (análise do Daniel):
  - a entropia subiu de 1,69 para 2,31 no `exp_aluno` e de 1,05 para 2,40 no `exp_liga` (o máximo com 19 ações é
    2,94);
  - eles pioraram também contra a IA: o `exp_liga` foi de +2,81 para +1,00 sem sortear;
  - a recompensa por passo ficou negativa o treino todo, porque o alvo era forte demais.

  Com entropia 0,01, taxa de aprendizado constante e nenhuma âncora, o bônus de entropia venceu o sinal de ganhar.
  Dos 6 exploiters que já rodamos, só o do aluno do GKBug achou buraco, e o alvo dele era fraco.
- **A rede grande não paga o custo.** A `b5_grande` vence o `my_team` (+0,30) e empata com a geração 2. Mais 100M com
  a receita da geração 2 (`b5_grande_geracao2`) não a melhoram: −0,13 contra ela e +1,21 contra os 9 do GRF MARL.
  É a mesma força da rede pequena, com cerca de 4 vezes mais parâmetros.
- **Cuju × arena:** a geração 2 × `my_team` deu +0,16 no cuju (256 partidas) e +0,75 na arena (20). O principal ×
  `my_team` deu +0,66 e +0,85. O sinal concorda; a arena, com 20 partidas, tem IC de ±0,6.

**Outros.** O `remoto/lab150/instalar.sh` cria o venv com o Python do uv (`--managed-python`). A máquina de acesso
tem um Python 3.12 do sistema que os PCs da sala não têm, e o job 251 do Daniel falhou por isso. A nossa conta
funcionava porque o venv já usava o Python do uv.

**Decisão.** O `b8_principal_r1` passa no portão da liga: vence M0 e o `my_team` no cuju (IC acima de zero) e na
arena, e não piora contra o Omega, o template e o GRF MARL. É o candidato a `my_team` (decisão do Fred). A linha da
rede grande para.

## 2026-11-12 — `my_team` passa a ser o principal da liga, rodada 1; rodada 2 nas duas contas; medida de vício e estilo

**Troca do `my_team`** (decisão do Fred). O `b8_principal_r1` passou no portão da liga (entrada anterior). O
checkpoint está versionado em `relatorio/dados/b8_liga/campeao_principal_r1.pt` e foi exportado para `my_team/`
(`team: anticuju`). `arena.check` PASS: probe 800/800, `act()` 0,13 ms em média.

**Vício e estilo** (pedido do Fred: buscar um estilo próprio sem ficar viciado em vencer só o GRF MARL ou só o Omega).
Duas medidas novas no torneio no cuju (`experimentos/scripts/torneio_cuju.py`):
- **Reservados** (`--reservado`): redes que nunca entram no treino nem no pool da linha atual e nunca imitaram o GRF
  MARL: a liga s1, o 1→4 s3 e a receita v2. São mais fracas, mas um saldo que sobe contra o GRF MARL e o Omega e cai
  contra elas é sinal de vício.
- **Estilo** (`avaliar(..., referencias=...)`): a fração das nossas ações iguais à ação mais provável do
  PassingMain_v2, do GKBug_v0 e do Omega no mesmo estado, medida nos jogos contra os reservados. É a mesma conta do
  `acerto_prof` do treino, e não muda o jogo: o saldo é idêntico com e sem a medida.
- **Primeira medida** (contra o template, 4 partidas): o principal joga igual ao PassingMain_v2 em 49% das ações, ao
  GKBug_v0 em 17% e ao Omega em 7%. Ainda é um estilo GRF MARL, e muito diferente do Omega.

**Rodada 2, em paralelo nas duas contas** (o lab permite 1 job por pessoa):
- **Conta do Fred: o principal** (`baterias/b8b_liga_r2.yml`, `b8_principal_r2`). São 100M a partir de M1 (o
  `my_team`), com:
  - KL 0,05 para o PassingMain_v2 (era 0,1);
  - PFSP fixo, sem código novo: dentro dos 40% de GRF MARL + Omega, o defense_v3 e o Omega (os dois em que M1 menos
    vence) pesam 3 vezes os outros. O total não sobe, para não viciar em nenhum dos dois;
  - a rede grande no pool, junto com M1, M0, o `my_team` anterior e o aluno do passe;
  - avaliação a cada 10M (sugestão do Daniel) e a liga s1 (reservada) acompanhada já no treino.
- **Conta do Daniel: os exploiters** (`baterias/b8c_exploiters_r2.yml`). Testam as duas correções que ele propôs,
  separadas:
  - `b8c_exp_ancora`: só a âncora. Parte da liga s1, com entropia 0,005, taxa de aprendizado caindo e KL 0,05 para a
    própria rede inicial; 75M contra M1;
  - `b8c_cur1` → `b8c_cur2` → `b8c_cur3`: âncora e currículo de alvos. Parte do aluno do passe e joga 25M contra o
    `my_team` anterior, depois 25M contra M0, depois 25M contra M1. Cada etapa parte da anterior e se ancora nela.
  - Um exploiter que vença M1 entra no pool do principal da rodada 3. Se a entropia passar de ~2,2, o run perdeu a
    política (limiar do Daniel).
- **Miniaturas:** os cinco runs rodaram na CPU com o argv do lançador.
- **Portão do principal novo:** vencer M1 no torneio no cuju (IC acima de zero) e na arena, sem piorar contra o GRF
  MARL, o Omega, o template e os reservados.

## 2026-11-12 — Rodada 2: o principal novo é melhor em tudo, sem vício; o estilo não se move

**O que rodou.** O job 270 (nossa conta, PC b6, 11h19 → 14h29 BRT) fez duas coisas:
- **`b8_principal_r2`:** 133 min, sendo 79 de treino e 44 de avaliação. Com a avaliação a cada 10M, ela caiu de 88
  para 44 min, como o Daniel previu.
- **O torneio no cuju** (`relatorio/dados/torneio_cuju/resumo_1211.md`): 248 tarefas em 50 min.

Os exploiters da rodada 2 rodam na conta do Daniel (job 278, desde 14h14).

**Torneio no cuju.** Contra cada externo foram 128 partidas; entre os candidatos e contra os reservados, 256:

| candidato | × 9 GRF MARL | pior dos 9 | × Omega | × template | × M1 | × reservados | ações iguais a PassingMain_v2 / GKBug_v0 / Omega |
|---|---|---|---|---|---|---|---|
| `my_team` de 09/11 | +1,26 | +0,03 | −0,39 | +4,09 | −0,66 | +6,53 | 43% / 21% / 9% |
| geração 2 | +1,32 | +0,01 | −0,05 | +3,59 | −0,48 | +6,27 | 43% / 20% / 9% |
| M1 (`my_team`) | +1,48 | +0,06 | +0,45 | +4,42 | — | +6,92 | 43% / 20% / 9% |
| **`b8_principal_r2`** | **+1,64 [+1,53, +1,75]** | **+0,56** | **+0,91 [+0,59, +1,24]** | **+5,98** | **+0,25 [+0,06, +0,43]** | **+7,68** | 42% / 19% / 9% |

**Arena** (Mac, 20 partidas cada). O `arena.check` do principal novo deu PASS (probe 800/800, `act()` 0,13 ms):
- × M1: 10-6-4, gols 24–19, +0,25 [−0,40, +0,90];
- × Omega: 11-4-5, gols 45–29, +0,80 [−0,08, +1,68]. Na mesma arena, M1 fez 0,00 e o `my_team` de 09/11, −0,25.

**O que os números mostram.**
- **O PFSP fixo funcionou onde mirou.** O pior dos 9 (defense_v3) subiu de +0,06 para +0,56, e o Omega de +0,45
  para +0,91, sem cair contra os outros do GRF MARL.
- **Não há sinal de vício.** Contra os reservados, que nunca entraram no treino, o saldo subiu de +6,92 para +7,68,
  e subiu contra cada um dos três. O ganho é geral, não só contra quem está no lote.
- **Contra M1 o ganho é pequeno:** +0,25 no cuju, com IC acima de zero em 256 partidas. Na arena o sinal concorda
  (10-6-4), mas 20 partidas não bastam para um efeito desse tamanho: com o desvio de ~1,4 gol por partida, seriam
  ~120 partidas para o IC sair do zero.
- **O estilo não se move.** As ações iguais às do PassingMain_v2 ficam em 42–43% em todas as gerações, do `my_team`
  de 09/11 até agora, mesmo com o KL caindo de 0,2 para 0,1 e depois 0,05. O mesmo vale para o GKBug_v0 (19–21%) e
  para o Omega (9%). O treino melhora o time dentro do mesmo estilo, que vem da destilação. O `acerto_prof` do treino
  mostra o mesmo: 0,44 no fim de M1 e 0,42 no fim do principal novo.

**Decisão** (do Fred, na entrada seguinte): o principal novo vira o `my_team`. Ele passa no portão do cuju e não
piora em nada; na arena, vence M1 sem significância.

## 2026-11-12 — `my_team` passa a ser o principal da rodada 2; rodada 3 sem KL; cada job do lab termina com o veredito

**Troca do `my_team`** (decisão do Fred). O `b8_principal_r2` está versionado em
`relatorio/dados/b8b_liga_r2/campeao_principal_r2.pt` e foi exportado para `my_team/`. `arena.check` PASS (probe
800/800, `act()` 0,12 ms).

**Rodada 3** (`baterias/b8d_liga_r3.yml`, `b8_principal_r3`, conta do Fred). São 100M a partir de M2 com a receita
da rodada 2, mas sem KL para o PassingMain_v2:
- **Por quê:** o estilo ficou em 42–43% de ações iguais às do PassingMain_v2 em todas as gerações, mesmo com o KL
  caindo de 0,2 para 0,05.
- **Como o estilo continua medido:** o PassingMain_v2 segue de professor só para isso. A opção nova `medir_prof` do
  `treino/ppo.py` calcula o `acerto_prof` e o `kl_prof` sem entrar na loss (miniatura: `beta_prof` 0 e
  `acerto_prof` 52%).
- **Vigias:** os reservados e o GRF MARL. Se o estilo se soltar e o time desandar, o KL segurava a qualidade.

**Cada job do lab termina com o resultado completo** (pergunta do Fred: por que esperar o Mac para decidir o
próximo passo?):
- **Portão automático:** o torneio no cuju ganhou `--campeao`. Cada candidato recebe um veredito em `portao.md`:
  - PASSA se vencer o campeão no confronto direto (IC 95% acima de zero) sem piorar, com significância, contra o GRF
    MARL (os 9 juntos), o Omega, o template e os reservados (os 3 juntos);
  - "piorar" é a diferença candidato − campeão com o IC 95% inteiro abaixo de zero.

  Aplicado ao torneio da rodada 2, ele reproduz a decisão tomada à mão: o principal da rodada 2 PASSA, e a geração 2
  e o `my_team` de 09/11 não passam (`relatorio/dados/torneio_cuju/portao_1211.md`).
- **No mesmo job, na CPU:** a exportação do candidato (`treino.exportar` confere o `agent.py` contra a rede no
  probe) e o confronto dos exploiters do Daniel contra M2 e M1 (lidos da pasta dele).
- **No Mac, só o `arena.check`** de quem virar `my_team` (~1 min), obrigatório para a submissão. As 20 partidas de
  confirmação na arena saem do caminho: para um ganho de +0,25 seriam ~120 partidas, e o cuju é o mesmo motor, com
  256.

## 2026-11-12 — Fechamento automático: toda fila do lab termina avaliando tudo

**Pedido do Fred:** deixar programado que cada job termine com o resultado completo, sem montar as linhas de
avaliação à mão a cada rodada e sem passo no Mac.

**`experimentos/scripts/fechamento.py`** é a última linha de toda fila (`--contas` com as pastas `runs/` de outras
contas, como a do Daniel). Na CPU, ainda dentro do job, ele acha sozinho:
- **o campeão:** o checkpoint de onde o `my_team/` foi exportado, pela 1ª linha do `my_team/agent.py`;
- **os runs novos:** terminados (com `resumo.json`, `final.pt` e pelo menos 10M passos) e ainda não registrados em
  `runs/fechamento/avaliados.json`. O run idêntico ao campeão fica de fora;
- **o tipo de cada run:** exploiter é quem treinou só contra redes fixas (`frac_selfplay` 1 e `pool_p_fixos` 1, sem
  GRF MARL nem template); os outros são candidatos.

E faz, em `runs/fechamento/<data-hora>/`:
1. o torneio no cuju entre o campeão e os candidatos, com os reservados, o estilo e o portão;
2. a exportação conferida de quem PASSA (`teams/<nome>`);
3. o confronto de cada exploiter contra o campeão (256 partidas). O veredito é ACHOU BURACO se o IC 95% ficar
   acima de zero;
4. o `LEIA.md` com tudo, também impresso no log do job.

**Teste no Mac** (1 seed, 2 partidas, janela de 22 h): achou o campeão, dois candidatos (`b5_grande_geracao2` e
`b8_principal_r1`) e um exploiter (`b8_exp_liga`), deixou o principal da rodada 2 de fora por ser o próprio campeão,
e gravou o portão, o confronto e o registro.

**Uso a partir do job seguinte ao 280.** O job 280 tem as linhas da avaliação escritas à mão. Depois dele, um
`--so-marcar` registra o que já foi avaliado, para não repetir.

## 2026-11-12 — Rodada 3: sem KL o estilo se solta e o time piora em tudo; nenhum exploiter acha buraco em M2

**O que rodou.**
- **Job 280** (conta do Fred, PC c3, 14h45 → 17h49 BRT, 3h03):
  - `b8_principal_r3` (`baterias/b8d_liga_r3.yml`): 100M a partir de M2 com a receita da rodada 2, mas KL 0 para o
    PassingMain_v2 (o `acerto_prof` só medido, `medir_prof`). 135 min, sendo 80 de treino e 45 de avaliação.
  - o torneio no cuju com o portão contra M2: 180 tarefas em 38 min (`relatorio/dados/torneio_cuju/resumo_1211_r3.md`,
    `portao_1211_r3.md`);
  - a exportação em `teams/b8_principal_r3` (o `agent.py` reproduz 800/800 do probe);
  - o confronto dos exploiters do Daniel contra M2 e M1: 256 partidas cada, 5 min no total.
- **Job 278** (conta do Daniel, PC c4, 14h14 → 17h34 BRT, 3h21), `b8c_exploiters_r2`:
  - `b8c_exp_ancora`: 75M a partir da liga s1, KL 0,05 para o próprio início, alvo M1;
  - o currículo `b8c_cur1` → `cur2` → `cur3`: 25M cada a partir do aluno do PassingMain_v2 (`dest_passe_s1`), KL
    0,05 para o ponto de partida de cada etapa, alvos o `my_team` de 09/11 → a geração 2 → M1.

**Rodada 3 no torneio** (128 partidas contra cada externo; 256 entre candidatos e contra os reservados):

| | × 9 GRF MARL | pior dos 9 | × Omega | × template | × M2 | × reservados | × liga s1 | ações iguais a PassingMain_v2 / GKBug_v0 / Omega |
|---|---|---|---|---|---|---|---|---|
| M2 (`my_team`) | +1,64 | +0,56 | +0,91 | +5,98 | — | +7,68 | +3,61 | 42% / 19% / 9% |
| `b8_principal_r3` | +0,11 [−0,02, +0,24] | −0,95 (defense_v3) | +0,30 [−0,14, +0,73] | +8,98 | −1,43 [−1,65, −1,20] | +6,12 | +0,94 | 16% / 8% / 10% |

**Portão:** NÃO PASSA. Não vence M2 e piora, com significância, contra o GRF MARL (−1,53), o Omega (−0,62) e os
reservados (−1,56). M1 também não passa contra M2, como no torneio da rodada 2.

**A curva do treino** (`relatorio/dados/b8d_liga_r3/curva_principal_r3.csv`, 64 partidas por avaliação):
- o `acerto_prof` cai de 0,36 para 0,19 nos primeiros 30M e estaciona em ~0,15;
- o saldo contra M2 já é negativo aos 10M (−0,77), chega a −2,39 aos 31M e só volta até ~−1,2;
- contra o template, ele sobe o tempo todo: de +6,1 para +9,2.

**Exploiters do Daniel contra o campeão** (confronto direto, 256 partidas, os dois lados, determinísticos com o
anticongelamento do `agent.py`):

| exploiter | alvo no treino | entropia no fim | × M2 | × M1 | veredito |
|---|---|---|---|---|---|
| `b8c_exp_ancora` | M1 | 1,30 | −2,66 [−2,86, −2,46] (5-15-236) | −2,24 [−2,45, −2,03] (10-31-215) | não acha buraco |
| `b8c_cur3` | M1, depois do `my_team` de 09/11 e da geração 2 | 1,93 | −0,14 [−0,34, +0,05] (87-59-110) | −0,00 [−0,20, +0,19] (89-76-91) | empata |

**O que os números mostram.**
- **O KL segurava a qualidade, não só o estilo.** Sem ele o time se afasta do PassingMain_v2 (42% → 16%) e piora
  contra tudo, inclusive contra o GRF MARL e o Omega, que são 40% do lote. A única melhora é contra o template (+3,00).
  Os reservados, que nunca entram no treino, confirmam que a perda é geral (−1,56).
- **O estilo novo não vem de nenhuma referência.** O time se afasta também do GKBug_v0 (19% → 8%) e não se aproxima
  do Omega (9% → 10%).
- **A âncora segura a entropia, mas a liga s1 começa longe demais.** Na rodada 1 a entropia dos exploiters subiu a
  2,3–2,4; aqui fica em 1,30. Mesmo assim o `exp_ancora` perde de M2 por −2,66: a linhagem da liga s1 está muito
  abaixo (M2 vence a liga s1 por +3,61).
- **O currículo chega ao nível do campeão.** Partindo do aluno do PassingMain_v2 e com os alvos subindo, o `cur3`
  empata com M1 e com M2 em 75M, sem nunca ter jogado contra o GRF MARL. Mas também não acha buraco: o IC cruza o
  zero nos dois confrontos.

**Registro do fechamento.** Rodado o `fechamento.py --so-marcar` no lab, com a pasta do Daniel: 64 runs terminados
ficam registrados como avaliados. O primeiro fechamento automático só pega o que terminar depois disto.

**Decisão.** M2 continua no `my_team`: o principal da rodada 3 não passa no portão. A receita da rodada 4 fica com o
Fred.

## 2026-11-12 — Rodada 4: o meio-termo do KL (0,02), com o exploiter do currículo no pool

**Decisão do Fred.** Entre o KL 0,05 da rodada 2 (estilo em 42%, a melhor qualidade) e o 0 da rodada 3 (estilo em 16%,
o time pior em tudo), a rodada 4 testa o meio: dá para mover o estilo um pouco sem pagar em qualidade? Com as três
rodadas, o relatório ganha uma curva de dose e resposta (KL × estilo × qualidade).

**`baterias/b8e_liga_r4.yml`** (`b8_principal_r4`): 100M a partir de M2 com a receita da rodada 2. Muda o seguinte:
- **o KL** para o PassingMain_v2 fica em 0,02, fixo;
- **o `b8c_cur3` entra no pool com peso 2.** É o exploiter do currículo do Daniel, que empata com M2; o arquivo é
  `relatorio/dados/b8c_exploiters_r2/exploiter_cur3.pt`, aberto antes com `weights_only=True`. Com o peso 2, ele joga
  ~7% das partidas, contra ~3% de cada outra rede fixa;
- **ele também entra nas avaliações do treino**, como `vs_b8c_exploiters_r2`.

**Miniatura** (CPU, `wandb=false`, 24.576 passos): `beta_prof` 0,02, o `cur3` apareceu como adversário e na
avaliação.

**No lab** (job 320, na fila desde as 20h BRT de 12/11): a bateria e o exploiter foram para `~/fila`, fora do git, até o commit.
O `cur3` tem o mesmo sha256 do `final.pt` do Daniel. A fila tem duas linhas:
1. o treino (~2h15);
2. o `fechamento.py`, que faz o torneio com o portão contra M2, exporta se passar, e confronta com o campeão os
   exploiters que o Daniel terminar até lá.

Quase todo o lab estava em `drain` (PCs em uso na sala). O b1, livre, continua excluído, porque matou o job 249.

## 2026-11-13 — Rodada 4 (KL 0,02) passa no portão: vence M2 e o Omega, o estilo mexe pouco

**O que rodou.** O job 320 (conta do Fred, PC e6) ficou na fila das 20h01 às 20h16 BRT de 12/11 e terminou às 23h01
BRT:
- **`b8_principal_r4`** (`baterias/b8e_liga_r4.yml`): 127 min, sendo 78 de treino e 49 de avaliação;
- **o `fechamento.py`**, o primeiro automático: 24 min. Achou sozinho o campeão (M2, pelo `my_team/agent.py`) e um
  candidato, sem exploiters novos. Fez o torneio (116 tarefas em 23,5 min), o portão e a exportação conferida
  (`runs/fechamento/20261112_2237/LEIA.md`; cópia do torneio em `relatorio/dados/torneio_cuju/*_1211_r4`).

**Torneio no cuju** (128 partidas contra cada externo; 256 contra M2 e os reservados):

| KL para o PassingMain_v2 | × M2 | × 9 GRF MARL | pior dos 9 | × Omega | × template | × reservados | ações iguais a PassingMain_v2 / GKBug_v0 / Omega |
|---|---|---|---|---|---|---|---|
| 0,05: M2 (`my_team`) | — | +1,64 | +0,56 | +0,91 | +5,98 | +7,68 | 42% / 19% / 9% |
| **0,02: `b8_principal_r4`** | **+0,40 [+0,19, +0,60]** | +1,55 | +0,34 | **+1,50** | +7,95 | +8,06 | 39% / 19% / 9% |
| 0: `b8_principal_r3` | −1,43 | +0,11 | −0,95 | +0,30 | +8,98 | +6,12 | 16% / 8% / 10% |

**Portão: PASSA.** Vence M2 com o IC acima de zero e não piora com significância contra nada:
- **GRF MARL:** −0,09 [−0,25, +0,07] em relação a M2. Cai um pouco contra o GKBug_v2/v3 (+2,23 → +1,88) e o
  defense_v3 (+0,56 → +0,34), e sobe contra o PassingMain_v1/v2;
- **Omega:** +0,59 [+0,12, +1,06], a maior melhora;
- **reservados:** +0,38 [−0,03, +0,79].

**`arena.check`** (Mac) de `teams/b8_principal_r4`: PASS (probe 800/800, `act()` 0,13 ms; 10-0 contra o random e 2-1
contra o builtin).

**A curva do treino** (64 partidas por avaliação): contra M2, o saldo oscila em volta do zero (−0,50 a +0,16); contra
o `cur3`, sobe de −0,22 aos 10M para +0,48 no fim. O `acerto_prof` do treino fica em 0,39 o tempo todo (0,36 no
início).

**O que os números mostram.**
- **O meio-termo funcionou como esperado na qualidade, não no estilo.** Com KL 0,02 o time ficou melhor que com 0,05,
  sobretudo contra o Omega. O estilo quase não se moveu: 39% contra 42%. Entre 0,02 e 0, o estilo cai de 39% para 16%
  e a qualidade desaba. Pelos três pontos, o que segura a qualidade é ter algum KL, mais do que o valor exato dele.
- **Sem sinal de vício:** o ganho contra o Omega e o template não veio com perda contra os reservados nem contra o
  GRF MARL.

**Decisão:** trocar o `my_team` fica com o Fred.

## 2026-11-13 — `my_team` passa a ser o principal da rodada 4

**Decisão do Fred.** O `b8_principal_r4` está versionado em `relatorio/dados/b8e_liga_r4/campeao_principal_r4.pt` e
foi exportado para `my_team/` (`team: anticuju`). `arena.check` PASS: probe 800/800, `act()` 0,14 ms em média, 11-0
contra o random e 3-0 contra o builtin. Daqui em diante, o `fechamento.py` do lab usa este checkpoint como campeão.

## 2026-11-13 — Treino longo sem âncora: 2,5B passos a partir do `my_team` (`b9_livre`)

**Ideia do Fred.** Sem uma ideia direcionada para a próxima rodada, deixar o time sem âncora de KL treinando o máximo
possível, livre para desenvolver o próprio estilo.

**O que já se sabe.** Na rodada 3, sem KL e com 100M a partir de M2, o estilo se soltou (42% → 16%), mas o time piorou
contra tudo e estacionou: contra M2, de −0,9 a −1,3 entre 50M e 100M. Então o esperado é um platô abaixo do
`my_team`. A pergunta é se 25 vezes mais treino muda isso.

**`baterias/b9_livre.yml`** (run `b9_livre`): 2,5B passos a partir do `my_team` (rodada 4), sem KL para o
PassingMain_v2 (`medir_prof`, para seguir o estilo), com a receita da liga. O pool inclui o `my_team`, as gerações
anteriores e o `cur3` com peso 2.
- **Avaliação e checkpoint a cada 200 updates (~52M):** 48 pontos na curva, e cada ponto pode entrar depois num
  torneio entre as fases do treino.
- **Tempo previsto:** ~33 h de treino (21 mil passos/s) e ~4 h de avaliação, dentro das 48 h de um job do lab. A
  última linha da fila é o `fechamento.py`, com o portão contra o `my_team`.

**O braço da conta do Daniel** (`b9_livre_organizado`, job 340, PC e5, desde 11h17 BRT de 13/11): o mesmo treino
sem KL, mas sem o template e sem a IA no lote (metade contra o GRF MARL e o Omega, metade contra o pool). O perfil de
estilo (entrada mais abaixo) mostrou que o time solto volta para o enxame, o estilo que massacra o template e a IA. Se
o `b9_livre` cair no enxame e o `b9_livre_organizado` mantiver o 2-2, eram eles que puxavam; se os dois caírem, o puxão
vem do self-play e da recompensa. O primeiro plano era um controle com KL 0,02 (`b9_livre_kl002`): ele chegou a rodar
(job 339) e foi cancelado aos 27M para dar lugar a este.

**No lab.** O job 337 (conta do Fred, PC b4) começou às 10h12 BRT de 13/11 e foi cancelado aos 11 min, com o treino
recém-começado, para reenviar com a correção do Omega da entrada seguinte: em 2,5B passos, um cartão vermelho do lado do
Omega derrubaria o job. Se o PC cair, reenviar o job: o `lancar` retoma do `retomada.pt`.

## 2026-11-13 — Cartão vermelho derrubava o Omega em lote (`treino/omega.py`)

**O que aconteceu.** O perfil de estilo (`experimentos/scripts/perfil_estilo.py`, entrada a seguir) caiu com
`index -1 is out of bounds` no `treino/omega.py`. Num jogo do 1→4 s3 contra o template, no passo 2169, um dos nossos
foi expulso: o time ficou com 3 de linha para 4 slots de controle, e o slot sem jogador recebe `active = -1`. O Omega
(medindo o estilo) indexava os papéis e as posições com esse −1 via `torch.gather` e quebrava. O torneio nunca tinha
passado por isso, e o treino também não, mas o mesmo caminho vale quando o Omega é o adversário e um jogador dele é
expulso.

**Correção.** O código do André (numpy) indexa com −1, que pega o último elemento: o papel do 5º jogador e, nas posições
relativas, a bola. A versão em lote agora faz o mesmo (`ativo % 5` nos papéis, `ativo % 11` nas posições); para os
índices válidos nada muda (`treino.testes`: omega bit a bit em 300 passos, ok).

**A submissão já tratava isso.** O nosso `agent.py` zera as features egocêntricas quando `active` é −1, e o
anticongelamento usa o índice −1 do numpy sem quebrar.
## 2026-11-13 — Análise do Daniel dos exploiters da rodada 2

O Daniel analisou a `b8c_exploiters_r2` (job 278, PC c4, 14h14 → 17h34 de 12/11; W&B `o9bhjw87`, `iiwohb4o`,
`7opfrzvk`, `4jpstre9`) e rodou o confronto do `b8c_cur3` contra M1 por conta própria (job 336, PC f2, 256 partidas):
−0,004 [−0,20, +0,19], igual ao do nosso job 280. O +0,50 da última avaliação do treino era ruído de 64 partidas.

**O que a análise acrescenta:**
- **O tempo:** 3h14 de treino, não 2h35. O `avaliar_cada` conta updates, e no `gpu_base` 10 updates são 2,6M passos
  (10 × 262.144). As etapas do currículo avaliaram 10 vezes cada e gastaram quase tanto tempo avaliando quanto
  treinando. Para avaliar a cada 10M, o valor é 40 (as baterias das rodadas 2 a 4 já usam 40; a `b9_livre` usa 200,
  ~52M).

| run | passos | treino | avaliação | passos/s |
|---|---|---|---|---|
| `b8c_exp_ancora` | 75,0M | 52,5 min | 16,7 min | 23,8 mil |
| `b8c_cur1` / `cur2` / `cur3` | 24,9M cada | 17,0 min cada | 15,1 / 15,0 / 11,1 min | 24,3 mil |

- **O currículo não está isolado do ponto de partida.** Em 75M, a âncora (a partir da liga s1) e o currículo (a
  partir do aluno do passe) melhoraram quase o mesmo contra M1: +0,74 (de −3,05 para −2,31, média das 5 últimas) e
  +0,75 (de −0,59 para +0,16). O que separa o resultado final é de onde cada um saiu. Cada etapa terminou no zero contra
  o próprio alvo, dentro do ruído (+0,18, +0,06 e +0,16), e passou ao alvo seguinte sem tê-lo vencido com confiança.
- **A âncora contra um alvo muito mais forte:** a recompensa por passo do `b8c_exp_ancora` ficou negativa quase o
  treino todo (−0,0027 no início, −0,0007 no fim), o mesmo sintoma da rodada 1: quase não há gol a favor para reforçar.
- **O `melhor.pt` dos exploiters é o melhor contra a IA** (`criterio_melhor` padrão "ia"), não contra o alvo. No
  `cur3`, o `melhor.pt` (18,4M) faz −0,09 contra M1; o que vale é o `final.pt`.

**Sugestões do Daniel e o que foi decidido:**
1. O `cur3` não entra no pool como exploiter, só como adversário do nível de M1. Foi o que a rodada 4 fez (peso 2).
2. Mais 25M do `cur3` contra M1: adiado (ele não espera que baste).
3. Controle do currículo (o aluno do passe com a mesma âncora, 75M direto contra M1, ~78 min): adiado. A vaga dele vai
   para o controle do treino longo (`b9_livre_kl002`).
4. A liga s1 sai como ponto de partida de exploiter.
5. Nas etapas de currículo, `avaliar_cada: 20` (5M).
## 2026-11-13 — Perfil de estilo dos campeões: três famílias, e o KL escolhe entre elas

**Pedido do Fred:** ver como joga cada um dos nossos melhores times, não só se ele vence, e por que parece que não
conseguimos evoluir além do time atual.

**O que rodou.** `experimentos/scripts/perfil_estilo.py` (Mac, 25 min com 4 processos): os campeões de cada fase,
do `v2_s1` de 04/11 ao `my_team` (rodada 4), mais a rodada 3 sem KL. Cada um fez 64 partidas no cuju contra o
template, o Omega e o PassingMain_v2, determinístico e com o anticongelamento do `agent.py`. A tabela completa está em
`relatorio/dados/perfil_estilo/perfil_1311.md`. Na arena, 4 vídeos (fora do git, em `relatorio/video/`):
- r4 × Omega, 3–0;
- r4 × defense_v3, 2–0;
- rodada 3 × r4, 0–0;
- liga s1 × r4, 0–2.

**Três famílias de estilo** (médias contra os 3 adversários):

| família | times | jogadores perto da bola (de 4) | enxame (3+ na bola) | distância entre companheiros | formato (x médio dos 4) | passes pedidos | chutes | sprint nas ações | × template | × Omega |
|---|---|---|---|---|---|---|---|---|---|---|
| enxame (a nossa linhagem própria) | 1→4 s3, liga s1 | 1,9–2,7 | 40–64% | 7–9 m | todos na mesma linha | 0–6 | 23–38 | 0–7% | +4,8 a +9,7 | −5,6 a −4,5 |
| 2-2 espaçado (da destilação) | aluno do passe → M2 | 1,4–1,5 | 13–17% | 26 m | 2 na frente, 2 atrás | 31–40 | 21–34 | 20–22% | +2,6 a +6,0 | −1,6 a +0,8 |
| r4 (KL 0,02) | `my_team` | 1,6 | 19% | 24 m | 2 na frente, 2 atrás | 27 | 46 | 20% | +8,2 | +1,1 |
| sem KL (rodada 3) | r3 | 2,1 | 44% | 16 m | o 2-2 se desfaz | 8 | 54 | 10% | +9,3 | +0,3 |

**O que os números mostram.**
- **O "estilo próprio" que o PPO acha é o enxame.** Todos vão na bola e chutam de qualquer lugar. Contra o template e
  a IA, que também correm para a bola, funciona muito bem: a liga s1 faz +9,7 contra o template. Contra times
  organizados, perde feio: −4,5 contra o Omega, com 5,6 gols sofridos por partida. Ressalva: a nossa linhagem própria
  começou imitando o template, que corre para a bola, então parte do enxame dela é herança. A evidência limpa é a
  rodada 3: partindo do 2-2 de M2, sem KL, o time foi para o enxame em 100M.
- **A destilação trouxe uma estrutura que o PPO sozinho nunca achou.** É um 2-2 espaçado: dois na frente, dois atrás,
  26 m entre companheiros, 30–40 passes por partida e 20% de sprint. O sprint é uma assinatura do PassingMain_v2. Do
  aluno do passe até M2, o formato quase não muda. O que melhora é o resultado: contra o Omega, de −1,6 para +0,8, com
  os gols sofridos caindo de 2,8 para 1,2 e os chutes subindo de 21 para 34.
- **O KL escolhe o ponto entre as duas famílias.** Sem ele (rodada 3), o time volta para o enxame: 44% de enxame, 16 m
  entre companheiros, 8 passes e 54 chutes. Ele ganha do template e perde dos organizados. Com KL 0,02 (r4), o time
  chega um pouco mais perto da bola (1,6 jogador, 19% de enxame), passa menos (27), chuta mais (46) e é o melhor contra
  os três.
- **A conversão quase não muda:** 8 a 11 gols a cada 100 chutes em todos os times. Os ganhos vieram de criar mais
  chances e sofrer menos gols, não de chutar melhor.
- **Os passes certos estão parados em ~66%** em toda a família da destilação: um passe em cada três é perdido.
- **Contra os organizados, as chances são poucas:** ~20–27 chutes por partida contra o Omega e o PassingMain_v2,
  contra 50–90 contra o template.
- **O 1→4 s3 usa carrinho em 4,4% das ações.** Foi com ele que apareceu o cartão vermelho da entrada anterior.

**O que isso sugere** (para a seção 4 do relatório e para as próximas rodadas):
- O platô não é falta de treino: o PPO, sozinho, puxa o time para o enxame. A âncora segura a estrutura.
- Uma direção mais dirigida do que mexer no KL: atacar os pontos fracos medidos aqui, como a precisão dos passes (66%),
  a criação de chances contra defesas organizadas e os gols sofridos contra o Omega. Isso pode vir de cenários
  próprios (currículo: `baterias/adiadas/b7_defesa.md`) ou de shaping dirigido a eles.
## 2026-11-15 — Treinos longos sem KL (2,5B passos): nenhum passa do `my_team`

**O que rodou** (`baterias/b9_livre.yml`): dois treinos de 2,5B passos a partir do `my_team` (r4), sem KL para o
PassingMain_v2, com avaliação e checkpoint a cada ~52M. Cada um levou ~38 h: 33,9 h de treino e 3,9 h de avaliação.
- **`b9_livre`** (job 338, conta do Fred, PC f2, 13/11 10h24 → 15/11 0h55 BRT): a receita da liga, com 10% de
  template e 5% de IA no lote;
- **`b9_livre_organizado`** (job 340, conta do Daniel, PC e5, 13/11 11h17 → 15/11 1h39 BRT): sem template e sem IA,
  com metade do lote contra o GRF MARL e o Omega e metade contra o pool.

**Portão contra o r4** (`fechamento.py` de cada conta; `relatorio/dados/b9_livre/portao_*.md`): **nenhum passa**.

| | × r4 | × 9 GRF MARL | × Omega | × template | × reservados | ações iguais a PassingMain_v2 |
|---|---|---|---|---|---|---|
| r4 (`my_team`) | — | +1,55 | +1,50 | +7,95 | +8,06 | 39% |
| `b9_livre` | −0,79 [−1,02, −0,55] | +0,34 | +0,94 | **+14,28** | +6,95 | 9% |
| `b9_livre_organizado` | −0,69 [−0,90, −0,47] | −0,02 | +0,30 | +3,45 | **+3,00** | 9% |

**A curva** (`relatorio/dados/b9_livre/curvas.csv`):
- **o estilo vai embora rápido e não volta.** O `acerto_prof` cai de 0,17 e 0,14 (aos 52M) para ~0,09 até 0,5B, e
  fica nisso até o fim, nos dois;
- **contra o r4, os dois pioram até ~0,5–0,9B** (−1,9 e −2,3), sobem devagar depois de 1,5B e terminam ainda abaixo
  (−0,8 e −0,2 na avaliação de 64 partidas). A tendência no fim é de subida, mas 1B passos de subida lenta custam ~15 h;
- **a entropia do `organizado` sobe no último bilhão** (1,8 → 2,0), na direção dos ~2,2 em que a rodada 1 se
  desfez;
- **contra o template,** o `b9_livre` vai de +9 a +14. O `organizado`, que nunca o vê, cai de +5 para +3.

**Perfil de estilo dos dois finais** (`relatorio/dados/perfil_estilo/perfil_1511.md`, 64 partidas contra o template,
o Omega e o PassingMain_v2):

| | enxame | distância entre companheiros | formato (x médio dos 4) | posse | território | passes (certos) | chutes | × template / Omega / PassingMain_v2 |
|---|---|---|---|---|---|---|---|---|
| r4 | 19% | 24 m | 2 na frente, 2 atrás | 35% | +0,10 | 27 (66%) | 46 | +8,2 / +1,1 / +1,6 |
| `b9_livre` | 33% | 16 m | 1 atacante fixo (+0,17), 3 atrás (−0,12) | 26% | +0,06 | 11 (54%) | 48 | +15,5 / +0,7 / +0,6 |
| `b9_livre_organizado` | 33% | 16 m | 1 na frente, 3 recuados (−0,2) | 18% | −0,05 | 12 (42%) | 45 | +3,4 / +0,4 / +0,4 |

**O que os números mostram.**
- **Tirar o template e a IA não segura o 2-2.** Os dois largam o estilo da destilação no mesmo ritmo e terminam com o
  mesmo 9%. Então o que puxa o time para fora do 2-2 não é só o template: é o próprio PPO, com o self-play e o GRF
  MARL. A hipótese da troca do braço (13/11) fica refutada como causa única. O que segura o 2-2 é o KL.
- **Mas o template decide o que entra no lugar.** Com ele, o time vira um caçador do template: um atacante fixo na
  frente, enxame de 33% e +15,5 contra o template. Sem ele, vira um bloco baixo que entrega a bola (18% de posse, bola
  no nosso campo) e sai no contra-ataque. É o único estilo realmente novo que apareceu, mas perde a capacidade de
  massacrar os times de enxame (+3,0 contra os reservados, que são todos enxame; o r4 faz +8,1).
- **25 vezes mais treino sem âncora não alcança 100M com âncora.** Partindo do mesmo time, 2,5B passos sem KL ficam
  abaixo do r4, que teve 100M com KL 0,02. O gargalo não é o tempo de treino: é a estrutura que veio da destilação e
  que o PPO, sem a âncora, desmonta mais rápido do que melhora.
- **A conversão continua igual** (~9–11 gols a cada 100 chutes), e os passes certos caem (54% e 42%).

**Decisão.** O `my_team` continua o r4. Os dois treinos longos ficam como resultado negativo para o relatório (seção
3: o que acontece com um PPO "solto" a partir de um bom time). Os dois finais têm estilos que nenhum dos nossos tem
(atacante fixo; bloco baixo): servem de adversários novos no pool ou de reservados, que hoje são todos de enxame.
## 2026-11-16 — Análise do Daniel dos treinos longos, e a `b10_origem_enxame`

O Daniel analisou o `b9_livre_organizado` (job 340; fechamento em `~/anticuju/runs/fechamento/20261115_0115/` na
conta dele; W&B `yvx75xob`) ao lado do `b9_livre`. Os números dele batem com os nossos: o portão, as avaliações de 64
partidas (−0,77 e −0,20 contra o r4 no fim; o pior ponto em −1,94 aos 891M e −2,34 aos 472M) e o perfil contra o
template (`perfil_1511.csv`: 43% de enxame, 15,0 m entre companheiros e 4,2 passes por partida no `organizado`).

**O que a análise acrescenta: o estilo ao longo do treino** (avaliações de 64 partidas do `avaliacao.csv`; distância e
passes nas partidas contra o template; o `acerto_prof` é a média das 20 atualizações até o ponto):

| time | passos | enxame × IA | enxame × template | distância (m) | passes × template | ações iguais às do PassingMain_v2 |
|---|---|---|---|---|---|---|
| `my_team` (r4, KL 0,02) | 100M | 18% | 33% | 23,1 | 1,8 | 39% |
| rodada 3 (sem KL) | 100M | 35% | 63% | 14,3 | 0,5 | 15% |
| `b9_livre` | 52M / 1,1B / 2,5B | 34 / 31 / 30% | 61 / 50 / 45% | 13,9 / 12,8 / 14,1 | 0,3 / 0,7 / 0,6 | 17 / 9 / 9% |
| `b9_livre_organizado` | 52M / 1,1B / 2,5B | 26 / 31 / 33% | 41 / 43 / 43% | 19,7 / 13,1 / 15,1 | 1,5 / 3,9 / 4,0 | 14 / 9 / 9% |

- **O template acelera a saída do 2-2, mas não a causa.** Aos 52M, sem template e sem IA, o time ainda tinha 19,7 m
  entre companheiros (13,9 m com eles); em 1,1B, os dois estão em ~13 m. O `acerto_prof` cai igual nos dois (14% e 17%
  aos 52M).
- **O `organizado` passa mais** (4 passes por partida contra o template, o `my_team` faz 1,8), mas acerta só 38%
  (`perfil_1511`), e isso não vira resultado.
- **Ressalvas do Daniel:** 1 seed por braço, e os braços também diferem no peso do GRF MARL (40% contra 50% do lote) e
  do self-play (45% contra 50%).

**Dois ajustes na leitura dele:**
- **O time sem KL não volta ao enxame completo.** Contra o template, os dois finais ficam com 14–15 m e 43–44% de
  enxame: no meio do caminho entre o `my_team` (23,5 m, 32%) e a nossa linhagem de enxame (1→4 s3 e liga s1: 6–10 m,
  51–76%). No relatório: "junta os jogadores".
- **Sobram três candidatos, não dois.** Além do self-play e da recompensa, o GRF MARL e o Omega (metade do lote do
  `organizado`). E a recompensa não tem shaping: é o gol mais os checkpoints (`gpu_base`: `r_gol` 1, `r_checkpoints`
  1), que só pagam no primeiro ataque. "A recompensa" quer dizer o próprio placar.

**Sugestões do Daniel e o que foi decidido:**
1. Manter o KL na receita do principal: já era a decisão (15/11).
2. Um teste curto sem KL e sem self-play, para separar o self-play da recompensa: **entra, em dois braços**
   (`baterias/b10_origem_enxame.yml`). Os dois partem do `my_team` (r4), sem KL, com 100M passos e avaliação e
   checkpoint a cada 10M (`avaliar_cada: 40`):
   - `b10_so_fixos`: o lote inteiro contra os 9 do GRF MARL e o Omega (os mesmos pesos do `b9_livre`);
   - `b10_so_selfplay`: o lote inteiro contra o pool do `b9_livre`, sem GRF MARL, Omega, template nem IA.

   Leitura: se só o `so_fixos` segurar o 2-2 (`acerto_prof` perto do primeiro update, que nos b9 foi ~34%, e mais de 20 m
   entre companheiros contra o template), quem puxa é
   o self-play; se só o `so_selfplay` segurar, são os adversários fixos; se os dois caírem, o PPO com a recompensa de gol
   desmonta o 2-2 contra qualquer adversário, e o KL é o que o segura. A queda apareceu nos primeiros 52M nos três runs
   sem KL, então 100M e 1 seed bastam para um efeito desse tamanho. Sem fechamento: não é candidato a `my_team`. Na
   conta do Daniel, um braço por vez (`--por-gpu 1`: dois processos na 4090 somam 23,4 mil passos/s contra 25,1 mil de
   um, DIARIO 03/11): ~80 min de treino e ~50 min de avaliação por braço, ~4h30 no total.
3. Shaping contra o enxame (punir 3 ou mais perto da bola): só se o resultado da `b10` apontar para ele.
4. Torneio entre as fases dos treinos longos (checkpoints a cada ~52M): não entra. A figura 3b do relatório já mostra o
   saldo contra o r4 ao longo dos 2,5B, e as versões anteriores que o enunciado pede são as do `my_team` (tabela 6).

   **Miniatura** (Mac, CPU, sem W&B, 4 updates de 512 passos): os dois braços rodam até o fim. O `so_fixos` não tem
   partida contra a IA no lote (`gols(IA)` vazio), o `so_selfplay` joga só contra o pool, e as avaliações saem com o
   enxame, a distância e o saldo contra o r4. Na fila do Daniel, sem o fechamento:
   `python -m baterias.lancar baterias/b10_origem_enxame.yml --gpus 0 --por-gpu 1`.

## 2026-11-16 — Varredura de dificuldade do `my_team` (r4)

**O que rodou** (Mac, CPU, ~6 min): `python -m treino.avaliacao relatorio/dados/b8e_liga_r4/campeao_principal_r4.pt
--partidas 64 --parado-max 30 --parado-modo template --dificuldade 0.05 0.3 0.6 0.95 1.0`, determinístico e com o
anticongelamento da submissão. Resultado em `relatorio/dados/agente_final/dificuldade_r4.json`.

| IA | V–E–D | saldo [IC 95%] | gols pró–contra |
|---|---|---|---|
| 0,05 | 62–2–0 | +3,77 [+3,36, +4,17] | 3,95–0,19 |
| 0,3 | 63–1–0 | +3,14 [+2,76, +3,52] | 3,28–0,14 |
| 0,6 | 55–7–2 | +2,02 [+1,67, +2,36] | 2,28–0,27 |
| 0,95 | 39–22–3 | +0,98 [+0,68, +1,29] | 1,30–0,31 |
| 1,0 | 30–24–10 | +0,55 [+0,27, +0,83] | 0,92–0,38 |

**O que mostra.** O agente final vence a IA em todas as dificuldades, mas a margem cai com ela, e a 1,0 há 24 empates
em 64. Contra a IA 1,0, os times de enxame iam melhor: o 1→4 fazia +2,75 (05/11). Não medimos por quê; entra
nas limitações do relatório. A parte da arena (o `my_team` contra `random`, `builtin` e as
versões anteriores, tabela 8) continua pendente: precisa do Mac ligado ~1 h.

## 2026-11-17 — Seeds 3 a 5 da receita inteira no LAB150 (job 1783)

**Motivo.** A afirmação central do relatório, que destilar o PassingMain_v2 e fazer PPO com KL fixo vence o PPO padrão
e a imitação do template, tinha 2 seeds. Os slides de boas práticas pedem 5, com IQM e IC 95%. As seeds 3 a 5 estavam
na `b4c_kl_fixo` desde 09/11 e saíram da fila em 10/11, para focar no melhor time. A entrega final ficou para 01/12
(Fred, 17/11), então há tempo. Pedido do Fred.

**O que roda.** `python -m baterias.lancar baterias/b4c_kl_fixo.yml --somente b4c_dest_passe_s3 b4c_kl_fixo_s3
b4c_dest_passe_s4 b4c_kl_fixo_s4 b4c_dest_passe_s5 b4c_kl_fixo_s5 --gpus 0 --por-gpu 1`, commit `8c77976`, sem
fechamento: não são candidatos a `my_team`. Cada seed faz 50M de destilação com DAgger e 100M de PPO com KL 0,2 fixo a
partir do próprio aluno. A configuração bate com a das seeds 1 e 2 (`b4_dest_passe_s2` e `b4b_kl_fixo_s2`: lote, lr,
KL, espelho e pool), e o código mudou desde 09/11 só com opções novas, desligadas por padrão. Job 1783 no PC c5,
começou às 16h06; ~5,5 h de treino mais as avaliações. A fila anterior está em `~/fila/fila.txt.job338`.

**O lab instável.** Antes do 1783, quatro envios caíram em 1 s com o sinal 53 (jobs 1776, 1777, 1778 e 1782, nos PCs
b5, c2 e f4), sem criar o log, inclusive um teste mínimo com `--wrap hostname`. Com `--export=NONE`, o SLURM segura o
job com `user_env_retrieval_failed`. Outros usuários tiveram a mesma falha, ~70 jobs em 48 h. O 1781 subiu no f2, mas
o torch não enxergou a GPU (`CUDA unknown error`) e o `checar.sh` encerrou o job. A saída foi `sbatch -w <PC>` num PC
que rodou jobs nas últimas 24 h, o c5. Se voltar: `sacct -a -X -S now-1days -o NodeList,ExitCode` mostra os PCs com
falha.

**Próximo.** Quando terminar, o perfil de estilo das 5 seeds do KL fixo, com 64 partidas contra o template, o Omega e o
PassingMain_v2, para comparar com as 3 seeds do PPO padrão, as 3 da receita v2 e as 5 do 1→4, com IQM e IC 95% por
bootstrap (Agarwal et al., 2021).

## 2026-11-17, noite — Seeds 4 e 5 do PPO padrão e o perfil das 20 redes, na fila do job 1783

**Motivo.** O Fred pediu para deixar algo rodando e analisar no dia 18. Com as seeds 3 a 5 do KL fixo, faltavam só 2
seeds do PPO padrão para ter 5 de cada receita: o `b1_ref` tem 3, a receita v2 tem 5, do `b2_tpl_ppo1_v2_s1` ao
`b2b_ppo_v2_s5`, e o 1→4 tem 5. A comparação das quatro receitas com 5 seeds e IQM responde à pergunta-guia do
enunciado do jeito que os slides de boas práticas pedem.

**O que entrou na fila**, `~/fila/fila.txt` no lab, depois das seeds do KL fixo; a anterior está em
`~/fila/fila.txt.antes_1711noite`:
- `python -m baterias.lancar ~/fila/b1_ref_seeds45.yml --gpus 0 --por-gpu 2`: as seeds 4 e 5 do `b1_ref`, com a mesma
  base, `configs/cuju/gpu_base.yml`, que não mudou desde 02/11, e os mesmos valores do `b1_ref_s3`. O YAML fica em
  `~/fila/`, fora do clone, para não deixar arquivo sem commit no repositório. Gravam em `runs/b1_ppo/`.
- `experimentos/scripts/perfil_estilo.py --saida runs/perfil_estilo/seeds_1811 --partidas 64`: as 20 redes pelo
  `final.pt`, contra o template, o Omega e o PassingMain_v2. O `final.pt` e não o `melhor.pt`, porque o melhor é
  escolhido pela própria avaliação ruidosa e enviesaria a comparação entre seeds. A seed 1 do KL fixo é o
  `runs/b4b_fase2/b4b_kl_fixo`, que já estava no lab, com o mesmo md5 do Mac.

**Tempo.** A seed 3 do KL fixo levou 3h20 com as avaliações, 69 min de destilação e 2h12 de PPO, então as seeds 4 e 5
terminam por volta das 2h de 18/11. As duas do PPO padrão rodam juntas na placa, ~2,5–3 h, e o perfil ~1 h na CPU: a
fila deve acabar por volta das 6h.

**Amanhã.** Saldo contra cada adversário por receita, com IQM e IC 95% por bootstrap sobre as 5 seeds, e o espaçamento
do time de cada seed, para ver se o 2-2 aparece nas 5 seeds da destilação.

## 2026-11-19 — 5 seeds de cada receita, e a rodada 5 do Daniel

**O que rodou.** Job 1783 no LAB150, de 17/11 às 16h06 a 18/11 às 5h55, 13h49 no total, sem falha. Os runs foram as
seeds 3 a 5 do KL fixo, com 37 min de destilação e 76 min de PPO cada, mais as avaliações, e as seeds 4 e 5 do
`b1_ref`, juntas na placa, com 143 min cada. Depois rodou o perfil das 20 redes, em 40 min, gravado em
`runs/perfil_estilo/seeds_1811` no lab, com cópia em `relatorio/dados/perfil_estilo/perfil_seeds_1811.csv`.

Dois cuidados para a próxima vez:
- Trocar o `fila.txt` com `mv` no NFS do lab dá "Stale file handle" no `read` do job. A passada termina ali, mas a
  seguinte relê a fila nova, então nada se perde.
- O `b1_ref` com 2 processos na placa chegou a 23,36 de 23,52 GiB no pico, rente ao limite. Para não arriscar o
  estouro de memória, usar 1 processo.

**Os números.** Saldo por partida, 64 partidas por par no cuju, `final.pt` de cada seed. O IQM e o IC 95% são por
bootstrap sobre as 5 seeds, com 20 mil reamostragens.

| receita | × template | × Omega | × PassingMain_v2 | média dos 3 |
|---|---|---|---|---|
| PPO padrão, `b1_ref` s1–s5 | −3,93 [−4,25, −3,81] | −6,50 [−6,86, −6,09] | −3,51 [−3,77, −3,28] | −4,66 [−4,84, −4,47] |
| receita v2, 1 jogador | +2,51 [+2,26, +3,12] | −2,98 [−3,36, −2,72] | −1,91 [−2,24, −1,72] | −0,80 [−0,95, −0,57] |
| 1→4 | +4,77 [+3,98, +5,44] | −5,83 [−6,14, −5,48] | −4,97 [−6,24, −4,01] | −2,05 [−2,48, −1,53] |
| destilação + KL fixo | +3,76 [+3,63, +4,14] | −0,57 [−0,86, −0,44] | +1,04 [+0,94, +1,28] | +1,45 [+1,27, +1,57] |

- **As 5 seeds da destilação jogam o mesmo 2-2.** Todas têm 25,9 a 26,5 m entre companheiros, 30 a 34 passes por
  partida e 44% a 46% de ações iguais às do PassingMain_v2. O 1→4 junta os jogadores a 6–9 m em todas as seeds, com 0
  a 4 passes. O estilo não depende da seed, depende da receita.
- **Os ICs não se cruzam na média dos 3**, e a ordem é a mesma do relatório: destilação, v2, 1→4, PPO padrão. A
  destilação vence o próprio professor em todas as seeds, de +0,92 a +1,36, e perde do Omega por pouco, de −0,41 a
  −0,95.
- **O 1→4 é o melhor contra o template e o pior dos imitadores contra os organizados**, o enxame da seção 3.3 agora
  com 5 seeds.
- **As seeds 4 e 5 do PPO padrão repetem as 3 primeiras**, de −3,8 a −4,3 contra o template.
- **Cuidado ao citar:** os orçamentos não são iguais. O PPO padrão tem 100M, a v2 tem a imitação mais 100M, o 1→4 tem
  200M e a destilação + KL fixo tem 150M.

**A rodada 5 do Daniel**, na conta dele, job 1221, que ainda roda desde 17/11 às 12h43. São 100M a partir do r4 com KL
0,02, em variações:
- controle, com 2 seeds;
- γ = 0,997;
- `r_perda_bola` 0,01;
- `r_posse` 0,0005;
- `tizero`, com `r_agrupamento` 0,001 e `r_passe` 0,05, chaves que ainda não estão no nosso `treino/ambiente.py` do
  git.

O fechamento de 18/11 às 1h32 mostra o resultado no portão:
- só o γ = 0,997 passa, com +0,21 [+0,02, +0,40] no confronto direto e +1,45 contra o template. Ele foi exportado em
  `teams/` na conta dele;
- os outros empatam com o r4;
- o `r_posse` piora contra o GRF MARL, o Omega e o template.

Ainda rodam o controle longo, a 1,48B de 1,5B passos, e um `tizero` longo.

**Decisão.** A comparação das 4 receitas com 5 seeds entra no relatório, se o Fred quiser, e resolve a limitação das
seeds. Pode entrar como tabela na seção 3 ou nos números da figura 1.

O γ = 0,997 da rodada 5 passou com o limite inferior do IC em +0,02, entre 7 candidatos testados. Com tantos
candidatos, um passar por sorte não é raro. Antes de virar `my_team`, ele precisa de confirmação: mais partidas no
confronto direto e a arena no Mac. Isso fica para combinar com o Daniel.

## 2026-11-19 — Treino longo com âncora e γ = 0,997 (`b11_longo_gamma997`, job 1864)

**Motivo.** Na reta final, o Fred quis deixar a placa ocupada com o que tem mais chance de dar resultado. Duas pistas
da conta do Daniel. A primeira é o controle longo com KL 0,02, o `b9_livre_r5_longo`, com 1,5B a partir do r4 e γ =
0,993. Ele sobe contra o r4 pelo treino inteiro, na avaliação do treino com 64 partidas: −0,38 em 52M, −0,12 em 524M,
+0,00 em 996M, +0,86 em 1,15B e +1,08 em 1,47B. Contra o PassingMain_v2 vai de +1,20 a +1,97, e contra o Omega de +0,64
a +1,86. É o contrário do treino longo sem KL, o `b9_livre`, que caiu para −2 e não voltou a zero. A segunda pista é
que, na rodada 5 de 100M, a única variação que passou no portão foi γ = 0,997, com +0,21 [+0,02, +0,40]. O run de 2,5B
com KL 0,02 em `runs/b9_livre/b9_livre_kl002` do Daniel parou em 35M e não conta.

**O que roda.** `baterias/b11_longo_gamma997.yml`, ainda sem commit; a cópia que roda está em
`~/fila/b11_longo_gamma997.yml` no lab. É o `b9_livre_r5_longo` com tudo igual, mesma seed, lote, pool com o r4 em
dobro e os dois `b9_livre` finais, KL 0,02 e lr de 3e-4 a 3e-5 em 1,5B, só com γ = 0,997. A comparação com ele isola o
γ no treino longo. O `final.pt` do `b9_livre_organizado` foi copiado da conta do Daniel para `runs/b9_livre/`, com o
mesmo md5, porque está no pool.

A fila tem três linhas:
1. `fechamento.py --so-marcar`, para as seeds de 17/11 não entrarem como candidatas;
2. o treino;
3. `fechamento.py --contas` com a conta do Daniel, que põe este run, o r5_longo, a rodada 5 e os braços do b10 no mesmo
   torneio contra o r4. Isso também refaz, com partidas novas, o portão do γ = 0,997 de 100M.

Job 1864 no PC c5, desde 19/11 à 1h10. Ele subiu, enxergou a GPU e passou nos testes. O `--so-marcar` marcou 68 runs, e o treino começou à 1h16, a 20,8 mil passos/s, ~20 h só de treino.

**O lab agora permite 2 jobs por pessoa.** O `sacctmgr show assoc` dá MaxJobs=2 e MaxSubmit=2, e um usuário tem 2 rodando. Antes era 1. O r5_longo levou ~22 h para
1,47B, então este deve terminar o treino por volta da madrugada de 20 para 21/11, e o fechamento umas horas depois.

**O que decide.** Se terminar acima do r5_longo e passar no portão, vira candidato a `my_team`, com o `arena.check` no
Mac, e entra no relatório como a fase 7. Se empatar com o r5_longo, o ganho é do treino longo com âncora, e o γ não
importa.

## 2026-11-19 — Seed 2 do treino longo com γ = 0,997 (job 1866)

**Motivo.** O Fred pediu para usar a segunda vaga do lab com uma segunda seed do `b11_longo_gamma997`. A subida do
treino longo com âncora tem até aqui 1 seed, o r5_longo do Daniel.

**O que roda.** `b11_longo_gamma997_s2`, a mesma receita com seed 2. No `baterias/b11_longo_gamma997.yml` ela entra como
um segundo run, ainda sem commit. No lab, roda de `~/fila/b11_longo_gamma997_s2.yml`, um YAML só com a seed 2, para
os dois jobs não pegarem o mesmo run. A fila é `~/fila/fila2.txt`, com o treino e, no fim, o `fechamento.py` só com
os runs desta conta; os do Daniel ficam no fechamento do 1864. Envio com `FILA=~/fila/fila2.txt sbatch -w <PC>
remoto/lab150/fila.sbatch`. O job 1865, no d1, caiu em 1 s com o sinal 53. O 1866, no a2, subiu à 1h48 de 19/11, mas travou 20 min no `cuju.check`, com a CPU
quase parada e o `nvidia-smi` sem responder, provavelmente por um problema na GPU daquele PC, e foi cancelado.
O 1867, no a1, nem chegou a iniciar o CUDA: o `sinfo` marcava o a1 como sem resposta, com `mix*`, e foi
cancelado. O 1868, no e4, subiu às 2h35 e enxergou a GPU em 13 s. Para escolher o PC: um `*` depois do estado
no `sinfo -N` quer dizer que o PC não responde ao SLURM. A seed 2 deve terminar perto da seed 1, entre 20 e 21/11.

## 2026-11-19 — Resultado do `b10_origem_enxame`, na conta do Daniel

**O que rodou.** Os dois braços da `baterias/b10_origem_enxame.yml`, de 16/11, terminaram na conta do Daniel, job 1221:
100M cada, a partir do r4 e sem KL. O `b10_so_fixos` teve o lote inteiro contra o GRF MARL e o Omega e levou 80 min de
treino. O `b10_so_selfplay` teve o lote inteiro contra o pool do `b9_livre` e levou 74 min. Os números abaixo vêm das
avaliações de 64 partidas do `avaliacao.csv`, a cada 10M, e do `acerto_prof` do `progresso.csv`, em médias de 40
updates. A distância, o enxame e os passes são das partidas contra o template.

| braço | ações iguais às do PassingMain_v2, 10M → 52M → 94M | distância, 10M → 100M | enxame | × r4, fim | × PassingMain_v2 | × Omega |
|---|---|---|---|---|---|---|
| `b10_so_fixos` | 33% → 17% → 14% | 21,2 → 14,3 m | 46% → 53% | −2,33 | −0,05 | +1,02 |
| `b10_so_selfplay` | 34% → 17% → 13% | 24,4 → 23,1 m | 29% → 43% | −0,81 | +1,08 | −2,05 |

**O que os números mostram.**
- **O estilo do professor cai no mesmo ritmo nos dois braços.** Pela regra da entrada de 16/11, os dois caindo quer
  dizer que quem desmonta o 2-2 é o PPO sem âncora, otimizando o placar. Não é o self-play nem os adversários fixos.
  Junto com a rodada 3 e os dois `b9`, é a quarta vez que tirar o KL leva ao mesmo resultado.
- **O lote decide o que entra no lugar.** Só contra adversários fixos, o time junta os jogadores, de 21 para 14 m, e
  passa a segurar o Omega, +1,02, mas despenca contra o r4, que nunca vê. Só em self-play, mantém o espaçamento, ~23 m,
  segura o r4 e o PassingMain_v2, mas despenca contra o Omega, −2,05, que não está no lote. Cada braço se especializa
  no que enfrenta, como os dois `b9`: o caçador do template com o template no lote, o bloco baixo sem ele.
- **Ressalva:** 1 seed por braço e avaliações de 64 partidas.

**Decisão.** Confirma o KL na receita e explica os estilos novos dos treinos longos: o PPO sem âncora larga o estilo do
professor por conta própria, e a forma que aparece no lugar é a especialização nos adversários do lote. Não entra
como experimento novo. No relatório, dá uma frase na seção 3.4.

## 2026-11-19 — As checagens do começo, refeitas no `my_team` (r4), e os vídeos dos estilos novos

**Motivo.** O Fred perguntou se os times novos ainda passam pelas checagens do começo do projeto. O fechamento cobre o
portão, o vício pelos reservados, o estilo e a exportação conferida pelo probe; o `arena.check` cobre o tempo de `act` e o
probe. Desde 03/11 não tínhamos refeito estes:
- o time contra estátuas, em que os primeiros agentes ficavam com a bola no pé de uma estátua 90% do tempo;
- o time contra o aleatório, no cuju;
- o campo espelhado, em que o 1→4 caía de +5,39 para −0,59 contra a IA 1,0.

**O que rodou.** `python -m treino.avaliacao relatorio/dados/b8e_liga_r4/campeao_principal_r4.pt`, 64 partidas, determinístico e
com o anticongelamento da submissão, `--parado-max 30 --parado-modo template`, no Mac, ~2 min cada. Os JSON estão em
`relatorio/dados/agente_final/estatua_r4.json`, `aleatorio_r4.json` e `espelho_r4.json`.

| teste | V–E–D | saldo | gols pró–contra | maior trecho parado | ação mais usada |
|---|---|---|---|---|---|
| estátuas | 64–0–0 | +12,47 | 12,5–0,03 | 9,1 s | 31% |
| aleatório | 64–0–0 | +13,06 | 13,1–0,0 | 3,3 s | 26% |
| IA 0,05, campo espelhado | 62–2–0 | +3,94 ± 0,22 | 4,06–0,12 | | |
| IA 1,0, campo espelhado | 35–20–9 | +0,66 ± 0,14 | 0,98–0,33 | | |

**O que mostra.** Nenhuma das falhas antigas voltou. Contra estátuas, a bola fica parada com elas 17,6% do tempo,
contra os 90% dos primeiros agentes, e o time faz 12,5 gols por partida. O campo espelhado dá o mesmo que o normal da
tabela 7, +3,77 e +0,55, então não há lado preferido. A ação mais usada fica em 26–31%, longe dos 90% em que o
verificador avisa. Contra os adversários do perfil, o maior trecho parado é de 2,6 a 5 s, e a bola fica parada conosco
menos de 1% do tempo.

**Falta.** A tabela 8, na arena, com muitas partidas contra o `random`, o `builtin` e as versões anteriores. E rodar
essas mesmas checagens em quem for candidato a substituir o r4.

**Vídeos.** `experimentos/scripts/video_partida.sh`, 1 partida cada, na arena do Mac:
- `relatorio/video/atacante_fixo_x_r4/match000_1182789725.mp4`, o `b9_livre` à esquerda, 0-4 para o r4;
- `relatorio/video/bloco_baixo_x_r4/match000_1557852614.mp4`, o `b9_livre_organizado` à esquerda, 0-5 para o r4.

Os dois foram exportados em `teams/b9_livre` e `teams/b9_livre_organizado`, com o probe em 800/800. Os vídeos ficam
fora do git.

## 2026-11-19 — Reservados de estilo no portão e as checagens do começo no fechamento

**Motivo.** O Fred perguntou se os treinos novos só ficam bons contra quem viram. Ficam, quando não têm âncora ou têm
um lote estreito: o b10, o enxame da liga, o 1→4 com o lado fraco da IA. O portão protege o `my_team` disso com os
reservados, mas os 3 que temos, a liga s1, o 1→4 s3 e a v2 s1, são do enxame ou do começo. Eles só pegam vício contra
times desorganizados. O Omega, o melhor teste externo, entrou no treino em 12/11. E as checagens do começo, estátuas,
aleatório e campo espelhado, não rodavam nos candidatos.

**O que mudou** (pedido do Fred):
- `experimentos/scripts/torneio_cuju.py` ganha o `--reservado-estilo`, um segundo grupo de reservados com a sua linha no
  portão. "Piorar com significância" contra ele também reprova. O grupo antigo continua igual, então o `× reservados`
  segue comparável com os fechamentos anteriores.
- `experimentos/scripts/fechamento.py` passa como reservados de estilo o r3 sem KL, em
  `relatorio/dados/b8d_liga_r3/principal_r3.pt`, e os dois braços do b10, em `relatorio/dados/b10_origem_enxame/`. Os três
  estão fora do pool de todos os treinos, inclusive do `b11_longo` e do `r5_longo`. O atacante fixo e o bloco baixo não
  servem como reservados, porque estão no pool dos treinos longos de agora.
- O fechamento roda as checagens do começo no campeão e em cada candidato que passa: estátuas, aleatório, IA em 5
  dificuldades e IA com o campo espelhado em 0,05 e 1,0, com 64 partidas cada, como na submissão. Os resultados entram
  numa tabela no `LEIA.md`, com alertas: menos de +3 contra estátuas ou contra o aleatório, bola parada por mais de 20 s,
  uma ação em mais de 90% das escolhas, ou o campo espelhado 1 gol pior contra a IA 1,0. São ~7 min por time no lab.

**Teste.** No Mac, com 2 partidas por par, rodaram o torneio com os dois grupos e o portão com a linha nova. As
checagens, com 4 partidas, rodaram no r4 e no M2. As linhas novas valem já para o fechamento dos jobs 1864 e 1866, entre
20 e 21/11, depois do `git pull` no clone do lab.

**A tabela 8 na arena ficou para depois.** O torneio no Mac, com o `my_team`, 8 versões anteriores, o `random` e o
`builtin`, foi bloqueado pela permissão do Claude Code. Fica para rodar à mão no Mac.

## 2026-11-19 — O enxame dos adversários, medido contra o mesmo time

**Motivo.** Nos vídeos, o Fred achou o r4, o atacante fixo e o bloco baixo parecidos, com momentos de enxame. O perfil
só media o enxame do nosso time, e ele pediu o dos adversários, incluindo o Omega.

**O que rodou.** O `treino/avaliacao.py` ganhou o `enxame_deles`, a mesma régua do `enxame` para o time da direita,
no commit `36d4e37`. Cada adversário jogou 64 partidas contra o r4 no cuju, determinístico e com o anticongelamento.
Os números estão em `relatorio/dados/perfil_estilo/enxame_adversarios_1911.csv`.

| adversário do r4 | enxame dele: 3+ a < 10 m da bola | jogadores dele perto da bola | distância entre eles | enxame do r4 nesse jogo |
|---|---|---|---|---|
| IA 0,05 | 5% | 1,36 | 21,3 m | 18% |
| template, 1 jogador + IA | 8% | 1,52 | 19,8 m | 33% |
| GKBug_v0 | 6% | 0,96 | 38,3 m | 4% |
| 3-1_formation | 8% | 1,01 | 27,8 m | 11% |
| **PassingMain_v2, o professor** | **13%** | 1,39 | 24,2 m | 12% |
| **Omega** | **13%** | 1,44 | 21,9 m | 16% |
| KL fixo s2 | 14% | 1,46 | 25,0 m | 15% |
| M2 | 17% | 1,54 | 24,2 m | 16% |
| **r4 contra ele mesmo** | **19%** | 1,61 | 23,5 m | 18% |
| bloco baixo, `b9_livre_organizado` | 34% | 1,82 | 15,8 m | 19% |
| atacante fixo, `b9_livre` | 39% | 1,94 | 16,1 m | 25% |
| r3 sem KL | 44% | 2,10 | 15,6 m | 28% |
| 1→4 s3 | 45% | 2,04 | 8,2 m | 40% |
| liga s1 | 67% | 2,84 | 7,2 m | 32% |
| defense_v3, do GRF MARL | 68% | 2,79 | 10,2 m | 32% |

**O que mostra.**
- **Todo time organizado tem momentos de enxame.** O professor e o Omega passam 13% do tempo com 3 ou mais jogadores
  perto da bola. O r4 passa 19%, um pouco acima. Os momentos que o Fred viu são normais para o nível.
- **Os dois estilos dos treinos longos têm o dobro**, 34–39%, sem chegar ao enxame de verdade, 45–68%. Confirma a
  leitura de 19/11: são variações do r4, mais juntas, e não estilos novos.
- **Um dos 9 do GRF MARL é um enxame.** O defense_v3 tem 68%, como a liga s1. O pool do treino já tinha um enxame de fora.
- **O r4 muda com o adversário.** O enxame dele vai de 4% contra o GKBug_v0, que se espalha, a 33% contra o template e
  ~32% contra os times de enxame.
- O r4 contra ele mesmo dá +0,25 e o mesmo enxame dos dois lados, 18% e 19%, o que confere a métrica nova.

## 2026-11-19 — Tabela 8: o agente final contra o `random`, o `builtin` e as versões anteriores, na arena

**O que rodou.** No Mac, com o Docker, a arena oficial:
`docker compose run --rm arena python -m arena.tournament my_team teams/campeao_b2_tpl_ppo1_v2_s1
teams/b2b_b2b_v2_1para4_s3 teams/b2b_b3_liga_s1 teams/b4_b4_dest_passe teams/b4b_b4b_kl_fixo_s2 teams/b4c_geracao2
teams/b8_principal_r1 teams/b8_principal_r2 --anchors random,builtin --out relatorio/arena/final/torneio -n 20
--workers 6`. São 11 times e 1.100 partidas, 20 por par com os lados alternados. Rodou com o `caffeinate`, ao mesmo
tempo que a medição do enxame dos adversários.

| time | rating [IC 95%] | V–E–D do `my_team` | saldo do `my_team` [IC 95%] |
|---|---|---|---|
| **`my_team`, r4** | **1600 [1526, 1695]** | — | — |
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

**O que mostra.**
- **A ordem do rating é a ordem cronológica da linhagem da destilação**, do aluno do passe à rodada 2, com o r4 em 1º.
  A arena confirma o que os portões do cuju decidiram.
- **O `my_team` não perde de nenhuma versão anterior.** Contra a rodada 1, o IC cruza o zero, com +0,30 [−0,43, +1,03] em
  20 partidas. Contra a rodada 2, o campeão que ele substituiu, faz +0,80, perto dos +0,40 do portão no cuju.
- **As versões que imitam o template ficam muito abaixo**, com 20 vitórias do `my_team` em 20 e +8 a +9 por partida.
  A liga s1, o enxame, resiste mais, com +3,70.
- **Nenhuma derrota por WO** nas 1.100 partidas. O `act` do `my_team` levou 0,38 ms em média, e no pior caso 51 ms,
  muito abaixo de 1 s.

**Relatório.** A tabela 8 entrou na seção 3.6, com um parágrafo. O PDF continua com 6 páginas.

## 2026-11-19 — `b12_penalidade_enxame`: uma penalidade de enxame no lugar da âncora

**Motivo.** Ideia do Fred. O enxame é a resposta mais fácil contra o enxame, e os times organizados e fortes vencem os
de enxame. O r4 faz 20-0 contra a liga s1 e o 1→4 na tabela 8. Quatro vezes, tirar o KL desfez o 2-2 e piorou o time,
e o que entrou no lugar ficou mais junto da bola, com 34–44% dos passos com 3 ou mais na bola, contra 19% do r4. A
pergunta é se uma penalidade segura a forma sem o professor. O Fred levantou o risco da defesa: com a penalidade em todo
passo, o 3º jogador pode deixar de ajudar a defender. Ele sugeriu compensar com um peso maior no gol sofrido.

**O que mudou no código.**
- `treino/ambiente.py`: `recompensa.enxame`, `-w` por passo para cada jogador de linha nosso além do 2º a menos de
  10 m da bola, a mesma régua do `enxame` da avaliação. Com `enxame_fase: ataque`, só paga quando o último time com a
  bola foi o nosso. No `ppo.py`, as chaves são `r_enxame` e `r_enxame_fase`, com o padrão 0, e o b11 não muda.
- `treino/testes.py`: o teste 5 compara a penalidade do ambiente com uma contagem à parte em numpy, nas duas fases.
- `treino/avaliacao.py`: o enxame separado por fase, `enxame_com_bola` e `enxame_sem_bola`, dos dois times. As
  avaliações do treino passam a gravar o enxame e a distância entre companheiros contra cada adversário.

**A bateria.** `baterias/b12_penalidade_enxame.yml`, 4 braços, todos do r4, 100M, sem KL, com o lote do `b9_livre` e a
seed 1. O peso é 0,001 por jogador a mais por passo. Com ele, o r4 pagaria ~0,6 gol por partida e a liga s1 ~2,5.

| braço | penalidade | gol sofrido |
|---|---|---|
| `b12_controle` | nenhuma | 1 |
| `b12_enxame_sempre` | todo passo | 1 |
| `b12_enxame_ataque` | só com a bola nossa | 1 |
| `b12_enxame_gol_contra` | todo passo | 2 |

O `sempre` contra o controle mede se a penalidade segura a forma. Os outros dois são os dois remédios para a defesa,
cada um contra o `sempre`. O peso no gol sofrido nunca rodou, só estava nas baterias adiadas.

**Onde o enxame acontece, antes de rodar.** Para escolher a fase, refiz a medição de 19/11 com o enxame separado pelo
último time com a bola. Cada adversário jogou contra o r4 no cuju, determinístico e com o anticongelamento. Contra as
nossas redes, foram 128 partidas com os lados trocados, e contra os outros, 64. As porcentagens são dos passos de cada
fase.

| adversário do r4 | enxame do r4, com a bola / sem | enxame do adversário, com a bola / sem |
|---|---|---|
| PassingMain_v2 | 12% / 12% | 11% / 14% |
| Omega | 17% / 15% | 10% / 16% |
| r4 contra ele mesmo | 19% / 21% | 19% / 21% |
| bloco baixo | 18% / 25% | 42% / 30% |
| atacante fixo | 23% / 30% | 44% / 35% |
| r3 sem KL | 25% / 31% | 49% / 38% |
| 1→4 s3 | 36% / 50% | 63% / 37% |
| liga s1 | 27% / 36% | 78% / 60% |
| defense_v3 | 30% / 33% | 73% / 63% |

- **Os times de enxame se juntam mais com a bola.** A liga s1 tem 78% com a bola e 60% sem, o 1→4 63% e 37%. Com a bola,
  ficam de 42 a 78%, e o professor e o Omega de 10 a 11%. É ali que eles mais se afastam dos times organizados.
- **O r4 faz o contrário.** Junta um pouco mais sem a bola, de 21 a 50% contra os times de enxame, quando eles vêm
  com todos para cima dele.
- Por isso, o braço `ataque` mira o que separa o enxame do 2-2 e deixa livre a marcação que o r4 já faz. O `sempre` pega
  também a defesa, onde os times de enxame ficam de 30 a 63%.

**Conferido no Mac.** O `python -m treino.testes` passa inteiro, com o teste 5. A miniatura dos 4 braços na CPU, com
`device=cpu wandb=false`, 16 mil passos e 4 partidas por avaliação, terminou em 3–5 min cada. As configs gravam
`r_enxame`, `r_enxame_fase` e `r_gol_contra`, e o `avaliacao.csv` grava o enxame com e sem a bola contra cada adversário.
A pasta da miniatura foi apagada.

**No lab.** Commit `81161cd`. Ao conferir as vagas, a seed 2 do b11 estava morta. Às 05:48, o e4 e o c5 caíram juntos.
O 1868 voltou para a fila e morreu no b1 com o sinal 53, depois de só 20M passos e sem `retomada.pt`. O 1864 voltou duas
vezes, a última às 10:38, sempre no c5, e retomou do `retomada.pt`: às 14:40 UTC estava em 575M de 1,5B.
- **A b12 roda no job 1888, no c4**, pela fila `~/fila/fila2.txt`, sem os PCs a1, a2, b1 e d1, que já falharam. Depois
  da b12 vem o fechamento, e depois a seed 2 do b11 de novo, do zero, com o fechamento dela. Pelo b10, cada braço leva
  ~80 min de treino e ~50 de avaliação com `--por-gpu 1`, ~9 h a bateria. A fila do 1868 ficou em `fila2.txt.job1868`.
- **Saiu o `fechamento.py --so-marcar` do começo da `fila.txt`.** Ele já tinha marcado as seeds de 17/11, e o job roda a
  fila de novo a cada volta. Uma volta depois do fim da b12 marcaria os braços dela como avaliados sem avaliar. A fila
  anterior ficou em `fila.txt.antes_b12`.

**Parcial, 19/11 às 17h40.** O controle e o `sempre` terminaram, cada um com ~77 min de treino e ~49 de avaliação. Os
números abaixo são da última avaliação do treino, em 100M, com 64 partidas por adversário e sem intervalo de confiança.

| | controle | `sempre` |
|---|---|---|
| saldo contra a IA | +3,47 | +3,59 |
| gols sofridos da IA por partida | 0,27 | 0,44 |
| enxame contra a IA, com / sem a bola | 48% / 30% | 14% / 10% |
| distância média entre companheiros | 14,4 m | 26,2 m |
| saldo médio contra as 8 redes do treino | −0,13 | −0,14 |
| contra o r4 | −1,16 | −0,92 |
| contra o Omega | +0,98 | −1,50 |

- **No comportamento, a penalidade funciona.** O enxame contra a IA cai de 37% para 12%, e contra as redes de 32–58%
  para 7–23%. O controle, sem a âncora, vai se juntando ao longo do treino: 23% na primeira avaliação, com 10M, e 37% no fim.
- **No placar, empata na média.** O `sempre` melhora contra o r2, +0,77, o PassingMain_v2, +0,79, e o GKBug, +0,53.
  Piora contra o Omega, −2,48, sofrendo 3,0 gols por partida, e contra o self-play do b3, −0,37.
- Nenhum dos dois vence o r4 no treino. Quem decide é o portão do fechamento, depois dos 4 braços.

**O chutão, 19/11 à noite.** No vídeo contra o r4, o Fred viu que, com 3 perto da bola, o `sempre` manda a bola para frente
de qualquer jeito, um jeito rápido de parar de pagar a penalidade. Medido no Mac, com 32 partidas determinísticas
contra o r4 e cada bola que sai do pé de um dos nossos, qualquer que seja a ação:

| | r4 | controle | `sempre` |
|---|---|---|---|
| saídas de bola longas, de mais de 25 m, com 3+ perto | 12% | 10% | 25% |
| idem, com menos de 3 perto | 29% | 36% | 26% |
| bolas longas por partida | 7,7 | 5,2 | 6,3 |
| bolas longas que ficam com o adversário | 29% | 45% | 42% |
| saídas curtas que chegam a um companheiro | 34% | 36% | 28% |

- **O Fred viu certo.** Com 3 perto da bola, o `sempre` manda a bola longe em uma de cada quatro saídas, duas vezes e meia
  o controle. A penalidade depende de onde a bola está, e mandar a bola embora é o jeito mais rápido de parar de pagar.
- **O passe não apareceu.** Os três quase não usam as ações de passe, e o passe curto, a ação 11, nunca é a mais provável
  em nenhum deles. As saídas curtas que chegam a um companheiro caem de 36% para 28%.
- **Nem toda bola longa é chute.** Das bolas longas do `sempre`, só ~28% saem até 1 s depois de o dono pedir passe longo
  ou chute, contra 53% no controle. O resto sai de toques de quem tinha a bola havia 1 a 5 passos, quase sempre correndo
  para a frente. Em bola chutada, o `sempre` faz até menos bola longa que o controle, 1,5 contra 2,2 por partida.
- Os scripts e os números ficaram fora do repositório.

**Portão, 19/11 às 22h19.** O fechamento da fila do job 1888 levou 1 h 34 min e está em
`runs/fechamento/20261119_2045/LEIA.md`, no lab. Nenhum braço passa. Saldo por partida, com o IC 95% no confronto
direto contra o r4, de 256 partidas.

| contra | r4 | controle | `sempre` | `ataque` | `gol_contra` |
|---|---|---|---|---|---|
| confronto direto | — | −1,34 [−1,59, −1,09] | −0,88 [−1,10, −0,65] | −1,12 [−1,35, −0,89] | −0,43 [−0,61, −0,24] |
| 9 GRF MARL | +1,55 | +0,42 | +0,49 | +0,50 | +0,36 |
| Omega | +1,50 | +0,57 | −0,92 | −0,37 | −0,29 |
| template | +7,95 | +9,45 | +8,94 | +8,99 | +7,79 |
| reservados | +8,06 | +6,78 | +6,70 | +5,71 | +5,44 |
| reservados de estilo | +1,45 | +0,30 | +0,28 | +0,03 | +0,74 |
| ações iguais às do PassingMain_v2 | 39% | 15% | 14% | 16% | 15% |

- **Quem derruba é a falta de âncora, não a penalidade.** O controle, sem penalidade nenhuma, perde do r4 por 1,34, mais
  que os três braços com ela. É a quinta vez que tirar o KL piora o time.
- **Entre os braços com penalidade, o gol sofrido com peso 2 é o que menos perde do r4**, −0,43, e o melhor contra os
  reservados de estilo, mas o pior contra os reservados antigos.
- Todos pioram ~1,1 gol por partida contra o GRF MARL. Contra o template, melhoram todos, menos o `gol_contra`.
- **Decisão:** a penalidade de enxame não entra no agente final. A b13 tem a mesma receita sem KL, então serve para medir
  se o passe aparece, comparada com o `b12_controle`, e dificilmente dá um candidato a `my_team`.

## 2026-11-19 — `b13_passe_espaco`: o passe no lugar do chutão

**Por quê.** Ideia do Fred, depois do vídeo do `b12_enxame_sempre` contra o r4. A penalidade de enxame espalhou o time,
mas não trouxe o passe. Com 3 perto da bola, quem tem a posse manda a bola para frente, e a medida acima confirma isso: a
bola longa vai de 10% para 25% das saídas com 3 perto. A penalidade dependia de onde a bola estava, e mandar a bola embora
era o jeito mais rápido de parar de pagar. O Fred perguntou se valia partir de uma rede mais maleável ou mudar a
recompensa. A recompensa, porque qualquer rede acharia o mesmo atalho.

**O que entrou no código.**
- `treino/ambiente.py`, três termos na `ConfigRecompensa`:
  - `espaco` paga por passo cada par de jogadores de linha nossos a menos de 10 m um do outro, além do 1º par. É o enxame
    medido sem a bola, e chutar a bola longe não muda a distância entre os companheiros.
  - `passe` paga o passe curto certo. A bola tem de ser chutada até 1 s depois de o dono pedir passe ou chute, das ações
    9 a 12. Ela chega a outro jogador de linha nosso sem o adversário tocar nem sair de jogo, a até 20 m, e quem recebe
    estava sem adversário a 4 m quando ela saiu. No máximo 3 passes pagos por posse, contra o toca-para-o-lado.
  - `passe_errado` cobra a bola chutada que o adversário recolhe.
- `treino/avaliacao.py`: `passes_curtos`, o passe que a recompensa paga sem o limite e sem o livre, e `bolas_longas`,
  toda bola que sai do pé e anda mais de 25 m, por partida. Os dois entram também nas avaliações contra cada rede.
- `treino/testes.py`, teste 6: os três termos do ambiente batem com uma contagem à parte em numpy, em 1.500 passos e 8
  partidas, com ações aleatórias.

**O que ficou de fora, e por quê.**
- **A perda de posse qualquer.** Toda posse acaba, então ela pesaria em toda bola recuperada. Contra o r4, perdemos a bola
  ~40 vezes por partida, e o chutão é ~2,5 delas. Um peso que pesasse no chutão desanimaria a recuperação.
- **A bola que sai do pé sem pedido de chute.** No GRF, o desarme também solta a bola antes de o adversário pegá-la: sem
  o filtro, o passe errado contava ~35 por partida contra o r4, quase as mesmas 40 perdas de posse. Com o filtro, 1,5 a 3,7.

**Os pesos.** Medidos com o r4, o controle e o `sempre`, em 32 partidas contra a IA e contra o r4:

| termo e peso | r4 | controle | `sempre` |
|---|---|---|---|
| `espaco` 0,00025, por partida, contra a IA / o r4 | 0,63 / 0,51 | 1,51 / 1,69 | 0,37 / 0,44 |
| enxame do b12 a 0,001, para comparar | 0,68 / 0,64 | 1,51 / 2,22 | 0,36 / 0,49 |
| passes que o `passe` pagaria, por partida | 0,6 / 1,1 | 0,3 / 0,2 | 0,3 / 0,4 |
| chutes que o `passe_errado` cobraria, por partida | 3,1 / 3,7 | 1,8 / 2,3 | 1,6 / 1,5 |

- O `espaco` a 0,00025 cobra do controle o mesmo que a penalidade do b12 cobrava.
- O passe certo e o errado valem 0,05 cada. Assim, só compensa tentar o passe com mais de 50% de chance de chegar. Um
  passe certo vale meio checkpoint, e os 3 pagos de uma posse valem 0,15 de gol.

**Os braços.** A mesma receita do b12: do r4, 100M passos, sem KL, lote do b9_livre, seed 1. O controle é o
`b12_controle`, que já rodou.

| braço | `r_espaco` | `r_passe` | `r_passe_errado` |
|---|---|---|---|
| `b13_espaco` | 0,00025 | — | — |
| `b13_passe` | — | 0,05 | 0,05 |
| `b13_passe_espaco` | 0,00025 | 0,05 | 0,05 |

**Conferido no Mac.** O `python -m treino.testes` passa inteiro, com o teste 6. A miniatura dos 3 braços na CPU, com
`device=cpu wandb=false`, 16 mil passos e 4 partidas por avaliação, terminou em ~14 min, sem erro. As configs gravam
`r_espaco`, `r_passe` e `r_passe_errado`, e o `avaliacao.csv` grava os passes curtos e as bolas longas contra a IA, o
template e cada rede, 22 colunas novas. A pasta da miniatura foi apagada.

**No lab, 20/11.** Roda no 2º job do Fred, o 1937, no PC d5, pela fila `~/fila/fila3.txt`, com o commit `d822a2f`. São
duas linhas. A primeira é a bateria, com `--por-gpu 1`. A segunda é o fechamento, que espera o job 1888 acabar, porque
dois fechamentos ao mesmo tempo leem o mesmo `runs/fechamento/avaliados.json` e um apaga o registro do outro. O 1936
tinha caído no b1, que já derrubou o job 249, e foi cancelado ainda nos testes da placa. Pelo b12, os 3 braços levam ~6 h
30 min. Um braço que terminar antes de o fechamento da seed 2 do b11 começar, no 1888, entra no portão de lá.

**Portão, 21/11 à 0h06.** Os 3 braços terminaram à 0h06, ~7 h depois de começar, e nenhum entrou no portão da seed 2,
que caiu antes. O fechamento deles está em `runs/fechamento/20261121_0006/LEIA.md`, no lab. Nenhum passa. Saldo por
partida, com o IC 95% no confronto direto contra o r4, de 256 partidas, e o `b12_controle` do portão de 19/11.

| contra | r4 | `b12_controle` | `b13_espaco` | `b13_passe` | `b13_passe_espaco` |
|---|---|---|---|---|---|
| confronto direto | — | −1,34 [−1,59, −1,09] | −0,66 [−0,88, −0,44] | −1,20 [−1,44, −0,96] | −1,26 [−1,47, −1,05] |
| 9 GRF MARL | +1,55 | +0,42 | +0,69 | +0,36 | +0,32 |
| Omega | +1,50 | +0,57 | −0,57 | +0,62 | −1,05 |
| template | +7,95 | +9,45 | +9,96 | +9,76 | +9,69 |
| reservados | +8,06 | +6,78 | +6,40 | +7,28 | +6,05 |
| reservados de estilo | +1,45 | +0,30 | +0,18 | +0,18 | −0,04 |
| ações iguais às do PassingMain_v2 | 39% | 15% | 16% | 14% | 14% |

**O comportamento, na última avaliação do treino.** São as 64 partidas com 100M, contra a IA e contra o r4. O b12 rodou
antes de a avaliação contar passes, então o controle, o `sempre` e o r4 foram medidos no Mac com o `treino.avaliacao`,
nas mesmas partidas e seeds. O saldo e o enxame do controle saíram iguais aos do treino.

| contra a IA / contra o r4 | r4 | `b12_controle` | `b12_enxame_sempre` | `b13_espaco` | `b13_passe` | `b13_passe_espaco` |
|---|---|---|---|---|---|---|
| passos com 3 ou mais perto da bola | 18% / 18% | 37% / 49% | 12% / 15% | 17% / 22% | 35% / 42% | 14% / 17% |
| passes curtos certos por partida | 0,77 / 1,42 | 0,59 / 0,61 | 0,36 / 0,56 | 0,39 / 0,41 | 0,72 / 1,95 | 0,59 / 1,47 |
| bolas longas por partida | 4,8 / 6,6 | 4,9 / 4,3 | 5,6 / 5,2 | 5,8 / 4,8 | 5,0 / 3,1 | 5,5 / 3,8 |

- **O comportamento muda como o pretendido.**
  - O `espaco` espalha o time quase tanto quanto a penalidade do b12, mas não traz o passe: 0,39 e 0,41 passes curtos por
    partida, menos que o controle.
  - O `passe` triplica os passes curtos contra o r4, de 0,61 para 1,95, acima dos 1,42 do próprio r4, e corta as bolas
    longas de 4,3 para 3,1. Sem o `espaco`, o enxame fica no nível do controle.
  - Os dois juntos fazem o time que o Fred procurava, espalhado como o `sempre` e com 1,47 passe curto por partida contra
    o r4.
  - A bola longa daqui conta qualquer bola de mais de 25 m, e não só as saídas com 3 perto, então a pergunta do chutão
    com 3 perto não foi refeita.
- **No placar, todos perdem do r4.** O `espaco` é o que menos perde, −0,66, metade do controle, mas cai contra o Omega.
  O `passe` e o `passe_espaco` perdem do r4 tanto quanto o controle, e o `passe_espaco` é o pior contra o Omega, −1,05.
  Contra o GRF MARL, os três jogam ~1 gol pior que o r4, como todos os braços sem KL do b12.
- **A sexta vez que tirar o KL piora o time.** Passar mais a bola não compensa o que se perde ao soltar a âncora.
- **Decisão:** nenhum dos três termos entra no agente final. Se o passe voltar, é com a âncora, com os mesmos termos e
  KL 0,02, que nunca rodaram.

## 2026-11-19 — O treino longo com âncora (`r5_longo`) passa no portão; o `r6_tizero_longo` não rodou

**O que rodou.** As duas últimas linhas da fila do job 1221, na conta do Daniel, no PC e5. O job terminou em 19/11,
depois de 40 h 03 min. O `b9_livre_r5_longo` tem 1,5B passos a partir do r4, com a receita do controle da rodada 5:
KL 0,02, γ = 0,993, pool com o r4 em dobro e os dois `b9_livre` finais. Pelo `resumo.json`, foram 1.186 min de treino
e 140 min de avaliação, a 21,1 mil passos/s.

**O portão.** O fechamento está em `runs/fechamento/20261119_0123/LEIA.md`, na conta do Daniel. A diferença é o saldo
por partida do candidato menos o do r4, com IC 95%. O confronto direto tem 256 partidas.

| contra | r4 | `r5_longo` | diferença |
|---|---|---|---|
| confronto direto | — | +0,77 [+0,57, +0,96] | |
| 9 GRF MARL | +1,55 | +1,82 | +0,27 [+0,10, +0,43] |
| Omega | +1,50 | +1,66 | +0,16 [−0,29, +0,62] |
| template | +7,95 | +10,91 | +2,96 [+2,29, +3,63] |
| reservados | +8,06 | +9,33 | +1,27 [+0,83, +1,70] |
| ações iguais às do PassingMain_v2 | 39% | 39% | |

- Passa, e não piora contra nenhum adversário. Contra o Omega o IC cruza o zero, então lá é empate.
- O estilo é o do r4: 39% de ações iguais às do PassingMain_v2.
- Foi exportado em `teams/b9_livre_kl002` no lab. O nome vem do run, sem o rótulo, e uma cópia ficou em
  `teams/r5_longo` para o próximo fechamento não sobrescrever. O `my_team` continua o r4.

**Correção da entrada "5 seeds de cada receita".** O `tizero` longo não rodou. Ele era o `r6_tizero_longo`, com 2,5B
passos, `r_agrupamento` 0,001 e `r_passe` 0,05, no job 1788. O job caiu em 8 s no PC f2: os testes da placa deram
"CUDA unknown error" e não enxergaram a GPU. Depois disso o f2 ficou `down*` no `sinfo`. A receita também perdeu
o motivo, porque o `tizero` de 100M empatou com o r4 no portão (−0,02 [−0,22, +0,18]).

**O código do TiZero fica fora do git.** As duas ideias já têm versão do Fred no git. A `enxame` da b12 cobra por
jogador além do 2º perto da bola; a `agrupamento` do TiZero cobrava uma vez por passo com 3 ou mais. O `passe` da b13
paga o passe curto completo; o `passe` do TiZero pagava o passe pedido pelo dono e recebido por um companheiro, e as
duas chaves teriam o mesmo nome no `ppo.py`. O `r5_tizero` rodou com o commit `8c77976` e as mudanças locais em
`treino/ambiente.py` e `treino/ppo.py`, que o `meta.json` do run lista sem o conteúdo. O conteúdo fica num patch na
pasta local do Daniel, fora do repositório.

**O próximo treino: `r6_continua`.** A curva do `r5_longo` contra o r4, na avaliação do treino com 64 partidas, ainda
subia no fim: +0,09 em 1,10B, +0,56 em 1,31B, +0,83 em 1,42B e +0,77 em 1,50B. O b11 do Fred recomeça do r4 com
γ = 0,997. O `r6_continua` testa outra coisa: se a subida continua depois de 1,5B. Ele parte do `final.pt` do
`r5_longo` e roda mais 1,5B passos com a mesma receita. Só mudam três coisas:
- o ponto de partida;
- o pool, com o `r5_longo` em dobro no lugar do r4 em dobro e o r4 uma vez;
- o `avaliar_contra`, com o `r5_longo` na frente.

A taxa de aprendizado recomeça em 3e-4 e cai até 3e-5, como no `r5_longo`. A fila (`~/fila/fila_r6.txt`) tem três
linhas:
1. o treino;
2. um confronto de 256 partidas contra o `r5_longo`;
3. o fechamento contra o r4.

Pelo ritmo do `r5_longo`, a fila leva ~22 h de treino e ~2 h 20 min de avaliação. Ficam fora os PCs a1–a5, b1, b2,
d1, e1 e f2. Se o r6 vencer o `r5_longo` no confronto, a subida continua e vale treinar mais. Se empatar, o treino
longo chegou ao teto com essa receita.

## 2026-11-20 — O treino longo com γ = 0,997 passa no portão e vira o `my_team`

**O fechamento.** A última linha da fila do job 1864, o `fechamento.py --contas` com a conta do Daniel, rodou de 20/11
à 1h27 até as 6h, 4 h 33 min, com 11 candidatos: o b11, o `r5_longo`, a rodada 5 e os dois braços do b10. O resultado
está em `relatorio/dados/b11_longo/fechamento_2011.md`. O treino do b11 levou 1.192 min, ~19 h 50 min, e a avaliação
140 min, a 21,0 mil passos/s. Passam três: o b11, o `r5_longo` e o γ = 0,997 de 100M. Os dois últimos repetem os números
do portão anterior, +0,77 e +0,21, porque as partidas do portão têm seeds fixas. A entrada do b11 dizia que o portão do
γ = 0,997 seria refeito com partidas novas, e não foi.

| contra | r4 | `b11_longo_gamma997` | diferença | `r5_longo` |
|---|---|---|---|---|
| confronto direto | — | +1,05 [+0,84, +1,25] | | +0,77 [+0,57, +0,96] |
| 9 GRF MARL | +1,55 | +2,57 | +1,01 [+0,84, +1,18] | +1,82 |
| Omega | +1,50 | +2,48 | +0,98 [+0,47, +1,49] | +1,66 |
| template | +7,95 | +12,90 | +4,95 [+4,17, +5,72] | +10,91 |
| reservados | +8,06 | +10,11 | +2,04 [+1,59, +2,49] | +9,33 |
| reservados de estilo | +1,45 | +2,63 | +1,17 [+1,00, +1,35] | +2,25 |
| ações iguais às do PassingMain_v2 | 39% | 40% | | 40% |

- **Passa com a maior margem que já tivemos**, com o IC acima de zero em todas as linhas. Não há sinal de vício: o ganho
  contra os reservados, +2,04, acompanha o ganho contra o GRF MARL e o Omega.
- **O estilo não mexe**, 40% das ações iguais às do PassingMain_v2. O ganho veio sem largar o professor.
- **O b11 fica acima do `r5_longo` em todas as linhas**, +1,05 contra +0,77 no confronto direto. Os dois só têm o r4 em
  comum, e os ICs do confronto se sobrepõem, então o γ ainda não está separado da seed. Quem separa é a seed 2, que
  termina hoje à noite, e um confronto direto entre os dois.
- **A curva contra o r4 no treino**, 64 partidas a cada ~52M, oscila em volta de zero até 470M, de −0,47 a +0,31. Passa
  de +0,4 em 577M, chega a +0,98 em 944M e fica entre +0,67 e +1,33 de 1B em diante, com +1,06 no fim. Com 1B, o
  `r5_longo` estava em torno de zero.
- **As checagens do começo não dão alerta.** Contra a IA 0,05, +5,38 por partida, contra +3,75 do r4. Na 1,0, +1,06
  contra +0,55. Com o campo espelhado, +5,11 e +0,80. Contra as estátuas, +15,47, e contra o aleatório, +14,12. O maior
  trecho parado é de 8,5 s, e a ação mais usada fica em 32%.

**O `my_team`.** Pedido do Fred. O `final.pt` está versionado em `relatorio/dados/b11_longo/campeao_b11_gamma997_s1.pt`,
com o mesmo md5 do lab, e foi exportado para `my_team/` com `team: anticuju`. Os pesos são iguais aos da exportação do
fechamento. O `arena.check` no Mac deu PASS: probe 800/800, `act()` com 0,17 ms em média, 3 vitórias contra o random, por
41-0 em gols, e 3 contra o builtin, por 16-0. O resultado ficou em `relatorio/arena/check_my_team_b11_s1.json`, fora do git.

**O que muda no lab.** O fechamento usa como campeão a 1ª linha do `my_team/agent.py` do clone do lab, que só muda num
`git pull`. Os fechamentos desta noite, da seed 2 no 1888 e da b13 no 1937, rodam na passada que começou no commit
`d822a2f` e ainda comparam com o r4. Assim a seed 2 fica comparável com a seed 1. Depois do commit com o `my_team` novo,
as próximas filas comparam com o b11.

**Falta.** A tabela 8 e a seção 2 do relatório foram feitas com o r4. Com o agente final novo, o b11 vira a fase 7.

## 2026-11-20 — Queda do c2 e do c4: a seed 2 do b11 e o `r6_continua` retomam do checkpoint

Às 9h06 de 20/11, o c2 e o c4 caíram, com `NODE_FAIL` no `sacct`. O SLURM recolocou na fila os dois jobs que rodavam
neles: o 1888, do Fred, com a seed 2 do b11, e o 1903, do Daniel, com o `r6_continua`. Às 9h08 os dois subiram no d4 e
no c2, e caíram de novo às 9h35. Rodam desde 9h37 no f4 e no c2. Cada fila recomeçou do início. A b12 e o fechamento
passaram direto, com "nada novo", e os dois treinos retomaram do último checkpoint às 9h44. Perderam ~40 min. Às 15h, a
seed 2 estava em 1,09B de 1,5B e o `r6_continua` em 1,04B. Pelo ritmo, os treinos terminam por volta das 21h e das 22h.
O job 1864 tinha terminado às 6h, antes da queda. Às 16h45, 17 dos 28 PCs estavam `down` ou `drained`.

**A seed 2 cai de novo, às 18h43, com falha de segmentação.** No f4, com 1,33B de 1,5B passos, o processo do treino
morreu com o sinal 11, sem traceback no log, e o lançador marcou `ERRO -11 (539 min)`. O PC continuou no ar, e o
`r6_continua` do Daniel, que estava no mesmo ponto do treino no c2, seguiu. O fechamento do 1888 rodou em seguida sem
candidatos, e o job terminou. O último `retomada.pt` é das 18h29, em 1,31B, então perdem-se ~17M passos. Faltam ~190M, ou
~2h30 de treino, mais a avaliação final e o fechamento. Para retomar, basta rodar de novo a mesma linha do lançador. Às
19h15, a pedido do Fred, a retomada e o fechamento dela entraram no fim do `~/fila/fila3.txt`, a fila do job 1937. Assim
ela roda depois da b13, sem ocupar a segunda vaga do lab.

**A troca da fila cortou a passada em andamento.** O arquivo novo entrou com `mv`, na máquina de acesso. A pasta pessoal
é de rede, e o job, no d5, perdeu o arquivo que estava lendo, com `read error: Stale file handle` no log. A primeira
passada parou à 0h06 de 21/11, logo depois dos braços da b13 e antes do fechamento deles. Como a fila mudou, o job fez
uma segunda passada e rodou tudo: o fechamento da b13, da 0h06 à 1h19, a seed 2, da 1h19 às 4h17, e o fechamento dela,
até as 4h58. Nada se perdeu, porque cada passada repassa a fila inteira. Fica a regra de que trocar a fila com `mv`
interrompe a passada em andamento. O resultado da seed 2 está na entrada de 21/11.

## 2026-11-21 — A seed 2 do γ = 0,997 também passa no portão; o `r6_continua` empata com o `r5_longo`

**A seed 2.** A retomada levou 178 min com a avaliação final, e o fechamento está em
`runs/fechamento/20261121_0417/LEIA.md`, no lab. O campeão do portão ainda é o r4, como no da seed 1. Saldo por partida,
com o IC 95% no confronto direto, de 256 partidas.

| contra | r4 | seed 1 | seed 2 | `r6_continua` |
|---|---|---|---|---|
| confronto direto | — | +1,05 [+0,84, +1,25] | +0,84 [+0,61, +1,06] | +0,70 [+0,49, +0,91] |
| 9 GRF MARL | +1,55 | +2,57 | +2,44 | +2,17 |
| Omega | +1,50 | +2,48 | +2,33 | +2,22 |
| template | +7,95 | +12,90 | +11,90 | +11,88 |
| reservados | +8,06 | +10,11 | +9,75 | +9,39 |
| reservados de estilo | +1,45 | +2,63 | +2,67 | +2,32 |
| ações iguais às do PassingMain_v2 | 39% | 40% | 40% | 39% |

- **A subida do treino longo se repete.** A seed 2 vence o r4 por 0,84 gol por partida, e a seed 1 por 1,05. Os ICs se
  sobrepõem. As duas ganham do r4 em todas as linhas com o mesmo estilo, e a seed 1 fica um pouco acima em quase todas.
- **As checagens do começo não dão alerta.** Contra a IA 0,05, a seed 2 faz +5,34, e o r4 +3,75. Na 1,0, +0,62 contra
  +0,55. Com o campo espelhado, +5,58 e +0,95. O maior trecho parado é de 8,5 s, e a ação mais usada fica em 29%.
- A exportação do lab, em `teams/b11_longo_gamma997_s2`, reproduz o probe 800/800. Ela não veio para o Mac.

**O `r6_continua`, do Daniel.** Mais 1,5B a partir do `r5_longo`, com a mesma receita, no job 1903 da conta dele. O
confronto direto contra o `r5_longo`, em 256 partidas, deu −0,03 [−0,22, +0,16], com 89 vitórias, 75 empates e 92
derrotas. No portão das 22h08 de 20/11, na conta dele, passa contra o r4 por +0,70 [+0,49, +0,91], e o `r5_longo` tinha
passado por +0,77. As checagens dão um alerta, um trecho de 267 s com a bola parada, e o r4 fica em 9,1 s.

- **Mais 1,5B a partir do `r5_longo` não mudou nada.** Ele empata com o `r5_longo` no confronto e fica no mesmo nível
  contra o r4. Nesta receita, com KL 0,02 e γ = 0,993, o ganho do treino longo acabou antes de
  3B passos a partir do r4.

**Decisão.** O `my_team` fica com a seed 1 do b11, que tem a maior margem. As duas seeds passando sustentam no relatório
que o treino longo com âncora e γ = 0,997 é a fase 7 do agente final, e não um acaso de seed.

## 2026-11-21 — `b14_passe_ancora`: o passe da b13 com a âncora

**Por quê.** Pedido do Fred, depois do portão da b13. Sem KL, a recompensa de passe triplicou os passes curtos certos
contra o r4, e os pares colados espalharam o time, mas os três braços perderam do r4, de −0,66 a −1,26, como todos os
braços sem KL da b12. A pergunta agora é se, com a âncora segurando o time, o passe aparece sem perder do r4. O
precedente é o `tizero` da rodada 5 do Daniel, com KL 0,02 e a versão dele do passe e do agrupamento, que empatou com o r4.

**Os braços.** A receita da b13, com KL 0,02 para o PassingMain_v2, como no r4 e no b11. Do r4, 100M passos, lote do
b9_livre, seed 1. Tudo em `baterias/b14_passe_ancora.yml`.

| braço | `kl_prof` | `r_espaco` | `r_passe` | `r_passe_errado` |
|---|---|---|---|---|
| `b14_controle_kl` | 0,02 | — | — | — |
| `b14_passe_kl` | 0,02 | — | 0,05 | 0,05 |
| `b14_passe_espaco_kl` | 0,02 | 0,00025 | 0,05 | 0,05 |

- **O controle é novo.** O controle da rodada 5 tem outro pool, com o r4 repetido e os dois finais do b9_livre, e avalia
  a cada 80 updates em vez de 40.
- **O espaço sozinho ficou de fora.** Na b13 ele não trouxe passes, e com a âncora o time já fica perto dos 18% de
  enxame do r4.

**Conferido no Mac.** O `--dry-run` monta os 3 comandos com o `kl_prof` e os termos certos. A miniatura do
`b14_passe_espaco_kl` na CPU, com `device=cpu wandb=false`, 64 partidas por lote, 16 mil passos e 4 partidas por
avaliação, terminou em 2 min, sem erro, com o KL e os três termos na config. A pasta da miniatura foi apagada.

**No lab.** Job 2019, no PC b4, enviado às 13h21 de 21/11 e rodando desde 13h23, pela fila `~/fila/fila4.txt`: a
bateria, com `--por-gpu 1`, e o fechamento. O yml ainda não foi commitado, então a fila usa uma cópia em
`~/fila/b14_passe_ancora.yml`. O primeiro envio, o 2018, caiu no f4, onde a seed 2 do b11 morreu com falha de
segmentação, e foi cancelado ainda nos testes da placa. O campeão do portão é o `my_team` do clone do lab, ainda o r4,
como na b12 e na b13, porque a passada começou no commit `d822a2f`.

**Portão, 21/11 às 20h23.** Os três braços levaram 138, 138 e 137 min, das 13h30 às 20h24, e o fechamento terminou às
21h48. Está em `runs/fechamento/20261121_2023/LEIA.md`, no lab e no Mac. Saldo por partida, com o IC 95% no confronto
direto, de 256 partidas.

| contra | r4 | `controle_kl` | `passe_kl` | `passe_espaco_kl` |
|---|---|---|---|---|
| confronto direto | — | +0,19 [+0,00, +0,37] | +0,20 [+0,03, +0,37] | +0,07 [−0,12, +0,27] |
| 9 GRF MARL | +1,55 | +1,55 | +1,49 | +1,22, piora por 0,34 [0,18, 0,49] |
| Omega | +1,50 | +1,65 | +1,30 | +1,39 |
| template | +7,95 | +9,30 | +8,72 | +8,76 |
| reservados | +8,06 | +7,99 | +8,00 | +7,64 |
| reservados de estilo | +1,45 | +1,54 | +1,27 | +1,44 |
| ações iguais às do PassingMain_v2 | 39% | 39% | 39% | 40% |
| portão | | passa | passa | não passa |

O comportamento vem da última avaliação de cada braço, em 100M, com 64 partidas de seeds fixas. Ao lado, o r4 e os dois
braços da b13 sem KL, da entrada de 19/11. Contra a IA / contra o r4.

| | r4 | `controle_kl` | `passe_kl` | `passe_espaco_kl` | b13 `passe` | b13 `passe_espaco` |
|---|---|---|---|---|---|---|
| enxame | 18/18% | 21/21% | 19/21% | 16/17% | 35/42% | 14/17% |
| passes curtos certos por partida | 0,77/1,42 | 0,91/1,22 | 0,81/1,84 | 0,86/2,38 | 0,72/1,95 | 0,59/1,47 |
| bolas longas por partida | 4,8/6,6 | 5,7/6,6 | 5,8/5,0 | 5,8/6,0 | 5,0/3,1 | 5,5/3,8 |

- **Com a âncora, o passe não custa nada no portão.** O `passe_kl` vence o r4 por +0,20, e o controle por +0,19. Os
  dois passam, mas por pouco, e ficam longe do b11, que vence o r4 por +1,05. É o ganho de sempre de 100M com KL a
  partir do r4, e não um efeito do passe. Pela primeira vez desde a b12, um termo novo não piora o time.
- **O passe aparece contra as redes, não contra a IA.** Contra o r4, o `passe_kl` faz 1,84 passes curtos certos por
  partida, 0,62 a mais que o controle, e chuta 1,6 bola longa a menos. O `passe_espaco_kl` faz 2,38, quase o dobro do
  controle. Contra a IA os três ficam entre 0,81 e 0,91. O enxame fica no nível do r4, entre 16% e 21%, enquanto o
  `passe` da b13, sem KL, ia a 42% contra o r4. São médias de uma seed, e quem confere se é o estilo procurado são os
  vídeos.
- **O espaço volta a custar.** O `passe_espaco_kl` é o que mais passa e o menos amontoado, mas perde 0,34 gol por
  partida contra os 9 GRF MARL, e não vence o r4. Na b13, sem KL, também foi o braço espalhado que mais perdeu do r4.

**Decisão.** Nenhum braço chega perto do b11, então o `my_team` não muda. O `passe_kl` é o primeiro termo de recompensa
que muda o estilo sem custo medido, e por isso vale testar o passe no b11. As exportações do lab, em `teams/b14_controle_kl` e
`teams/b14_passe_kl`, reproduzem o probe 800/800. Os runs, sem checkpoints, estão no Mac em `runs/b14_passe_ancora/`.

## 2026-11-21 — O b11 s1 vence o `r5_longo` e o `r6_continua` no confronto direto; o `r7` continua o b11 com lr baixa

**Os confrontos.** Pedido do Daniel, na conta dele, no começo do job 2026. São 256 partidas cada, com os lados trocados,
pelo `treino.avaliacao --confronto`. O b11 s1 é o `relatorio/dados/b11_longo/campeao_b11_gamma997_s1.pt`, com o mesmo
md5 do `final.pt` do Fred. Os resultados estão em `runs/confrontos/` no lab.

| b11 s1 contra | saldo por partida, IC 95% | V | E | D |
|---|---|---|---|---|
| `r5_longo` | +0,45 [+0,27, +0,63] | 118 | 67 | 71 |
| `r6_continua` | +0,41 [+0,23, +0,58] | 123 | 63 | 70 |

- **O γ = 0,997 conta.** O b11 s1 e o `r5_longo` têm a mesma seed, o mesmo lote, o mesmo pool e o mesmo KL, e só o γ
  muda, 0,997 contra 0,993. O b11 vence com o IC acima de zero. É 1 seed de cada lado, e a seed 2 do b11, que também
  passa no portão contra o r4, não jogou contra o `r5_longo`.
- **Mais 1,5B com γ = 0,993 não alcança o b11.** O `r6_continua`, com 3B a partir do r4, também perde dele.

**O `r7_b11`.** O `r6_continua` recomeçou a lr em 3e-4, dez vezes a do fim do `r5_longo`, e ficou abaixo do ponto de
partida até 1,15B. O `r7` continua o b11 s1 com a receita dele, KL 0,02 e γ = 0,997, por mais 1,5B, com a lr baixa. São
dois braços que só diferem na lr:

| braço | lr | job | PC |
|---|---|---|---|
| `r7_lr3e5` | 3e-5 fixa, a do fim do b11 | 2026 | b5 |
| `r7_lr1e4` | de 1e-4 a 3e-5 | 2027 | d4 |

No pool entram o b11 s1 em dobro, a seed 2 do b11, copiada da conta do Fred com o mesmo md5, o `r5_longo`, o
`r6_continua`, o r4 e o resto do pool do b11. O yml fica fora do git, em `~/fila/r7_b11.yml` no lab. O portão é contra o
`my_team` do clone do lab, já o b11 s1. Os dois jobs subiram às 16h30 de 21/11 e o treino começou a ~21 mil passos/s,
com entropia de 1,92 a 1,98. Pelo ritmo do `r6_continua`, terminam por volta das 17h de 22/11. Os dois fechamentos
usam `flock`, para não rodarem juntos.

**O que decide.** Se um braço passar no portão contra o b11 s1, vira candidato a `my_team`. Se nenhum passar, o treino
longo com âncora chegou ao teto também com γ = 0,997.

## 2026-11-22 — O `r7_lr1e4` passa no portão contra o b11 s1 por pouco; o `r7_lr3e5` empata

**O que rodou.** Os dois braços do `r7_b11`, na conta do Daniel, terminaram em 22/11: o `r7_lr3e5` no job 2026, PC b5,
às 15h44, e o `r7_lr1e4` no job 2027, PC d4, às 16h26, depois de ~23 h cada, com o fechamento. O treino do `r7_lr3e5`
levou 1.176 min. Os fechamentos estão em `runs/fechamento/20261122_1509/LEIA.md` e `20261122_1544/LEIA.md`, na conta do
Daniel. O campeão é o `my_team` do clone do lab, o b11 s1.

**O portão.** Saldo por partida; a diferença é o candidato menos o b11 s1, com IC 95%. O confronto direto tem 256
partidas.

| contra | b11 s1 | `r7_lr3e5` | diferença | `r7_lr1e4` | diferença |
|---|---|---|---|---|---|
| confronto direto | — | +0,05 [−0,15, +0,26] | | +0,21 [+0,03, +0,39] | |
| 9 GRF MARL | +2,57 | +2,85 | +0,28 [+0,11, +0,46] | +2,82 | +0,25 [+0,07, +0,43] |
| Omega | +2,48 | +2,45 | −0,03 [−0,53, +0,47] | +2,67 | +0,20 [−0,32, +0,71] |
| template | +12,90 | +12,79 | −0,11 [−0,96, +0,74] | +12,99 | +0,09 [−0,79, +0,98] |
| reservados | +10,11 | +9,86 | −0,24 [−0,68, +0,20] | +10,20 | +0,09 [−0,37, +0,55] |
| reservados de estilo | +2,64 | +2,74 | +0,10 [−0,11, +0,31] | +2,89 | +0,25 [+0,04, +0,46] |
| ações iguais às do PassingMain_v2 | 40% | 40% | | 40% | |

- O `r7_lr3e5` não passa: empata com o b11 s1 no confronto direto.
- O `r7_lr1e4` passa e foi exportado em `teams/r7_lr1e4`, com o `agent.py` reproduzindo 800 de 800 ações. Nas checagens
  do começo, não tem alerta: o maior trecho parado é 9,1 s, contra 8,5 s do b11 s1, e contra a IA 1,0 faz +0,61, contra
  +1,06 do b11 s1.
- **A margem é pequena.** O IC do confronto começa em +0,03, e o portão testou dois candidatos. Na curva do treino, com 64
  partidas por ponto, o `r7_lr1e4` ficou em média 0,00 contra o b11 s1 nos 29 pontos, e o +0,67 do último ponto vem
  depois de +0,08. O `r7_lr3e5` ficou em média +0,17.

**Antes de trocar o `my_team`.** Duas confirmações:
1. Outro confronto do `r7_lr1e4` contra o b11 s1, com 512 partidas e a seed 777 no lugar da 4321 do fechamento. Entra
   como a 1ª linha da fila do `r8` (entrada abaixo), em `runs/confrontos/r7_lr1e4_x_b11s1_seed777.json`.
2. A seed 2 de treino do `r7_lr1e4`, que o Fred roda como controle da b15, o `b15_controle_lr1e4_s2`.

O `my_team` continua o b11 s1 até as duas saírem.

## 2026-11-22 — `b15_passe_b11`: o passe a partir do b11, ao lado do `r7_b11` do Daniel

**Por quê.** Pedido do Fred, depois da b14. Do r4 e com KL 0,02, o `r_passe` empatou com o controle no portão e fez 1,84
passes curtos certos por partida contra o r4, contra 1,22 do controle, sem amontoar o time. A pergunta agora é se o mesmo
termo, a partir do `my_team`, o b11 s1, traz o passe sem perder do b11.

**O controle já roda na conta do Daniel.** Desde 21/11, os jobs 2026 e 2027 dele rodam o `r7_b11`, dois braços de 1,5B a
partir do b11 s1 com a receita do b11, KL 0,02 e γ = 0,997, e um pool com os mais fortes, o b11 s1 em dobro, a seed 2, o
`r5_longo`, o r6 e o resto do pool do b11. Os braços diferem só na lr. O `r7_lr3e5` fica com a lr do fim do b11, 3e-5
fixa, e o `r7_lr1e4` começa em 1e-4 e cai a 3e-5, porque o r6, que recomeçou em 3e-4, caiu no começo. Às 1h30 de 22/11,
com ~580M passos, o `r7_lr3e5` ficava entre −0,16 e +0,64 contra o b11 nas avaliações de 64 partidas, e o `r7_lr1e4`
entre −0,62 e +0,23. Nenhum dos dois se afasta do b11.

**Os braços.** Os dois do `r7_b11`, com o `r_passe` e o `r_passe_errado` de 0,05, como na b14, e nada mais diferente:
mesma seed, mesma lr, mesmo pool e avaliação a cada 200 updates, nos mesmos passos. Assim o efeito do passe se lê em cada
avaliação, contra o braço do Daniel com a mesma lr. O `r_espaco` ficou de fora, porque na b14 ele piorou o time contra os
9 GRF MARL. Tudo em `baterias/b15_passe_b11.yml`.

| braço | lr | controle, na conta do Daniel |
|---|---|---|
| `b15_passe_lr3e5` | 3e-5 fixa | `r7_lr3e5` |
| `b15_passe_lr1e4` | 1e-4 caindo a 3e-5 | `r7_lr1e4` |

- **Os pesos do `r5_longo` e do r6** são cópias do `final.pt` da conta do Daniel, abertas com `weights_only=True`, em
  `runs/b9_livre_r5_longo/` e `runs/b9_livre_r6_continua/` do clone do lab e do Mac. Foram copiados sem o
  `resumo.json`, para o fechamento não os tratar como candidatos.
- **Conferido no Mac.** O `--dry-run` monta os 2 comandos com a lr e os termos certos. A miniatura do `b15_passe_lr1e4`
  na CPU, com `device=cpu wandb=false`, 64 partidas por lote, 16 mil passos e 4 partidas por avaliação, terminou em
  2 min, sem erro. A pasta da miniatura foi apagada.

**No lab.** As duas vagas da conta, desde 1h39 de 22/11, com o clone em `ca9a17f`, então o campeão do portão é o b11 s1.
O job 2029, no b4, roda o `b15_passe_lr3e5` pela `~/fila/fila5.txt`. O job 2030, no c2, roda o `b15_passe_lr1e4` pela
`~/fila/fila6.txt`, espera o 2029 acabar e roda o fechamento dos dois. O yml não foi commitado, então as filas usam uma cópia
em `~/fila/b15_passe_b11.yml`. Pelo ritmo do Daniel, ~580M em 9 h com as avaliações, os treinos terminam por volta da
1h30 de 23/11, e o fechamento umas 2 h depois. Para passar no portão, um braço precisa vencer o b11. O que a b15 responde
de fato é se o passe aparece sem perder do b11, comparado ao `r7_b11` nos mesmos passos.

**Os treinos, 23/11.** Os dois braços levaram ~22h50 com as avaliações, 1371 e 1363 min, e terminaram às 0h37 e às
0h29 de 23/11. O Daniel tem o portão dos dois controles contra o b11, nos fechamentos de 22/11 às 15h09 e às 15h44 da
conta dele.

**O fechamento da fila6 não esperou o job 2029.** O `while squeue -h -j 2029` saiu na primeira volta, às 0h30, com o 2029
ainda rodando, e o fechamento avaliou só o `b15_passe_lr1e4`. O `b15_passe_lr3e5` terminou 8 min depois, sem portão. O
`squeue` existe nos PCs, mas dentro do job não devolveu o 2029, e o `2>/dev/null` escondeu o motivo. Fica a regra de
esperar outro job por um arquivo que ele cria no fim, e não pelo `squeue`. O fechamento do lr3e5 roda no job 2045, no
b5, desde 1h52 de 23/11, pela `~/fila/fila7.txt`.

**Portão do `b15_passe_lr1e4`, 23/11 às 0h30,** contra o b11 s1, em `runs/fechamento/20261123_0030/LEIA.md`, no lab e no
Mac, ao lado do controle do Daniel. Saldo por partida, com o IC 95% no confronto direto, de 256 partidas.

| contra | b11 | `r7_lr3e5` | `r7_lr1e4` | `b15_passe_lr1e4` |
|---|---|---|---|---|
| confronto direto | — | +0,05 [−0,15, +0,26] | +0,21 [+0,03, +0,39] | +0,20 [−0,01, +0,41] |
| 9 GRF MARL | +2,57 | +2,85 | +2,82 | +2,76 |
| Omega | +2,48 | +2,45 | +2,67 | +2,74 |
| template | +12,90 | +12,79 | +12,99 | +13,08 |
| reservados | +10,11 | +9,86 | +10,20 | +10,15 |
| reservados de estilo | +2,64 | +2,74 | +2,89 | +2,88 |
| ações iguais às do PassingMain_v2 | 40% | 40% | 40% | 41% |
| portão | | não passa | passa | não passa, por 0,01 no IC |

O comportamento vem da média das 10 avaliações do treino a partir de 1B passos, 64 partidas cada, nos mesmos passos dos
dois lados. Contra o b11 / contra a IA.

| | `r7_lr3e5` | `b15_passe_lr3e5` | `r7_lr1e4` | `b15_passe_lr1e4` |
|---|---|---|---|---|
| saldo | +0,17 / +5,61 | +0,15 / +5,47 | +0,15 / +5,27 | +0,24 / +5,55 |
| passes curtos certos por partida | 1,63 / 0,97 | 3,48 / 1,33 | 2,06 / 1,02 | 3,92 / 1,52 |
| bolas longas por partida | 9,2 / 7,7 | 7,6 / 7,3 | 8,7 / 7,0 | 7,2 / 7,2 |
| enxame | 17% / 20% | 16% / 20% | 17% / 21% | 17% / 21% |

- **O passe dobra os passes curtos sem custo medido.** Contra o b11, os dois braços com o passe fazem 3,5 e 3,9 passes
  curtos certos por partida, e os controles 1,6 e 2,1. Contra o Omega, 2,7 e 3,2, contra 1,2 dos dois controles. As
  bolas longas caem de ~9 para ~7,5, e o enxame não muda. O saldo fica igual ao do controle, contra o b11 e contra a IA,
  em todas as avaliações do treino.
- **No portão, o `b15_passe_lr1e4` empata com o controle dele.** +0,20 contra +0,21 no confronto com o b11, e o IC dele
  toca o zero por 0,01. Os dois melhoram contra os 9 GRF MARL e os reservados de estilo pelo mesmo tanto. É o mesmo time
  em força, com o dobro de passes curtos. São médias de uma seed, e quem confere o estilo são os vídeos.

**Falta.** O portão do `b15_passe_lr3e5`, no job 2045. Depois, a decisão do Fred sobre o `my_team`. O `r7_lr1e4` passou
no portão por pouco, e o `b15_passe_lr1e4` empata com ele trocando mais passes.

**A seed 2, 23/11 de madrugada.** Pedido do Fred, para usar as duas vagas. Dois braços novos no
`baterias/b15_passe_b11.yml`, os dois do b11 s1 por 1,5B com a lr de 1e-4 caindo a 3e-5 e seed 2. O
`b15_passe_lr1e4_s2` tem o passe, e o `b15_controle_lr1e4_s2` é o `r7_lr1e4` do Daniel com seed 2, sem o passe. A
pergunta é se a seed 1 se repete, com o passe dobrando os passes curtos sem custo e o controle passando no portão contra
o b11.

- **Job 2046, no c2, desde 1h56,** pela `~/fila/fila8.txt`. Treina o `b15_passe_lr1e4_s2` e, no fim, cria a marca
  `~/fila/b15_s2_passe.feito`.
- **Job 2047, no c4, desde 1h59,** pela `~/fila/fila7.txt`. Roda o fechamento do `b15_passe_lr3e5` e o confronto direto
  entre o `b15_passe_lr1e4` e o `r7_lr1e4`, em 256 partidas. Depois treina o `b15_controle_lr1e4_s2`, espera a marca e
  roda o fechamento da seed 2. Os fechamentos ficam todos neste job, para nunca rodarem dois ao mesmo tempo.
- **O primeiro envio da fila7, o job 2045,** ficou 5 min no b5 sem que o log aparecesse na máquina de acesso, e foi
  cancelado antes de rodar qualquer coisa. O 2047 mostrou que era atraso. O log nasce no PC, e a máquina de acesso só o
  enxerga 1 ou 2 min depois. Nos PCs, o `~/dados` agora é um disco local, sincronizado por rsync, e o resto da pasta
  pessoal segue na rede.
- Pelo ritmo da seed 1, os treinos terminam por volta da 1h de 24/11, e o fechamento umas 2 h depois. As avaliações do
  treino, a cada ~52M passos, já mostram o efeito do passe nos primeiros 150M.

**Os resultados, 24/11.** Os horários são do Brasil. Os logs do job usam o horário do lab, 3 h à frente.
- O portão do `b15_passe_lr3e5` rodou em 23/11, das 2h05 às 2h47, e o confronto direto em seguida, em 1 min.
- O `b15_passe_lr1e4_s2` terminou às 0h48 de 24/11, em 22,8 h.
- O `b15_controle_lr1e4_s2` terminou às 0h56 de 24/11, em 22,1 h.
- O portão da seed 2 rodou das 0h56 às 1h57.

Os portões estão em `runs/fechamento/20261123_0205` e `20261124_0056`, e as cópias dos runs, sem os checkpoints, em
`runs/b15_passe_b11/`. Abaixo, todos os braços que continuam o b11 s1 por 1,5B.

| run | lr | passe | seed | × b11, confronto | × 9 GRF MARL | × Omega | portão |
|---|---|---|---|---|---|---|---|
| b11 s1, o campeão | | | | — | +2,57 | +2,48 | |
| `r7_lr3e5`, do Daniel | 3e-5 | não | 1 | +0,05 [−0,15, +0,26] | +2,85 | +2,45 | não passa |
| `b15_passe_lr3e5` | 3e-5 | sim | 1 | +0,26 [+0,05, +0,47] | +2,82 | +2,51 | passa |
| `r7_lr1e4`, do Daniel | 1e-4 | não | 1 | +0,21 [+0,03, +0,39] | +2,82 | +2,67 | passa |
| `b15_controle_lr1e4_s2` | 1e-4 | não | 2 | +0,27 [+0,07, +0,46] | +2,74 | +2,85 | passa |
| `b15_passe_lr1e4` | 1e-4 | sim | 1 | +0,20 [−0,01, +0,41] | +2,76 | +2,74 | não passa, por 0,01 |
| `b15_passe_lr1e4_s2` | 1e-4 | sim | 2 | +0,16 [−0,05, +0,37] | +2,86 | +2,72 | não passa |

O comportamento da seed 2 é a média das 10 avaliações do treino a partir de 1B passos, contra o b11 / contra a IA.

| | `b15_controle_lr1e4_s2` | `b15_passe_lr1e4_s2` |
|---|---|---|
| saldo | +0,23 / +5,47 | +0,12 / +5,43 |
| passes curtos certos por partida | 1,83 / 0,96 | 4,18 / 1,48 |
| bolas longas por partida | 8,9 / 7,5 | 7,0 / 7,0 |
| enxame | 17% / 21% | 16% / 21% |

- **O passe se repete na seed 2.** Contra o b11, o braço com o passe faz 4,2 passes curtos certos por partida, contra 1,8
  do controle. Contra o Omega, faz 3,6, contra 1,1. As bolas longas caem de 8,9 para 7,0, e o enxame não muda.
- **O custo do passe no confronto com o b11 fica dentro do ruído.** Nas duas seeds com a lr de 1e-4, o passe fez +0,20 e
  +0,16, e o controle +0,21 e +0,27. A diferença média é de 0,06 gol por partida, e cada IC tem ±0,2. Contra os 9 GRF
  MARL e o Omega, os dois empatam.
- **A receita do `r7_lr1e4` passa nas duas seeds, por +0,21 e +0,27.** Continuar o b11 por 1,5B rende de +0,2 a +0,3
  sobre ele, com ou sem o passe. Com a lr de 3e-5 fixa, deu o contrário: o passe passou e o controle não. Como cada
  braço tem uma seed só, essa diferença também cabe no ruído.
- **No confronto direto em 256 partidas, o `b15_passe_lr1e4` e o `r7_lr1e4` empatam.** O saldo foi de
  −0,11 [−0,32, +0,10], com 88 vitórias, 60 empates e 108 derrotas.
- **Contra os 9 GRF MARL, cinco dos seis braços ganham do b11 com significância,** de +0,20 a +0,29. Só o
  `b15_controle_lr1e4_s2` fica no limite, com +0,17 [−0,01, +0,35]. O ganho vem de continuar o treino, e não do passe.

**Falta.** A decisão do Fred sobre o `my_team`. Três passam no portão contra o b11 e empatam dentro do ruído:
- o `r7_lr1e4`, do Daniel;
- o `b15_controle_lr1e4_s2`, o maior saldo contra o b11 e contra o Omega;
- o `b15_passe_lr3e5`, com os passes curtos.

**O torneio entre os três e o b11, 24/11.** Pedido do Fred, para desempatar. Roda no job 2114, no d2, desde as 15h24,
pela `~/fila/fila9.txt`, e grava em `runs/torneio_cuju/2411_final`. As partidas do cuju são determinísticas por seed: o
b11 repetiu os saldos nas 136 tarefas que os três portões tinham em comum, inclusive no portão da conta do Daniel. Por
isso as tarefas dos portões, nas seeds 4242 a 4245, entraram copiadas, e o torneio só joga o que falta. Com 4 seeds, o
confronto direto tem 256 partidas e IC de ±0,2, largo demais para candidatos que diferem por 0,1. O torneio leva o
confronto direto e o Omega a 32 seeds, com 2.048 partidas por par e 1.024 contra o Omega. Para isso, o
`torneio_cuju.py` ganhou a opção `--so-contra`, que gera só as tarefas contra os adversários pedidos. Os outros
adversários ficam com as 4 seeds dos portões. São 292 tarefas, que levaram 78 min em 6 processos, das 15h35 às 16h54.
A cópia está em `runs/torneio_cuju/2411_final`.

| linha × coluna | × b11 | × `r7_lr1e4` | × `b15_controle_lr1e4_s2` | × `b15_passe_lr3e5` | × Omega |
|---|---|---|---|---|---|
| b11 | — | −0,32 | −0,24 | −0,22 | +2,25 |
| `r7_lr1e4` | +0,32 [+0,26, +0,39] | — | +0,11 [+0,04, +0,18] | +0,18 [+0,11, +0,25] | +2,75 |
| `b15_controle_lr1e4_s2` | +0,24 [+0,17, +0,31] | −0,11 | — | +0,11 [+0,04, +0,18] | +2,66 |
| `b15_passe_lr3e5` | +0,22 [+0,15, +0,29] | −0,18 | −0,11 | — | +2,71 |

- **O `r7_lr1e4` vence os outros três, com o IC acima de zero em cada par.** A ordem é transitiva: `r7_lr1e4`, depois o
  `b15_controle_lr1e4_s2`, depois o `b15_passe_lr3e5` e por último o b11. Contra o Omega, os três ficam entre +2,66 e
  +2,75, todos acima do b11, que faz +2,25 em 1.024 partidas.
- **A confirmação que o Daniel pediu para o `r7_lr1e4` também saiu.** O confronto dele com a seed 777, em 512 partidas,
  deu +0,26 [+0,13, +0,39] contra o b11. A seed 2 da mesma receita, o `b15_controle_lr1e4_s2`, é a segunda do torneio.
- **O `b15_passe_lr3e5` é o último dos três.** Ele também difere na lr, então o torneio não separa o custo do passe do
  custo da lr.

## 2026-11-23 — `r8_jogada`: o gol de jogada coletiva por cima do passe da b15

**Por quê.** Pedido do Daniel: mais drible, mais passe e mais jogada coordenada, sem perder o placar. O passe já está na
b15 do Fred, que põe o `r_passe` e o `r_passe_errado` da b13, de 0,05 cada, nos dois braços do `r7`. Nos fechamentos do
Fred de 23/11, à 0h30 e às 2h05, o `b15_passe_lr3e5` passa contra o b11 s1 por +0,26 [+0,05, +0,47], e o
`b15_passe_lr1e4` fica em +0,20 [−0,01, +0,41]. Os controles sem o passe são os `r7`, com +0,05 e +0,21.

**A medida antes de escolher.** Para saber o que falta, o b11 s1, os dois `r7` e o `b15_passe_lr3e5` jogaram 64 partidas
contra a IA 0,05 e 64 contra o b11 s1, determinísticos e com o anticongelamento do `agent.py`. As duas medidas novas
estão no `treino/avaliacao.py`, descritas abaixo. O saldo contra a IA bate com as checagens do começo dos fechamentos
(+5,38, +4,91 e +5,75).

| contra a IA / contra o b11 s1 | b11 s1 | `r7_lr3e5` | `r7_lr1e4` | `b15_passe_lr3e5` |
|---|---|---|---|---|
| saldo por partida | +5,38 / −0,22 | +6,05 / +0,05 | +4,91 / +0,66 | +5,75 / +0,05 |
| passes curtos por partida | 1,00 / 2,00 | 0,67 / 1,38 | 0,98 / 1,98 | 1,27 / 3,39 |
| bolas longas por partida | 7,1 / 8,4 | 8,1 / 9,3 | 7,1 / 9,0 | 7,6 / 7,1 |
| dribles por partida | 7,5 / 7,8 | 6,8 / 8,0 | 6,8 / 8,8 | 7,0 / 7,8 |
| gols com passe na posse | 12% / 32% | 12% / 33% | 10% / 37% | 12% / 31% |

- **O drible já é o jogo do time.** São 7 a 9 adversários deixados para trás por partida, em todos os quatro. Pagar o
  drible reforçaria a condução individual, o oposto da jogada coordenada. O termo fica no código, mas não entra no treino.
- **O gol de jogada é o que falta.** Contra a IA, só 10 a 12% dos gols saem de uma posse com passe completo; o resto é
  condução e chute. O passe da b15 dobra os passes curtos contra o b11, de 1,38 no `r7_lr3e5` para 3,39, sem mudar essa
  fração (33% e 31%). Passar mais não virou gol de jogada. Contra o b11 s1 são ~1 gol por partida, ~64 gols por time, então
  a fração lá tem uns ±6 pontos de ruído.

**O que entrou no código.**
- `treino/avaliacao.py`:
  - a classe `Drible`. Uma condução é a bola nos pés do mesmo jogador de linha nosso, com a bola em jogo; a bola sem dono
    entre dois toques não a interrompe. Um adversário que esteve à frente do condutor, a até 5 m no comprimento e 3 m na
    largura, e passa a ficar mais de 1 m atrás dele, com a bola ainda no mesmo pé, é um drible. Os limites foram
    escolhidos arbitrariamente;
  - `dribles`, por partida;
  - `gols_com_passe`, a fração dos nossos gols em que a posse teve pelo menos um passe completo, a bola chutada por um de
    linha nosso até 1 s depois do pedido que chega a outro de linha nosso, a qualquer distância. Os dois entram também nas
    avaliações do treino contra cada rede.
- `treino/ambiente.py`:
  - `drible`, que paga cada adversário driblado, com a mesma classe, no máximo 2 por posse;
  - `gol_jogada`, que soma `w` ao gol marcado numa posse com passe completo.
- No `ppo.py`, as chaves são `r_drible` e `r_gol_jogada`, com padrão 0, e nenhum run anterior muda.
- `treino/testes.py`, teste 7: os dois termos do ambiente batem com uma contagem à parte em numpy, partida a partida, em
  3.000 passos e 16 partidas contra estátuas, com o nosso time jogando como o template e 10% de ações aleatórias. Foram 62
  passos com drible pago e 3 com gol de jogada.

**O peso.** O `gol_jogada` só paga com gol, então não há como ganhar recompensa sem marcar. O gol vale 1, e com o bônus
`w` um passe antes do chute compensa sempre que a chance de marcar cai menos que w/(1+w): 17% com 0,2 e 33% com 0,5. Os
dois valores foram escolhidos arbitrariamente, para ver a resposta à dose.

**Os braços.** A receita do `b15_passe_lr3e5`, copiada do yml do Fred: o b11 s1 como init, KL 0,02 para o
PassingMain_v2, γ = 0,997, lr de 3e-5 fixa, `r_passe` e `r_passe_errado` de 0,05, o mesmo pool, 1,5B passos e seed 1. Só
o `r_gol_jogada` muda. O yml fica fora do git, em `~/fila/r8_jogada.yml` no lab.

| braço | `r_gol_jogada` | controle com a mesma seed e a mesma lr |
|---|---|---|
| `r8_jogada02` | 0,2 | `b15_passe_lr3e5` (só o passe) e `r7_lr3e5` (nada) |
| `r8_jogada05` | 0,5 | idem |

**O que decide.** O braço precisa passar no portão contra o b11 s1 e subir a fração de gols com passe acima dos 12% contra
a IA e dos ~32% contra o b11 s1, que é o que o `b15_passe_lr3e5` não fez. Se subir a fração e perder do b11, o gol de
jogada custa placar com essa receita.

## 2026-11-24 — O `r7_lr1e4` confirma contra o b11 s1 com outra seed; o `r8_jogada02` e o `r9_gamma999` começam

**A confirmação do `r7_lr1e4`.** A 1ª linha da fila do job 2073, na conta do Daniel, repetiu o confronto do `r7_lr1e4`
contra o b11 s1 com 512 partidas e a seed 777, no lugar das 256 partidas e da seed 4321 do fechamento de 22/11. O
resultado está em `relatorio/dados/r7_b11/confronto_r7_lr1e4_x_b11s1_seed777.json`.

| `r7_lr1e4` contra o b11 s1 | partidas | saldo por partida, IC 95% | V | E | D |
|---|---|---|---|---|---|
| fechamento de 22/11, seed 4321 | 256 | +0,21 [+0,03, +0,39] | | | |
| confirmação, seed 777 | 512 | +0,26 [+0,13, +0,39] | 225 | 144 | 143 |

A seed 2 de treino da mesma receita, que o Fred rodou como `b15_controle_lr1e4_s2`, também passa contra o b11 s1, por
+0,27 [+0,07, +0,46], no fechamento dele de 24/11. Com as duas, a receita do `r7_lr1e4` vence o b11 s1 em duas seeds de
treino.

**Os dois treinos.** Os jobs 2073, PC b5, e 2075, PC c2, subiram na manhã de 24/11, a ~21,3 mil passos/s. O 2074, com o
`r8_jogada05`, foi cancelado ainda nos testes da placa para dar a vaga ao `r9_gamma999`, porque o lab permite 2 jobs por
conta. O `r8_jogada05` não rodou.

| job | PC | run | o que muda | W&B |
|---|---|---|---|---|
| 2073 | b5 | `r8_jogada02` | a receita do `b15_passe_lr3e5` com `r_gol_jogada` de 0,2 (entrada de 23/11) | `emkq9ktd` |
| 2075 | c2 | `r9_gamma999` | o `b11_longo_gamma997` seed 1 com γ = 0,999 | `dz7y21rs` |

**Por que o `r9_gamma999`.** As continuações do b11 renderam de +0,05 a +0,26 contra ele. A única mudança que já deu um
salto medido foi o γ: o b11, com 0,997, vence o `r5_longo`, com 0,993, por +0,45 [+0,27, +0,63], e os dois só diferem
nisso (entrada de 21/11). O γ = 0,999 nunca tinha rodado. O `r9_gamma999` é o yml do `b11_longo_gamma997`, run da seed
1, com `gamma: 0.999` e nada mais diferente: parte do r4, KL 0,02, 1,5B passos, o mesmo pool e o mesmo lote. O b11 s1
entra no `avaliar_contra` só para a curva. Se vencer o b11 s1 no portão com margem clara, vira candidato a `my_team`; se
empatar ou perder, 0,997 é o ponto bom de γ com essa receita.

## 2026-11-25 — O `r8_jogada02` passa no portão e empata com o `r7_lr1e4`; o γ = 0,999 não passa

**O que rodou.** Os jobs 2073 e 2075, da entrada de 24/11, terminaram na manhã de 25/11, com o fechamento. Os ymls estão
agora no git, em `baterias/r7_b11.yml`, `baterias/r8_jogada.yml` e `baterias/r9_gamma999.yml`. Os fechamentos e os
`final.pt` dos dois melhores estão em `relatorio/dados/r7_b11/`, `r8_jogada/` e `r9_gamma999/`.

| run | treino | avaliação | passos/s | W&B | fechamento |
|---|---|---|---|---|---|
| `r8_jogada02` | 1.179 min | 167 min | 21.208 | `emkq9ktd` | `relatorio/dados/r8_jogada/fechamento_2511.md` |
| `r9_gamma999` | 1.189 min | 154 min | 21.035 | `dz7y21rs` | `relatorio/dados/r9_gamma999/fechamento_2511.md` |

**O portão contra o b11 s1.** Saldo por partida; a diferença é o candidato menos o b11 s1, com IC 95%. O confronto direto
tem 256 partidas.

| contra | b11 s1 | `r8_jogada02` | diferença | `r9_gamma999` | diferença |
|---|---|---|---|---|---|
| confronto direto | — | +0,25 [+0,02, +0,47] | | −0,25 [−0,45, −0,05] | |
| 9 GRF MARL | +2,57 | +3,07 | +0,51 [+0,33, +0,69] | +2,47 | −0,10 [−0,27, +0,08] |
| Omega | +2,48 | +2,90 | +0,42 [−0,08, +0,92] | +2,08 | −0,40 [−0,87, +0,08] |
| template | +12,90 | +13,42 | +0,52 [−0,41, +1,45] | +12,23 | −0,67 [−1,55, +0,21] |
| reservados | +10,11 | +10,38 | +0,28 [−0,17, +0,73] | +9,72 | −0,39 [−0,84, +0,07] |
| reservados de estilo | +2,64 | +3,04 | +0,40 [+0,19, +0,61] | +2,52 | −0,12 [−0,33, +0,09] |
| ações iguais às do PassingMain_v2 | 40% | 40% | | 40% | |

- O `r8_jogada02` passa e foi exportado em `teams/r8_jogada02`, com o `agent.py` reproduzindo 800 de 800 ações. Nas
  checagens do começo, não tem alerta: o maior trecho parado é 11,5 s, contra 8,5 s do b11 s1, e contra a IA 1,0 faz
  +0,97, contra +1,06 do b11 s1.
- **O γ = 0,999 não passa.** O `r9_gamma999` só difere do b11 s1 no γ e perde dele por −0,25. Na curva do
  treino, com 64 partidas por ponto, ele sai de −1,22 contra o b11 s1 em 52M passos e chega a −0,30 em 1,5B, sem
  alcançá-lo. Com essa receita e 1 seed de cada, o γ medido melhor é 0,997: 0,993 perde por −0,45 e 0,999 por −0,25.

**O torneio do Fred, 24–25/11.** O Fred pôs os quatro candidatos que passaram contra o b11 s1 num torneio no cuju, na
conta dele: 32 seeds, 2.048 partidas por par no confronto direto entre candidatos. As tabelas estão em
`relatorio/dados/torneio_cuju/resumo_2411.md` e `tabela_2411.csv`.

| candidato | × b11 s1 | × `r7_lr1e4` | × `r8_jogada02` | média × 9 GRF MARL | × Omega |
|---|---|---|---|---|---|
| `r8_jogada02` | +0,30 [+0,22, +0,37] | +0,06 [−0,01, +0,13] | — | +3,07 [+2,94, +3,20] | +2,66 [+2,54, +2,79] |
| `r7_lr1e4` | +0,32 [+0,26, +0,39] | — | −0,06 [−0,13, +0,01] | +2,82 [+2,69, +2,94] | +2,75 [+2,63, +2,87] |
| `b15_controle_lr1e4_s2` | +0,24 [+0,17, +0,31] | −0,11 [−0,18, −0,04] | −0,11 [−0,19, −0,04] | +2,74 [+2,60, +2,87] | +2,66 [+2,54, +2,77] |
| `b15_passe_lr3e5` | +0,22 [+0,15, +0,29] | −0,18 [−0,25, −0,11] | −0,27 [−0,34, −0,20] | +2,82 [+2,70, +2,95] | +2,71 [+2,59, +2,84] |

- O `r8_jogada02` e o `r7_lr1e4` empatam: 762V 556E 730D em 2.048 partidas, IC cruzando o zero. Os dois vencem os dois
  times da b15.
- O `r8_jogada02` só difere do `b15_passe_lr3e5` no `r_gol_jogada` e vence ele por +0,27 [+0,20, +0,34]. Duas seeds da
  mesma receita, o `r7_lr1e4` e o `b15_controle_lr1e4_s2`, ficam a −0,11 uma da outra. Então o efeito do
  `r_gol_jogada` sobre o placar é maior que a distância entre duas seeds, mas é 1 seed de cada lado.

**Os confrontos com a seed 777.** Job 2207, na conta do Daniel, 12 min com os testes da placa: 512 partidas cada, com os
lados trocados, a mesma seed da confirmação do `r7_lr1e4` em 24/11. Os resultados estão em
`relatorio/dados/r8_jogada/confronto_*_seed777.json`.

| `r8_jogada02` contra | saldo por partida, IC 95% | V | E | D |
|---|---|---|---|---|
| `r7_lr1e4` | +0,02 [−0,12, +0,16] | 190 | 133 | 189 |
| b11 s1 | +0,45 [+0,31, +0,60] | 240 | 137 | 135 |

O empate com o `r7_lr1e4` se repete. Contra o b11 s1, com as mesmas partidas, o `r8_jogada02` faz +0,45 e o `r7_lr1e4`
fez +0,26 [+0,13, +0,39]; os intervalos se cruzam.

**O jogo, medido.** O mesmo protocolo de 23/11: 64 partidas contra a IA 0,05 e 64 contra o b11 s1, determinísticos e com
o anticongelamento do `agent.py`. O b11 s1, o `r7_lr1e4` e o `b15_passe_lr3e5` repetiram os números de 23/11 exatamente,
então a medida é reproduzível. Os números completos estão em `relatorio/dados/r8_jogada/jogada_medida.json`.

| contra a IA / contra o b11 s1 | b11 s1 | `r7_lr1e4` | `b15_passe_lr3e5` | `r8_jogada02` |
|---|---|---|---|---|
| saldo por partida | +5,38 / −0,22 | +4,91 / +0,66 | +5,75 / +0,05 | +5,44 / +0,31 |
| passes curtos por partida | 1,00 / 2,00 | 0,98 / 1,98 | 1,27 / 3,39 | 1,62 / 3,95 |
| bolas longas por partida | 7,1 / 8,4 | 7,1 / 9,0 | 7,6 / 7,1 | 7,3 / 7,8 |
| dribles por partida | 7,5 / 7,8 | 6,8 / 8,8 | 7,0 / 7,8 | 6,6 / 8,6 |
| gols com passe na posse | 12% / 32% | 10% / 37% | 12% / 31% | 15% / 33% |

- **O passe aumenta; o gol de jogada, não com certeza.** O `r8_jogada02` faz mais passes curtos que o `b15_passe_lr3e5`,
  1,62 contra 1,27 contra a IA e 3,95 contra 3,39 contra o b11 s1. A fração de gols com passe contra a IA sobe de 12% para
  15%, mas com ~355 gols por time o erro-padrão de cada fração é ~1,8 ponto, e a diferença fica em ~1,1 erro-padrão.
  Contra o b11 s1 são ~85 gols por time, ±5 pontos, e 33% contra 31% não se separam.
- **O critério de 23/11 fica pela metade.** O braço precisava passar no portão e subir a fração acima dos 12% contra a IA
  e dos ~32% contra o b11 s1. Passou no portão; a fração está acima, mas dentro do ruído. O `r_gol_jogada` mudou mais o
  placar do que o estilo que a medida enxerga.

**Decisão.** O `my_team` continua o b11 s1. Os candidatos são o `r7_lr1e4`, confirmado em duas seeds de treino, e o
`r8_jogada02`, com 1 seed e o melhor contra os 9 GRF MARL. O Fred roda as seeds 2 e 3 do `r8_jogada02` na conta dele,
jobs 2193 e 2194, com os braços `r8_jogada02_s2` a `_s5` já no yml. A troca espera essas seeds e o `arena.check` no Mac.

**Para reproduzir.** No LAB150, da raiz do clone, com os arquivos do `requer` que começam com `runs/` copiados da conta do
Daniel:

```bash
python -m baterias.lancar baterias/r7_b11.yml --somente r7_lr1e4 --gpus 0 --por-gpu 1
python -m baterias.lancar baterias/r8_jogada.yml --somente r8_jogada02_s2 --gpus 0 --por-gpu 1
python -m baterias.lancar baterias/r9_gamma999.yml --somente r9_gamma999 --gpus 0 --por-gpu 1
python experimentos/scripts/fechamento.py
```

O `--somente r8_jogada02` lança também as seeds 2 a 5, porque o lançador aceita o nome seguido de `_s<n>`. Cada run de
1,5B leva ~20 h de treino e ~2,6 a 2,8 h de avaliação numa 4090; um job do lab comporta um run e o fechamento. A medida de jogo
roda na CPU, em ~5 min para 4 times, com `treino.avaliacao.avaliar(modelo, 64, 4, adversario=..., parado_max=30)`.

## 2026-11-25 — O `r8_jogada02` vira o `my_team`

**A decisão.** Do Fred, em 25/11, depois do torneio de 24–25/11 (entradas da b15 e do r8). O `r8_jogada02` empata com
o `r7_lr1e4` no confronto direto, +0,06 [−0,01, +0,13] em 2.048 partidas, vence o b11 por +0,30 [+0,22, +0,37] e os
outros dois candidatos com o IC acima de zero, e faz +3,07 contra os 9 GRF MARL, 0,25 a mais que o `r7_lr1e4`.
Contra o Omega, o template e os reservados, os dois empatam. Ficou o r8 porque o torneio da turma é contra outros
times, e o GRF MARL é a melhor amostra deles que temos. O passe curto também entra junto. Os confrontos do Daniel com
a seed 777, na entrada anterior, repetem o empate com o `r7_lr1e4`, +0,02 [−0,12, +0,16]. A entrada anterior,
escrita antes da decisão, dizia que a troca esperaria as seeds 2 e 3; o Fred trocou antes, e a ressalva continua a
seed única. As seeds 2 e 3 rodam desde 25/11, e o portão delas é contra o b11, como o da seed 1.

**A troca.**
- O `final.pt` do `r8_jogada02` veio da conta do Daniel para `relatorio/dados/r8_jogada/r8_jogada02.pt`, o mesmo arquivo que o Daniel versionou,,
  com o mesmo md5, `16ee58756f5d3051d51ca5dd94758d80`, e abriu com `weights_only=True`. A config gravada nele confere,
  com seed 1, o b11 s1 como init, `r_gol_jogada` de 0,2 e 1.499.987.968 passos.
- Exportado para o `my_team/` pelo `treino.exportar`, com o anticongelamento do template a 30 passos, como o b11. O
  `agent.py` reproduz 800 de 800 ações do probe.
- O `arena.check` no Mac dá PASS: 11-0 contra o aleatório, 6-0 contra o builtin, 0,12 ms por `act`.
- Nas checagens do começo, no fechamento do Daniel, não há alerta. O maior trecho parado é 11,5 s, contra 8,5 s do
  b11, e contra a IA 1,0 faz +0,97, contra +1,06 do b11.
- O r8 entrou no torneio pelo job 2191, das 12h16 às 13h01 de 25/11, com as tarefas do portão copiadas. O b11
  repetiu os saldos nas 488 tarefas em comum com os portões, inclusive nas da conta do Daniel, que já roda o código do
  r8: as medidas novas da avaliação não mudam os jogos.
- O portão está em `relatorio/dados/r8_jogada/fechamento_2511.md` e o torneio em
  `relatorio/dados/torneio_cuju/resumo_2411.md`, versionados pelo Daniel.

**As seeds 2 a 5.** Pedido do Fred, para ver se o ganho do r8 se repete. O `baterias/r8_jogada.yml` traz a
receita do Daniel, idêntica ao `r8_jogada02` dele, conferida campo a campo, e os braços `r8_jogada02_s2` a `_s5`, que
só mudam a seed. As seeds 2 e 3 rodam na conta do Fred desde as 13h07, nos jobs 2193, no b5, pela `~/fila/fila11.txt`,
e 2194, no d2, pela `~/fila/fila12.txt`. O 2193 treina a seed 2 e cria a marca `~/fila/r8_s2.feito`. O 2194 treina a
seed 3, espera a marca, roda o fechamento das duas e as põe no torneio, com as tarefas do portão copiadas pelo
`~/fila/prepara_torneio_r8.py` e 32 seeds no confronto direto e contra o Omega. Pelo ritmo do r8, os treinos terminam
por volta das 12h de 26/11, o fechamento às 13h e o torneio às 15h. As seeds 4 e 5 ficam para as vagas do Daniel, se
ele puder.

**No lab.** O `my_team` do clone do lab só muda depois do push. Os jobs 2193 e 2194, das seeds 2 e 3, já puxaram o
código no começo, então o fechamento delas ainda compara com o b11.

**Vídeos.** Uma partida contra o b11, 2-1, e uma contra o Omega, 1-1, em `relatorio/video/7_r8_jogada_25nov/`, fora do
git, com o índice no `relatorio/video/LEIAME.md`.

## 2026-11-26 — As seeds 2 e 3 do `r8_jogada02` vencem o b11, mas não alcançam a seed 1

**O que rodou.** Os jobs 2193, no b5, e 2194, no d2, da entrada de 25/11, subiram às 13h06 de 25/11. A seed 2 terminou
às 11h52 de 26/11. A seed 3 e o fechamento das duas terminaram ao meio-dia, em `runs/fechamento/20261126_1216`, e o
torneio, às 14h48, em `runs/torneio_cuju/2411_final`, com cópias no Mac.

**O portão foi contra o r8, não contra o b11.** O job 2193 acabou antes e, no fim da passada, deu `git pull` no clone
do lab, que as duas filas compartilham. O clone foi para o e179e6d, com o r8 no `my_team`, antes de o fechamento do 2194
rodar. Nenhuma das duas seeds passa contra o r8 seed 1: a seed 2 faz −0,15 [−0,35, +0,05] e piora contra os 9 GRF MARL,
−0,32, e a seed 3 faz −0,18 [−0,40, +0,04] e piora por pouco contra os reservados de estilo, −0,20 [−0,41, −0,00].

**Um erro na preparação do torneio, corrigido em 27/11.** O `~/fila/prepara_torneio_r8.py` supunha que o campeão do
fechamento era o b11 e renomeou as tarefas dele para `b11`. Os saldos contra os adversários de fora não foram copiados,
porque as tarefas do b11 já existiam, e o script avisou 136 diferenças. Mas 8 confrontos do r8 contra as seeds 2 e 3, nas
seeds 4242 a 4245, entraram como confrontos do b11, 256 das 2.048 partidas de cada par. As 8 tarefas foram jogadas de
novo no Mac. O Mac reproduz o lab bit a bit, conferido numa tarefa que já existia, o b11 contra o `r7_lr1e4` na seed
4242. O resumo foi refeito, e o anterior ficou em `resumo_7candidatos_antes_do_conserto.md`. A correção moveu o b11
contra as seeds 2 e 3 de −0,14 e −0,18 para −0,19 e −0,24. **Lição:** a preparação tem de ler o campeão no
`config.json` do fechamento, e não supor qual é.

**O torneio com as três seeds.** São 2.048 partidas por par no confronto direto, e 1.024 contra o Omega.

| contra | seed 1, o `my_team` | seed 2 | seed 3 |
|---|---|---|---|
| b11 | +0,30 [+0,22, +0,37] | +0,19 [+0,12, +0,25] | +0,24 [+0,17, +0,30] |
| `r7_lr1e4` | +0,06 [−0,01, +0,13] | −0,10 [−0,16, −0,03] | −0,14 [−0,21, −0,08] |
| `b15_controle_lr1e4_s2` | +0,11 [+0,04, +0,19] | +0,02 [−0,05, +0,08] | −0,02 [−0,09, +0,05] |
| `b15_passe_lr3e5` | +0,27 [+0,20, +0,34] | +0,12 [+0,05, +0,19] | +0,10 [+0,03, +0,17] |
| seed 1 | — | −0,06 [−0,13, +0,01] | −0,07 [−0,14, +0,01] |
| 9 GRF MARL, média | +3,07 | +2,76 | +3,05 |
| Omega | +2,66 | +2,58 | +2,73 |

- **A receita do r8 vence o b11 nas três seeds,** de +0,19 a +0,30, sempre com o IC acima de zero.
- **A seed 1 é a melhor das três,** mas por pouco: empata com as outras duas, com o IC tocando o zero, e só ela empata
  com o `r7_lr1e4`. O `my_team` continua a seed 1.
- **O ganho sobre o `b15_passe_lr3e5`, que só difere no `r_gol_jogada`, se repete,** +0,27, +0,12 e +0,10. Contra o
  `b15_controle_lr1e4_s2`, a seed 2 da receita do `r7_lr1e4`, as seeds 2 e 3 empatam. A receita do r8 fica no nível da
  do r7, e o `b15_passe_lr3e5` é que ficou abaixo, numa seed só.
- **Contra os 9 GRF MARL, a seed 3 repete a seed 1,** +3,05 contra +3,07, e a seed 2 fica em +2,76, no nível dos
  outros braços.

**Times prontos no Mac.** O `teams/r8_jogada02_s3`, exportado do `final.pt` da seed 3, e o `teams/b15_controle_lr1e4_s2`,
trazido do lab, passam no `arena.check`.

## 2026-11-27 — Os dois `r10` vencem o `r8_jogada02`; o `r10_de_sopa` vence todos os times que enfrentou

**O que rodou.** Uma geração a mais a partir do `r8_jogada02`, em dois braços na conta do Daniel, de 25/11 às 16h32 a
26/11 (jobs 2214 e 2215). O yml está em `baterias/r10_geracao.yml`; os `final.pt`, os fechamentos e os confrontos, em
`relatorio/dados/r10_geracao/`.

| run | ponto de partida | job, PC | treino | avaliação | passos/s | W&B |
|---|---|---|---|---|---|---|
| `r10_de_r8` | `r8_jogada02` | 2214, c2 | 1.191 min | 167 min | 20.987 | `y4ugt670` |
| `r10_de_sopa` | `sopa_4` | 2215, c4 | 1.157 min | 168 min | 21.613 | `7m9rb9s6` |

Os dois usam a receita do `r8_jogada02` (KL 0,02 para o PassingMain_v2, γ = 0,997, `r_passe` 0,05, `r_passe_errado`
0,05, `r_gol_jogada` 0,2, rede 256×256, 1,5B passos, seed 1) com duas mudanças:
- **lr de 1e-4 caindo em linha reta até 3e-5**, a do `r7_lr1e4`, no lugar de 3e-5 fixa;
- **pool de adversários fixos trocado**: 12 entradas no lugar de 16, com o `r8_jogada02` e o `r7_lr1e4` em dobro, o
  `b15_controle_lr1e4_s2`, o `b15_passe_lr3e5`, o b11 s1 e s2, o `r5_longo`, o r4, o `exploiter_cur3` e o
  `b9_livre_organizado`. Saíram o r1, o r2, o `r6_continua`, os três da b4, o `b5_grande` e o `b9_livre`. Pôr em
  dobro quem empata com o time em treino é uma versão fixa, sem código, da ideia do PFSP do AlphaStar.

**A sopa.** A `sopa_4` é a média dos pesos (model soup, Wortsman et al., 2022) do `r7_lr1e4`, do `r8_jogada02`, do
`b15_controle_lr1e4_s2` e do `b15_passe_lr3e5`, que partiram todos do b11 s1. Foi feita com
`experimentos/scripts/sopa.py`, que confere se as redes têm a mesma arquitetura e copia a config da primeira. Sem
treino, em 256 partidas no notebook com a seed 777, a `sopa_4` empatou com o `r8_jogada02`, −0,04 [−0,23, +0,16], e
venceu o b11 s1 por +0,50 [+0,31, +0,70]. A sopa só do `r7_lr1e4` com o `r8_jogada02` perdeu do r8 por −0,12
[−0,31, +0,07] e não foi usada.

**O portão.** O `my_team` do clone do lab ainda era o b11 s1, então o portão foi contra ele. Saldo por partida; a
diferença é o candidato menos o b11 s1, com IC 95%.

| contra | b11 s1 | `r10_de_sopa` | diferença | `r10_de_r8` | diferença |
|---|---|---|---|---|---|
| confronto direto | — | +0,62 [+0,44, +0,81] | | +0,57 [+0,36, +0,77] | |
| 9 GRF MARL | +2,57 | +3,12 | +0,56 [+0,37, +0,75] | +2,99 | +0,42 [+0,24, +0,60] |
| Omega | +2,48 | +3,02 | +0,54 [+0,02, +1,06] | +2,84 | +0,36 [−0,14, +0,86] |
| template | +12,90 | +13,44 | +0,54 [−0,34, +1,42] | +13,37 | +0,47 [−0,43, +1,37] |
| reservados | +10,11 | +10,46 | +0,35 [−0,11, +0,81] | +10,17 | +0,07 [−0,39, +0,52] |
| reservados de estilo | +2,64 | +3,07 | +0,43 [+0,22, +0,65] | +3,11 | +0,47 [+0,26, +0,67] |
| ações iguais às do PassingMain_v2 | 40% | 40% | | 41% | |

Os dois passam e foram exportados em `teams/`, com o `agent.py` reproduzindo 800 de 800 ações. Nas checagens do começo
não há alerta: o maior trecho parado é 9,7 s (`r10_de_sopa`) e 9,1 s (`r10_de_r8`), e contra a IA 1,0 fazem +0,72 e
+1,38.

**Os confrontos com a seed 777.** 512 partidas por par, com os lados trocados: os da fila dos jobs 2214 e 2215 e os do
job 2344, de 27/11, que levou 40 min. As seeds 2 e 3 do `r8_jogada02` vieram da conta do Fred, com o sha256 conferido.

| contra | `r10_de_sopa` | V / E / D | `r10_de_r8` |
|---|---|---|---|
| `r10_de_r8` | +0,12 [−0,02, +0,25] | 210 / 126 / 176 | — |
| `r8_jogada02` (seed 1, o `my_team`) | +0,41 [+0,27, +0,55] | 247 / 122 / 143 | +0,29 [+0,15, +0,43] |
| `r8_jogada02_s2` | +0,28 [+0,14, +0,41] | 231 / 131 / 150 | +0,15 [+0,03, +0,28] |
| `r8_jogada02_s3` | +0,41 [+0,27, +0,54] | 244 / 138 / 130 | +0,30 [+0,16, +0,43] |
| `r7_lr1e4` | +0,33 [+0,20, +0,47] | 221 / 148 / 143 | +0,16 [+0,01, +0,30] |
| `b15_controle_lr1e4_s2` | +0,36 [+0,21, +0,51] | 239 / 120 / 153 | +0,21 [+0,07, +0,36] |
| `b15_passe_lr3e5` | +0,51 [+0,36, +0,65] | 243 / 138 / 131 | +0,36 [+0,22, +0,50] |
| b11 s1 | +0,69 [+0,56, +0,82] | 275 / 132 / 105 | +0,58 [+0,45, +0,72] |
| b11 s2 | +0,87 [+0,72, +1,01] | 295 / 119 / 98 | — |
| `sopa_4` | +0,19 [+0,05, +0,32] | 203 / 149 / 160 | — |
| `r6_continua` | +0,95 [+0,82, +1,08] | 326 / 101 / 85 | — |
| `r5_longo` | +1,12 [+0,99, +1,25] | 340 / 103 / 69 | — |
| r4 | +1,63 [+1,49, +1,78] | 378 / 85 / 49 | — |
| `exploiter_cur3` | +2,24 [+2,09, +2,39] | 437 / 59 / 16 | — |
| `b9_livre_organizado` | +2,63 [+2,46, +2,80] | 440 / 46 / 26 | — |

- O `r10_de_sopa` vence todos com o IC acima de zero, menos o `r10_de_r8`, com quem empata. Contra os 7 times que os dois
  enfrentaram, o saldo do `r10_de_sopa` é maior em todos, de +0,11 a +0,18.
- Contra as três seeds do `r8_jogada02`, o `r10_de_sopa` faz de +0,28 a +0,41. As seeds 2 e 3 ficam a −0,06 e −0,07 da
  seed 1 no torneio do Fred, então o ganho sobre o r8 é maior que a distância entre seeds da mesma receita.
- O treino somou à sopa: o `r10_de_sopa` vence a `sopa_4`, de onde partiu, por +0,19 [+0,05, +0,32].

**A curva.** Saldo contra o `r8_jogada02` na avaliação do treino, média das avaliações de 64 partidas em cada faixa
(cada avaliação tem ruído de ~±0,38).

| passos | `r10_de_sopa` | `r10_de_r8` |
|---|---|---|
| 52M–262M | −0,31 | −0,41 |
| 315M–524M | −0,33 | −0,15 |
| 577M–786M | −0,24 | −0,25 |
| 839M–1.049M | −0,06 | −0,04 |
| 1.101M–1.311M | +0,12 | −0,01 |
| 1.363M–1.500M | +0,21 | +0,13 |

Os dois caem no começo, com a lr mais alta, e só passam o r8 no último terço, quando a lr chega perto de 3e-5. No fim do
treino a curva ainda subia.

**Ressalvas.**
- Uma seed por braço.
- A lr, o pool e o ponto de partida mudam juntos em relação às seeds 2 e 3 do `r8_jogada02`, que partiram do b11 s1.
  O `r10` soma ~3B passos desde o b11, contra 1,5B das seeds do r8. O resultado não separa o efeito de cada mudança, e
  parte do ganho pode ser só a geração a mais.
- O `r8_jogada02` está em dobro no pool. Contra os reservados de estilo, que nunca entram no treino, os dois `r10`
  também ficam acima do b11 s1 com o IC acima de zero; contra a média dos reservados, o IC cruza o zero.

**Candidato.** O `r10_de_sopa` é o candidato a `my_team`. A troca é decisão do Fred, com o `arena.check` no Mac e, se
ele quiser, o torneio no cuju contra o `r8_jogada02` e o `r7_lr1e4`.

**Para reproduzir.** No LAB150, da raiz do clone, com os arquivos do `requer` que começam com `runs/` copiados da conta do
Daniel:

```bash
mkdir -p runs/sopas
python experimentos/scripts/sopa.py runs/sopas/sopa_4.pt runs/r7_b11/r7_lr1e4/final.pt runs/r8_jogada/r8_jogada02/final.pt runs/b15_passe_b11/b15_controle_lr1e4_s2/final.pt runs/b15_passe_b11/b15_passe_lr3e5/final.pt
python -m baterias.lancar baterias/r10_geracao.yml --somente r10_de_sopa --gpus 0 --por-gpu 1
python -m treino.avaliacao runs/r10_geracao/r10_de_sopa/final.pt --adversario runs/r8_jogada/r8_jogada02/final.pt --confronto --partidas 256 --seed 777 --json r10_de_sopa_x_r8_jogada02_seed777.json
python experimentos/scripts/fechamento.py
```

A `sopa_4` usada no treino está em `relatorio/dados/r10_geracao/sopa_4.pt`, com os mesmos pesos. Cada braço levou ~20 h de
treino e ~2,8 h de avaliação numa 4090; cada confronto de 512 partidas leva ~2 min na placa.

## 2026-11-27 — O estilo do b11 é o mesmo das rodadas da liga

**Por quê.** O Fred quer mandar ao torneio amistoso times de estilos diferentes, sem mostrar os melhores, e perguntou
pelo estilo do b11 e da b8. As rodadas da liga já tinham o perfil de 13/11 (`relatorio/dados/perfil_estilo/perfil_1311.md`);
o b11 não. O `experimentos/scripts/perfil_estilo.py` rodou no Mac com o b11 e o r4, contra o template, o Omega e o
PassingMain_v2, em 2 min. O resultado está em `relatorio/dados/perfil_estilo/perfil_2711.md`. O r4 repete o perfil de
13/11 de perto, mas não bit a bit: +8,53 contra +8,22 do template e 47,5 chutes contra 45,7, com o estilo igual.

| | r4 | b11 |
|---|---|---|
| saldo × template / Omega / PassingMain_v2 | +8,53 / +1,47 / +1,62 | +14,09 / +2,38 / +2,88 |
| posse, território | 35%, +0,09 | 37%, +0,14 |
| chutes, passes pedidos por partida | 47,5, 28 | 40,6, 36 |
| enxame, distância entre companheiros | 20%, 24,0 m | 19%, 24,5 m |
| x médio dos dois da frente, amplitude | +0,03 e +0,04, 0,32 | +0,09 e +0,10, 0,38 |
| sprint, entre as ações | 19,8% | 15,3% |
| ações iguais às do PassingMain_v2 / GKBug_v0 / Omega | 41% / 19% / 10% | 42% / 19% / 10% |

- **O b11 é o r4 mais forte, com o mesmo estilo.** Os dois jogam o 2-2 espaçado que veio da destilação do PassingMain_v2:
  dois na frente, dois atrás, ~24 m entre companheiros e um em cada cinco lances com 3 ou mais perto da bola. O b11 sobe
  a linha da frente, abre mais o campo, chuta menos e pede mais passes, e vence todos os adversários do painel por mais.
- **Toda a linhagem desde a destilação fica entre 39% e 48% de ações iguais às do PassingMain_v2.** O aluno puro faz 48%,
  o r4 41%, o b11 42%, e o r8 40% no torneio de 24–25/11. Times que nunca viram o PassingMain_v2 ficam entre 11% e 14%,
  como o 1→4 e a liga s1. A única rodada que saiu do estilo foi a 3, sem KL, com 15% e outro jogo, e ela perdeu de tudo.
- **Para o amistoso, mandar o b11 ou o r4 mostra o estilo do `my_team`.** Os estilos diferentes que temos são os de
  antes da destilação e os dos treinos sem âncora: o enxame da liga s1, a rodada 3, o atacante fixo e o bloco baixo do
  `b9_livre`, e os dois braços do b10.

## 2026-11-27 — O cruzamento veio do PassingMain_v2, não do Omega

**Por quê.** O Fred viu nos vídeos o b11 cruzando na área, como o Omega, e perguntou se herdamos o estilo dele. A medida
de estilo compara ação por ação e dá 10% de ações iguais às do Omega para toda a linhagem, o mesmo dos times que nunca
jogaram contra ele, como o aluno do passe, com 9%, e a liga s1, com 11%. Mas ela não enxerga um padrão de jogada.

**A medida nova.** A classe `Cruzamento` do `treino/avaliacao.py` conta, para os dois times, a bola que sai do pé de um
jogador de linha pela ponta, a até 30 m da linha de fundo e fora da largura da área, e chega dentro da grande área
depois de andar pelo menos 8 m, sem voltar ao pé de quem soltou. Saem `cruzamentos`, `cruzamentos_certos` e
`gols_de_cruzamento`, a fração dos gols numa posse que teve um cruzamento, com `_deles` para o adversário. O teste
`testa_cruzamento` do `treino/testes.py` confere a classe em jogadas montadas à mão. A avaliação repete os placares de
antes: o b11 contra o Omega na seed 4242 deu os mesmos 32 saldos da tarefa do torneio. Os números estão em
`relatorio/dados/perfil_estilo/cruzamentos_2711.csv`, de 64 partidas por par, no Mac, em 8 min.

| time | cruzamentos nossos × Omega / × PassingMain_v2 | nossos gols de cruzamento × Omega | cruzamentos do Omega contra nós | gols do Omega de cruzamento |
|---|---|---|---|---|
| liga s1, sem professor | 0,08 / 0,14 | 1% | 1,97 | 17% |
| aluno do passe, 08/11 | 1,61 / 1,66 | 44% | 2,64 | 42% |
| KL fixo s2, 09/11 | 0,72 / 1,45 | 17% | 2,06 | 47% |
| rodada 2 da liga | 0,88 / 2,42 | 17% | 2,30 | 67% |
| r4 | 0,39 / 1,39 | 5% | 1,89 | 51% |
| b11 | 1,00 / 2,67 | 13% | 1,52 | 45% |
| r8, o `my_team` | 1,89 / 3,25 | 22% | 1,09 | 43% |

- **O cruzamento chegou com a destilação do PassingMain_v2, antes do Omega existir no projeto.** A liga s1, que nunca
  imitou o professor, quase não cruza, 0,08 por partida. O aluno do passe, de 08/11, dois dias antes de o Omega entrar no
  treino, já cruza 1,6 vez por partida, como o Omega, e faz 44% dos gols assim.
- **O professor cruza.** Contra os nossos times, o PassingMain_v2 cruza 1,7 vez por partida, e metade dos gols dele sai de
  posse com cruzamento. O Omega cruza 1,9 vez, com 36% dos gols.
- **O PPO depois da destilação diminuiu o cruzamento, e o r8 o trouxe de volta.** Do aluno ao r4, os cruzamentos contra o
  Omega caem de 1,6 para 0,4 e a fração dos gols de 44% para 5%. O b11 volta a 1,0, e o r8, com o passe e o gol de
  jogada, a 1,9, com 22% dos gols. O r8 é também o time contra quem o Omega menos cruza, 1,1 por partida.

## 2026-11-27 — O b11 vai ao torneio amistoso como DFDM

**A decisão.** Do Fred: medir o nível do campeonato no amistoso sem mostrar os melhores, e mandar outro time mais perto
do dia. Vai o b11 s1, o `my_team` de 20/11 a 25/11. Ele vence os 9 GRF MARL, +2,57, e o Omega, e sabemos quanto o
melhor rende acima dele contra os mesmos adversários, ~0,5 gol por partida: o r8 faz +3,07 contra os 9 GRF MARL e o
`r10_de_sopa` +3,12. Ele mostra o 2-2 da nossa linhagem, que todos os nossos times fortes têm. Os de estilo diferente
perdem do GRF MARL e não mediriam nada.

**O pacote.** O nome do time é DFDM, as iniciais dos quatro membros, escolhido pelo Fred. O `treino/exportar.py`
ganhou o `--membros`, para o manifest sair com a equipe, como no dia da entrega. A descrição é neutra, sem contar como
o time foi treinado. A pasta `teams/amistoso/DFDM` e o `teams/amistoso/DFDM.zip`, fora do git, têm os mesmos pesos do
`my_team` do commit ca9a17f e passam no `arena.check`, também depois de abertos do zip.

## 2026-11-27 — O `r10_de_sopa` no GRF original e o nome DFDM

**O que rodou.** Pedido do Fred, depois do commit 9d5234d do Daniel, integrado com `git pull --ff-only`. O
`relatorio/dados/r10_geracao/r10_de_sopa.pt` tem o md5 do `final.pt` da conta do Daniel, `08f8c8d4…`, abre com
`weights_only=True` e tem a config da entrada do Daniel. Exportado em `teams/r10_de_sopa`, reproduz 800 de 800 ações do
probe e passa no `arena.check`, 16-0 contra o aleatório e 5-0 contra o builtin.

**Na arena.** No GRF original, no Mac, com os lados alternando; os números estão em
`relatorio/dados/r10_geracao/arena_2711.md`.

| `r10_de_sopa` contra | partidas | V / E / D | saldo por partida, IC 95% | no cuju, 512 partidas, seed 777 |
|---|---|---|---|---|
| r8, o `my_team` | 60 | 23 / 16 / 21 | +0,07 [−0,33, +0,46] | +0,41 [+0,27, +0,55] |
| b11 s1 | 60 | 22 / 20 / 18 | +0,28 [−0,09, +0,66] | +0,69 [+0,56, +0,82] |
| Omega | 20 | 20 / 0 / 0 | +4,10 [+3,28, +4,92] | |

- **Contra o Omega, o r10 venceu as 20, por 88 a 6.**
- **Contra o r8 e o b11, a arena fica abaixo do cuju,** mas os valores do cuju ficam dentro ou na beira dos intervalos
  dela. Com 60 partidas por par, a arena não confirma, sozinha, a vantagem sobre o r8.

**O estilo.** O perfil, no `relatorio/dados/perfil_estilo/perfil_2711.md`, e os cruzamentos, no `cruzamentos_2711.csv`.

| | b11 | r8 | `r10_de_sopa` |
|---|---|---|---|
| saldo × template / Omega / PassingMain_v2 | +14,09 / +2,38 / +2,88 | +13,22 / +3,00 / +3,69 | +14,31 / +3,44 / +3,78 |
| passes certos, chutes por partida | 65%, 40,6 | 76%, 36,2 | 81%, 40,2 |
| enxame, distância entre companheiros | 19%, 24,5 m | 19%, 25,5 m | 21%, 24,6 m |
| ações iguais às do PassingMain_v2 | 42% | 42% | 43% |
| cruzamentos × Omega, gols nossos de cruzamento | 1,00, 13% | 1,89, 22% | 2,11, 27% |

O `r10_de_sopa` joga o mesmo 2-2 espaçado da linhagem, com mais precisão no passe, e é o que mais cruza: 2,1 vezes por
partida contra o Omega, mais que o próprio Omega contra ele, 1,2.

**O nome.** Decisão do Fred: o time se chama DFDM, as iniciais dos quatro membros. O `my_team`, ainda o r8, foi
reexportado com `--time DFDM --membros ...`. Só o nome e os membros mudam no manifest, e passa no `arena.check`.

**Vídeo.** Uma partida contra o Omega, 3-0, em `relatorio/video/8_r10_de_sopa_27nov/r10_x_omega/`, fora do git.

## 2026-11-29 — O `r10_de_sopa` vira o `my_team`, empacotado para a entrega

**A decisão.** Do Fred, em 29/11: o `r10_de_sopa` é a entrega final e vai também ao torneio amistoso. No cuju, ele
vence o r8 por +0,41 [+0,27, +0,55] e todos os outros times que enfrentou, em 512 partidas cada (entrada do Daniel de
27/11). Na arena, empata com o r8 em 60 partidas, +0,07 [−0,33, +0,46], e vence o Omega em 20 de 20 (entrada de 27/11).

**O pacote.**
- Exportado de `relatorio/dados/r10_geracao/r10_de_sopa.pt`, md5 `08f8c8d4…`, com `--time DFDM` e os quatro membros. A
  descrição conta a linhagem até a sopa e o treino a partir dela.
- O `agent.py` reproduz 800 de 800 ações do probe. Os pesos e o probe são os mesmos do `teams/r10_de_sopa` que jogou na
  arena em 27/11.
- O `arena.check` dá PASS no `my_team`: 16-0 contra o aleatório, 12-1 contra o builtin, 0,15 ms por `act`.
- O zip, com o mesmo conteúdo do `my_team`, está em `teams/entrega/DFDM.zip`, fora do git, e passa no `arena.check`
  depois de aberto. O pacote do b11 para o amistoso foi renomeado para `teams/amistoso/DFDM_b11.zip`.
- **O nome é DFDMv2,** decisão do Fred depois de conferir o zip, para não repetir o DFDM do b11, tanto na entrega final
  quanto no amistoso. A descrição fica como está. O `my_team` foi reexportado com `--time DFDMv2`; só o nome muda no
  manifest, e passa no `arena.check`. O zip agora é `teams/entrega/DFDMv2.zip`, com a pasta `DFDMv2/`, e também passa
  depois de aberto.

## 2026-11-30 — O relatório passa a ter o `r10_de_sopa` como agente final

**O pedido.** O Fred trouxe seis ajustes do relatório: a frase do DAgger, as porcentagens dos adversários, tabelas mais
fáceis, se a IA mais forte deixa os nossos jogadores mais fortes ou muda o estilo (tabela 7 antiga), o que faríamos em
seguida a partir das sopas e dos últimos agentes, e o uso do Claude Opus 5.5 no projeto. O relatório ainda descrevia o
r4 como agente final, e a submissão é o `r10_de_sopa` desde 29/11. Decisão do Fred: o agente final do relatório passa a
ser o r10, com as fases 7 a 9, e as tabelas do agente final refeitas com ele.

**A dificuldade da IA, no Mac.** `python -m treino.avaliacao relatorio/dados/r10_geracao/r10_de_sopa.pt --partidas 64
--parado-max 30 --parado-modo template --dificuldade 0.05 0.3 0.6 0.95 1.0`, em
`relatorio/dados/agente_final/dificuldade_r10.json`. A dificuldade vale só para o time adversário: no
`treino/avaliacao.py`, o cuju recebe `difficulty=[(None, d)]`, e o nosso goleiro fica na do cenário, 0,05.

| IA | V–E–D | saldo [IC 95%] | chutes | gols a cada 100 chutes | posse deles | companheiros | passes pedidos |
|---|---|---|---|---|---|---|---|
| 0,05 | 64–0–0 | +5,53 [+5,11, +5,95] | 30,2 | 19 | 31% | 22,2 m | 17,5 |
| 0,3 | 60–3–1 | +3,39 [+2,94, +3,84] | 25,9 | 14 | 34% | 21,8 m | 19,3 |
| 0,6 | 59–5–0 | +2,77 [+2,36, +3,17] | 23,3 | 13 | 37% | 20,9 m | 15,1 |
| 0,95 | 36–23–5 | +0,97 [+0,63, +1,31] | 21,8 | 6 | 37% | 21,1 m | 16,1 |
| 1,0 | 35–21–8 | +0,70 [+0,44, +0,97] | 19,2 | 6 | 39% | 20,6 m | 16,4 |

- **O estilo não muda com a dificuldade.** Distância entre companheiros, enxame (22–23%) e passes ficam iguais. O que
  muda é o adversário, que fica mais com a bola, e o r10 chuta menos e converte menos. O r4 fazia o mesmo, de +3,77 a
  +0,55, com 8,7 e 3,4 gols a cada 100 chutes.
- O r10 converte o dobro do r4 contra a IA 0,05, 19 contra 9 a cada 100 chutes, com dois terços dos chutes.

**O perfil do b11, do r8 e do r10, no Mac.** `experimentos/scripts/perfil_estilo.py --saida runs/perfil_estilo/3011
--partidas 64` com os três, o mesmo protocolo do `perfil_1311` (64 partidas, seed 5151), para entrarem na figura 1 e na
figura 2 ao lado dos outros campeões. Cópia em `relatorio/dados/perfil_estilo/perfil_3011.*`.

| contra | b11 | r8 | r10 |
|---|---|---|---|
| template | +13,67 | +13,31 | +13,89 |
| Omega | +1,81 | +2,95 | +3,42 |
| PassingMain_v2 | +2,59 | +3,52 | +3,59 |
| chutes por partida, template / Omega / PassingMain_v2 | 82 / 15 / 21 | 69 / 20 / 22 | 75 / 21 / 24 |
| distância entre companheiros, média dos três | 24,3 m | 25,7 m | 24,6 m |
| passes pedidos, média dos três | 36 | 45 | 39 |
| ações iguais às do PassingMain_v2 | 41–43% | 41–43% | 42–44% |

- **A linhagem sobe contra os dois times organizados**, do r4, +1,08 e +1,61 no `perfil_1311`, ao r10, +3,42 e +3,59.
  Contra o template, os três ficam em +13 a +14, contra +8,2 do r4.
- O estilo é o mesmo 2-2 do r4, e o r10 cria 21 a 24 chutes contra os organizados, um terço dos 75 contra o template.

**O torneio na arena, no Mac.** `docker compose run --rm arena python -m arena.tournament my_team teams/b8_principal_r4
teams/b11_longo_gamma997 teams/r8_jogada02 teams/campeao_b2_tpl_ppo1_v2_s1 teams/b2b_b2b_v2_1para4_s3 teams/b2b_b3_liga_s1
teams/b4_b4_dest_passe teams/b4b_b4b_kl_fixo_s2 teams/b4c_geracao2 teams/b8_principal_r1 teams/b8_principal_r2 --anchors
random,builtin --out relatorio/arena/final_r10/torneio -n 20 --workers 6`, 14 times, 20 partidas por par.
- As 1.100 partidas do torneio de 19/11 foram copiadas para a pasta nova, com o `anticuju` de então renomeado
  `b8_principal_r4`: os pesos do `teams/b8_principal_r4` têm o mesmo md5 do `my_team` daquela data (`a7b4e4bb…`, conferido
  no git em `ca9a17f^`), e o `agent.py` só difere na 1ª linha. Rodaram as 720 partidas novas, do r10, do b11 e do r8.
- O r8 é o `my_team` de 25 a 29/11, tirado do git em `e179e6d` para `teams/r8_jogada02`, com `team: r8_jogada02`; o b11 é
  o `teams/b11_longo_gamma997`, com o mesmo md5 do `my_team` de `ca9a17f`. O r10 é o próprio `my_team`, DFDMv2.

Resultado do r10, 20 partidas contra cada um, com o IC 95% pela normal, a mesma conta da tabela de 19/11, que ela
reproduz:

| adversário | V–E–D | saldo do r10 [IC 95%] |
|---|---|---|
| `r8_jogada02` | 6–9–5 | +0,05 [−0,72, +0,82] |
| `b11_longo_gamma997` | 10–4–6 | +0,50 [−0,29, +1,29] |
| `b8_principal_r4` | 15–2–3 | +1,25 [+0,46, +2,04] |
| rodada 2 | 16–3–1 | +1,75 [+1,07, +2,43] |
| rodada 1 | 17–3–0 | +1,80 [+1,12, +2,48] |
| geração 2 | 18–2–0 | +2,55 [+1,80, +3,30] |
| KL fixo s2 | 18–2–0 | +2,75 [+2,01, +3,49] |
| aluno do passe | 18–1–1 | +2,70 [+1,89, +3,51] |
| liga s1 | 20–0–0 | +6,10 [+5,36, +6,84] |
| 1→4 s3 | 20–0–0 | +12,40 [+11,33, +13,47] |
| receita v2 | 20–0–0 | +11,10 [+9,67, +12,53] |
| `builtin` | 20–0–0 | +5,60 [+4,77, +6,43] |
| `random` | 20–0–0 | +12,75 [+11,19, +14,31] |

- **O r10 não perde no saldo de nenhuma versão anterior.** Vence as fases 1 a 6 com o IC acima de zero, por menos quanto
  mais recente a versão, e empata com o b11 e o r8, como nas 60 partidas contra cada um de 27/11.
- Nenhuma derrota por WO nas 260 partidas do r10. O `act` levou 0,47 ms em média e 147 ms no pior caso, com o Mac
  dividido entre o torneio e o perfil.
- O Mac ficou sobrecarregado no começo, com o perfil e a varredura ao mesmo tempo: as partidas levaram ~31 s, contra ~18 s
  em 19/11.
- **O torneio terminou com 1.820 partidas**, 720 novas, sem nenhuma derrota por WO. No rating Bradley–Terry, a ordem é a
  das fases: r10 1677 [1611, 1754], r8 1657 [1593, 1752], b11 1571 [1503, 1654], r4 1420 [1363, 1495], rodada 2 1354,
  rodada 1 1321, KL fixo s2 1252, geração 2 1212, aluno do passe 1181, liga s1 845, 1→4 s3 509, receita v2 342,
  `builtin` −16 e `random` −326. Os ICs do r10 e do r8 se sobrepõem, como o empate entre eles. O r8 empata com o b11,
  +0,45 [−0,30, +1,20], e os dois vencem o r4, +1,65 e +1,45.

**O relatório.** Com 6 páginas, conferidas no PDF.
- O título passa a DFDMv2, sem a nota de rascunho. O agente final é o `r10_de_sopa`, numa linhagem de nove fases.
- A tabela 1 ganha as fases 7 a 9 e perde a coluna do lote, que virou a tabela 2, uma linha por grupo de fases. Os
  detalhes do self-play saíram do texto: a fração de versões fixas vai na legenda da tabela 2 e as cópias, na tabela 3,
  que agora dá a lr, o γ e o β de cada fase.
- O DAgger foi reescrito: o sorteio entre a ação do professor e a do aluno é por partida e por passo, com metade de
  chance no começo, caindo a zero no meio da fase (`treino/ppo.py`, `dagger_ini` = 0,5).
- Na seção 1, o shaping de passe das fases 8 e 9 e o γ = 0,997. Na 3.4, o resultado do `b10_origem_enxame`, que saiu de
  "o que testaríamos". A 3.5 é nova, os treinos longos e a sopa, com a tabela 7.
- A tabela 9 é a dificuldade do r10, com os chutes e os gols a cada 100 chutes, e um parágrafo responde à pergunta do
  Fred: a dificuldade é só do adversário, e o estilo não muda. A tabela 10 é a arena do r10, sem a coluna do rating, com
  as três versões que imitam o template numa linha.
- A figura 1 ganha o b11, o r8 e o r10; a figura 2, o r10; a figura 3 ficou só com os treinos longos sem âncora, porque
  a tabela 6 já traz as ações iguais às do professor por rodada. A tabela 8 perdeu as linhas dos exploiters e do shaping,
  que estão nas seções 1 e 2.
- A discussão fala do treino longo e do passe, das seeds do r10, do que testaríamos a partir da sopa, com o AlphaStar
  [10], e tem um parágrafo do uso do Claude Opus 5.5. Referências novas: a sopa de modelos [9] e o AlphaStar [10].
- Depois, a pedido do Fred, a tabela 5, das famílias de estilo, saiu: a figura 2 já mostra o espaçamento e o saldo
  contra o Omega, e o texto da 3.3 fica com os números que decidem, 7–9 m contra 26 m e 30 a 40 passes, e diz que o
  enxame foi visto nos vídeos e medido pelo perfil. A tabela das rodadas da liga, que era a 6, ficou com r2 a r4 e cinco
  colunas, numa coluna só: os dois treinos de 2,5B estão na figura 3, que ganhou os nomes dos runs, e os 9% de ações
  iguais às do professor foram para o texto da 3.4. As tabelas seguintes perdem um número, e o PDF segue com 6 páginas.
- O parágrafo "A submissão" ganhou o link do repositório, para o professor conferir o código, as configs e os
  checkpoints. O Fred vai tornar o `github.com/FredRelvas/anticuju` público, e o CLAUDE.md, o README e o
  `remoto/README.md` deixam de dizer que ele é privado. Antes, conferimos o histórico do git: nenhuma ocorrência da
  chave do W&B, do `.env`, da `referencia/`, dos papers, do modelo do André, de IP ou de nome de máquina do lab.
