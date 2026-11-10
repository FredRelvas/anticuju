# Baterias de experimentos para as RTX 4090

Cada arquivo `bN_*.yml` é um conjunto de hipóteses que roda em paralelo. Cada run muda **uma coisa**
em relação a uma referência e carrega a `hipotese` que testa, para que a seção 3 do relatório
consiga dizer "o que motivou, contra o que foi comparado, o que os dados mostraram".

O código é o mesmo do Mac (`treino/`). Só muda `device: cuda` e o tamanho do lote
(`configs/cuju/gpu_base.yml`). CPU e GPU do cuju dão os mesmos bits.

## Ordem e regra de passagem

| Bateria | Pergunta | Runs | Passos/run | Depende de | Passa adiante |
|---|---|---|---|---|---|
| `b0_infra` | Quanto a 4090 rende com o nosso treino? CPU e GPU aprendem igual? | 5 | 5–30M | — | o `n_envs` e a estimativa de horas das demais |
| `b1_ppo` | O que o PPO precisa para jogar 5v5? **Rodaram 6 (03/11)**; os outros 12 braços (4 jogadores) estão em `adiadas/` | 6 | 100M | b0 | 1 jogador aprende a chutar → `b1c` |
| `b1c_um_jogador` | 1 ou 4 jogadores com o mesmo treino (1→1, 1→4, 4→4, 200M cada); o que melhora o de 1 (seeds, template, 2 jogadores, γ) | 8 | 100M | b1 | **campeão** → `runs/campeao.pt` |
| `b2_imitacao` | Imitar o template (1 jogador, obs v1 e v2) e partir dele no PPO ajuda? (imitar a IA e o template com 4: `adiadas/`) | 2 CPU + 2 | 100M | — (paralelo a b1c) | se BC+PPO > `b1_agentes1`, vira candidato a campeão |
| `b3_selfplay` | Contra quem treinar: continuar contra a IA 0,05 (controle) ou a liga (self-play + template + IA)? (5 variações em `adiadas/`) | 2 | 100–200M (pela curva do `b1c_1para1`) | campeão | o vencedor do **torneio entre snapshots** (não a recompensa) |
| `b3b_adversarios` | Depois da liga (07/11): a IA em 4 dificuldades (e uma liga com pouco self-play) melhora o time em geral, sem especializar na nossa família? | 3 | 100M | o melhor 1→4 | quem melhorar contra a IA 1,0 sem perder para o ponto de partida na arena |
| `b4_destilacao` | Imitar quem nos vence (07/11): os 9 do GRF MARL vencem a s3. Destilar o `GKBug_v0` (bug do goleiro) e o `PassingMain_v2` (passes) com DAgger e alvos suaves, e depois PPO com KL para o professor, espelho e liga com GRF MARL | 4 | 50M + 100M | do zero (aluno) | subir no torneio contra o GRF MARL sem perder para o template |
| `b3c_espelho` | O espelho (07/11): a s3 decorou um flanco da IA (espelhada, cai de +5,39 para −0,59 contra a IA 1,0). Metade das partidas com o campo espelhado ensina a achar o lado fraco? Controle: os braços da `b3b` | 2 | 100M | o 1→4 s3 | o pior dos dois lados contra a IA 1,0 sobe, sem perder na arena (s3, template, GRF MARL) |
| `b4_mundo` | **Adiada** (`adiadas/`). Por que o MPC piorou no Mac: modelo ou valor? (oráculo = simulador como modelo; margem conservadora; modelo residual). Só 4 jogadores: usa o `b1_gamma997`. Pergunta do relatório | 6 CPU | — | b1 | se o oráculo ganhar, investir em modelo melhor (ou destilar); se não, em crítico melhor |
| `b5_estilos` | **Adiada** (`adiadas/`), volta se a liga da `b3` vencer. Especialistas como sparrings: defensor e atacante (com uma rodada de coevolução) e um principal treinado contra eles, comparado com um controle sem eles | 6 | 100–200M | campeão | o principal, se vencer o controle, o campeão anterior e o template |
| **gerações** (`geracoes.yml`) | O self-play que "vai sempre melhorando": candidatos a partir do campeão contra todos os campeões anteriores (+ especialistas, template, IA); promove só quem vence o campeão com IC 95% > 0 sem piorar contra os anteriores, o template e a IA | 2 por geração | 50M | campeão; só se a liga da `b3` vencer o controle | um campeão novo por geração; para após 3 gerações sem promoção |

**Campeão:** depois da `b1c` (e da `b2`), copie o melhor `.pt` para `runs/campeao.pt`. Os runs de
`b3` e `b5` têm `requer: [runs/campeao.pt]` e esperam por ele, e o ciclo de gerações parte dele
(`campeao_inicial` em `geracoes.yml`). No Mac, hoje, `runs/campeao.pt` é o v0 (provisório, 4
jogadores). **Os runs que partem de um checkpoint controlam os mesmos jogadores que ele:** sem
`agentes` no YAML, o lançador lê o número do `init`; nas gerações, os candidatos herdam o do campeão.

**`baterias/adiadas/`:** o que não é crucial agora e só roda se um resultado pedir (revisão de
03/11): o resto da `b1`, a `b1b` a reescrever, imitar a IA, as variações de self-play, os
especialistas (`b5`) e o modelo de mundo (`b4`). Cada arquivo diz por quê e quando retomar. Para
retomar, lance o arquivo de lá: o lançador grava em `runs/<bateria>/` pelo nome de dentro do YAML,
ao lado dos runs que já rodaram. O `shaping_potencial.yml` precisa de código antes (o termo
`r_potencial`). O `tatica_estatua.md` guarda uma ideia de submissão, não de treino: jogar normal e,
ganhando, segurar a bola parada (a IA e os agentes treinados só contra ela não vão buscar).

**Critério de "melhor":** saldo contra a IA 0,05 e contra o template no cuju, **no fim do run**
(colunas `saldo×IA fim` e `saldo×template fim` do `resumir`), **confirmado na arena**
(`avaliar_arena.sh`) para os finalistas. Não use o `saldo×IA melhor` para escolher: é o máximo de
várias avaliações ruidosas e infla o número (o +1,00 do v0 virou −0,07 na arena). A avaliação de 64
partidas tem erro-padrão de ~0,1–0,2 gol. Diferença menor que isso não é diferença.

## Orçamento (estimativa até a b0 medir)

O cuju cru faz 22,7 mil passos/s com 4.096 ambientes na 4090 (medido pelo autor). No M4, o nosso
treino completo rendeu ~45% da vazão crua com 64 minibatches (~7,5 mil de ~16,4 mil). Supondo o mesmo na GPU, são
**~10 mil passos/s, ou ~35M passos/hora por processo** (na GPU o update deve pesar menos que na CPU — a b0 mede). Dois processos por GPU dividem a placa.

- b1 (19 × 100M = 1,9B passos): **~54 GPU-hora**. Com 4 máquinas e 2 runs por GPU, ~6–12 h, conforme
  quanto dois processos dividindo a placa rendem (a b0 mede).
- b1c (8 × 100M): ~18 GPU-hora numa 5070 Ti.
- b2 (2 × 100M na GPU + imitação na CPU): ~5 GPU-hora.
- b3 (2 × 100–200M): ~5–9 GPU-hora.
- b5, adiada (4 × 100M + 2 × 200M = 0,8B): ~18 GPU-hora; ~14 sem a coevolução.
- Gerações: ~100M por geração (2 candidatos de 50M) + portão: ~3 GPU-hora por geração.

Esses números supõem a vazão por processo acima. Se a b0 medir o dobro, tudo cai pela metade.

**Medido na RTX 5070 Ti** (`b0_infra_5070ti`, 02/11; `relatorio/dados/b0_infra_5070ti/vazao.csv`): o
treino com 4.096 × 64 faz **14,7 mil passos/s**, 88% da vazão crua (o update pesa pouco na GPU).
Um run de 100M leva ~1,9 h de treino, mais 8 min de `escalonar` e ~20–40 min de avaliações na CPU:
**~2,5 h**. Cabe 1 processo por placa de 16 GB (8,6 GiB no pico). A b1 inteira dá ~48 GPU-hora numa
5070 Ti. Na 4090, a b0 dela mede de novo; atenção à memória com 2 processos por placa (~8,9 GiB
de reserva do cuju + ~2,7 GiB de lote e rede cada, perto dos 24 GB).

**Panorama (03/11).** Só o crucial fica na fila: o que decide o agente final ou responde uma
pergunta do relatório. O que só vale dependendo dos resultados está em `adiadas/`. Com a vazão medida
na 5070 Ti (2,3 h a cada 100M), nas duas placas:

1. `b1c_um_jogador`: os 6 primeiros runs, em 3 rodadas (~7 h), decidem 1 × 4 jogadores. A 4ª rodada
   (`b1c_agentes2`, `b1c_gamma997`) é opcional: se a fila precisar das placas, pare depois da 3ª.
2. Escolher o campeão (`runs/campeao.pt`), no Mac: os 3 braços de 200M da `b1c` em confronto direto,
   40+ partidas contra o template na arena e a varredura de dificuldade.
3. `b2_imitacao` (2 imitações na CPU + 2 PPO, ~2,3 h) e `b3_selfplay` (controle × liga, ~2,3 ou 4,6 h
   conforme a curva do `b1c_1para1`). A `b2` não depende do campeão: pode entrar no lugar da 4ª rodada
   da `b1c`.
4. Se a liga vencer o controle, o ciclo de gerações (~1,3 h por geração); a `b5` e as variações de
   self-play voltam se ainda houver tempo.
5. Nas 4090, quando chegarem: a `b0`, a `b1b` reescrita (3 seeds da receita final e do PPO padrão; a
   4ª e a 5ª só se as 3 ficarem a mais de ~0,5 gol uma da outra contra o template) e os braços da `b1`
   refeitos com a receita vencedora.

## Como lançar

```bash
# na máquina remota, uma vez
bash remoto/setup.sh

# cada bateria dentro de um tmux (sobrevive à queda do SSH)
tmux new -s b1
source .venv/bin/activate
python -m baterias.lancar baterias/b1_ppo.yml --gpus 0 --por-gpu 2            # 1 GPU, 2 runs por vez
python -m baterias.lancar baterias/b1_ppo.yml --gpus 0 1 2 3 --por-gpu 2      # máquina com 4 GPUs
python -m baterias.lancar baterias/b2_imitacao.yml --gpus 0 --cpu-paralelos 1 # imitação na CPU + PPO na GPU
python -m baterias.lancar baterias/b1_ppo.yml --somente b1_ref b1_gamma997    # só alguns
python -m baterias.lancar baterias/b1_ppo.yml --dry-run                       # só imprime os comandos
```

**Custo fixo por run:** antes do primeiro update o `ppo.py` joga uma partida inteira para
escalonar o lote (sem isso as 4.096 partidas começam e terminam juntas e cada rollout veria uma
única fase do jogo). Na 4090 isso deve custar ~9 min (3.001 passos × 4.096 ambientes), ~8% de um
run de 100M passos. Para runs curtos, use `--set escalonar=false`.

Relançar o mesmo comando **retoma**: runs com `resumo.json` são pulados, e um run de PPO
interrompido continua do último `retomada.pt` (pesos, otimizador, pool e contadores, salvos a cada
`ckpt_cada` updates; ~5M passos na `gpu_base`). O lote do cuju é reescalonado na retomada, então
ela não é bit a bit.

**Memória da 4090:** cada processo do cuju reserva ~8,9 GiB só para os kernels, mais ~0,37 MiB
por ambiente. Com 4.096 ambientes cabem 2 processos por GPU (~2 × 10,4 GiB), e com 8.192 ou mais,
1. Se a máquina for compartilhada com outros alunos, use `--por-gpu 1`.

## Acompanhar e comparar

```bash
tail -f runs/b1_ppo/logs/b1_ref_s1.log                 # progresso e avaliações periódicas
cat runs/b1_ppo/status.json                            # estado de cada run
python -m baterias.resumir runs/b1_ppo --diario   # tabela em relatorio/dados/b1_ppo/ + rascunho curto no DIARIO
```

**Ciclo de gerações:**

```bash
python -m baterias.geracoes baterias/geracoes.yml --gpus 0 1 --por-gpu 2 --diario
cat runs/geracoes/liga/RELATORIO.md            # campeões, candidatos, IC de cada confronto, motivos
python -m baterias.geracoes baterias/geracoes.yml --so-portao   # refaz só a avaliação da geração atual
python -m baterias.geracoes baterias/teste_geracoes.yml --gpus cpu   # teste de fumaça (~2 min, CPU)
```

Cada geração é uma "bateria" própria em `runs/geracoes/liga/gNNN/` (com `hipotese.json`, CSVs e
`portao.json`), e o estado do ciclo fica em `estado.json`: rodar o mesmo comando retoma.

Com `wandb: true` (padrão em `gpu_base.yml`) e o `.env` na raiz, as curvas vão para o projeto
`gfootball-projeto` da entity `fredrelvas-ceia`. Sem internet, o `ppo.py` segue só com CSV.

## Levar os finalistas para a arena (no Mac)

```bash
rsync -av --include='*/' --include='*.csv' --include='*.json' --include='*.yml' --include='melhor.pt' \
      --include='final.pt' --exclude='*' rl4090:anticuju/runs/b1_ppo/ runs/b1_ppo/
bash baterias/avaliar_arena.sh b1 runs/b1_ppo/b1_ref_s1/final.pt runs/b1_ppo/b1_gamma997_s1/final.pt
```

Isso exporta cada `.pt` para uma submissão (com probe e anticongelamento), roda o `arena.check`,
joga 10 partidas contra a IA no **GRF real** e um torneio com 20 partidas por par entre eles, o
template e as âncoras. Use o `final.pt` (o `melhor.pt` tem viés de seleção). Uma partida tem ~9 gols
e desvio de ~3 gols no saldo: para os finalistas, jogue 40+ partidas contra o template
(`docker compose run --rm arena python -m arena.match teams/<nome> experimentos/adversarios/template -n 40`) e confronte os
candidatos entre si no cuju (`python -m treino.avaliacao A.pt --adversario B.pt --confronto`).

**Baselines de dificuldade** (o fim da seção 3 do relatório): a arena só joga contra a IA 0,05, então
a varredura roda no cuju, que é o GRF bit a bit, com o anticongelamento da submissão (~1 min por agente):

```bash
python -m treino.avaliacao runs/<run>/final.pt --parado-max 30 --dificuldade 0.05 0.3 0.6 0.95 1.0 --json <saida>.json
```

Só a IA do adversário fica mais forte; os nossos jogadores de IA continuam em 0,05, como no torneio.

## Hipóteses ainda sem código (próximas baterias)

- **`b6_jogadores`: jogadores especializados** (ideia do Fred, 02/11). Hoje os 4 jogadores usam a
  **mesma rede**; cada um vê o campo inteiro e quem ele é, recebe a mesma recompensa do time, e a
  coordenação tem de surgir sozinha. O v0 sugere que ela não surgiu: 0,1 passe por partida, "time de
  chutador solitário", e o template com 4 jogadores vira enxame (+0,78 contra +2,73 com 1). Pergunta:
  dar a cada jogador um papel (defensor, atacante) faz o time jogar melhor? É a contraparte da `b5`,
  que especializa o **time inteiro** (time defensor e time atacante como sparrings); a `b6`
  especializa **dentro** do nosso time. Braços, todos a partir do campeão e com o mesmo orçamento:
  - `b6_controle`: rede compartilhada (o que temos);
  - `b6_papel`: rede compartilhada + o papel como entrada (2 zagueiros, 2 atacantes, fixos por jogador;
    o próprio cenário já tem esses papéis: j1 meia direita e j2 centroavante, j3 lateral e j4 zagueiro);
  - `b6_papel_sorteado`: idem, mas a **formação é sorteada a cada partida** (1+3, 2+2, 3+1). Só assim
    a formação vira um botão que dá para trocar depois sem treinar de novo (ex.: 3 zagueiros + 1
    atacante para um time mais defensivo, ou trocar no meio do jogo pelo placar e pelo relógio, que
    já estão na observação). Uma rede treinada só em 2+2 e montada em 3+1 vê situações que nunca viu
    (zagueiros sem saber dividir a zona entre três, atacante sem o parceiro que esperava);
  - `b6_cabecas`: tronco compartilhado + uma "cabeça" de saída por jogador;
  - `b6_redes`: 4 redes independentes, uma por jogador, cada uma começando como cópia do campeão
    (começa igual à rede compartilhada e se especializa; sem isso cada rede teria 1/4 dos dados).

  Falta de código: (1) a rede por jogador em `treino/rede.py`, escolhendo a rede pelo **jogador
  ativo** (one-hot 97–107), nunca pela posição na lista (o motor pode trocar os slots); (2) a
  exportação de 4 conjuntos de pesos em `treino/exportar.py`; (3) o sorteio da formação no
  `treino/ambiente.py`. **Já feito (02/11):** as métricas de papel e de enxame em
  `treino/avaliacao.py` (posição média de cada jogador, quantos estão perto da bola, distância entre
  companheiros, passes que saem do pé e quantos chegam), medidas em todo run desde a `b0`. Avaliação extra, sem custo de treino: cada modelo da `b6`
  jogando em 1+3, 2+2 e 3+1 (mostra se a formação é um botão de verdade). Critério: saldo contra a IA, o template e o campeão, e as
  métricas mostrando papéis diferentes de verdade (senão o ganho não veio da especialização).
- **Observação com os companheiros (`obs_v3`):** a `obs_v2` dá bola, gol e adversário mais próximo
  **relativos a mim**, mas não os companheiros: para passar a bola, a rede ainda tem de calcular onde
  eles estão em relação a mim a partir das posições absolutas. Acrescentar os 3 companheiros relativos
  (e se cada um está livre de marcação). Combina com a `b6`.
- **Exploradores (AlphaStar):** agentes treinados só para achar falhas no campeão atual. O pool de
  adversários fixos (`pool_fixos`) e as gerações já dão a estrutura; falta a receita do explorador.
  *Estado (10/11): feito.* Os exploiters da `b4b_fase2` e o `b4c_exploiter` (contra o `my_team`, no job 231);
  o do aluno do passe não achou buraco, o do aluno do GKBug achou (DIARIO, 09/11).
- **Sorteio de adversários por dificuldade (PFSP, AlphaStar):** hoje a liga usa frações fixas (40%
  self-play, 25% template, 25% IA, 5% estátuas, 5% aleatório) e o pool sorteia por igual. Proposta do
  Fred (05/11): sortear cada adversário com peso **(1 − p)^k, k = 3**, em que p é a nossa taxa de vitória
  contra ele (empate = 0,5). Assim, joga-se mais contra quem ainda nos vence. Motivo observado: a
  `b3_liga_s1` faz +8,6 contra o template, que ocupou 25% do treino, mas só +3,6 contra a IA (DIARIO, 05/11).
  Notas para implementar:
  - p vem dos resultados das próprias partidas de treino (média móvel por adversário), sem custo extra;
  - um **piso** por adversário (ex.: 5%), porque com p ≈ 1 o peso vai a zero e o time esquece como vencer a IA;
  - no cuju, o tipo de adversário é fixo por ambiente do lote (bundles diferentes), então as frações
    teriam de ser refeitas a cada N updates. Dentro do pool de snapshots, dá para sortear a cada partida;
  - k entra como hiperparâmetro (k = 3 de partida); comparar com as frações fixas da `b3_liga_s1` no
    mesmo orçamento;
  - **risco de ciclo** (Fred, 05/11): a rede vira especialista contra quem está sendo sorteado, esquece
    os outros, e o sorteio fica oscilando. Já vimos não transitividade (DIARIO, 03/11). Defesas: o piso;
    p com média lenta e frações refeitas com pouca frequência; todos os snapshots antigos no pool, não só
    os recentes; só metade do lote por PFSP e a outra metade com frações fixas (como a liga do
    AlphaStar); e, como alarme, as curvas de avaliação por adversário (IA, template, estátuas,
    snapshots): uma subindo enquanto outra cai é o ciclo. O portão das gerações (não perder para nenhum
    campeão anterior) pega o esquecimento antes da promoção.
- **Crítico centralizado (MAPPO) e recompensa de time:** hoje cada agente tem seu valor (IPPO). Como a
  `simple115v2` já vê o campo inteiro, a diferença deve ser pequena, mas é barata de testar.
- **Memória (LSTM ou pilha de 4 observações):** o GRF tem inércia e animações que a observação de um
  passo não mostra. Notas de 05/11:
  - a pilha é o caminho barato: os quadros anteriores entram como entradas novas com peso zero, então a
    rede começa jogando igual ao campeão (mesmo truque de uma `obs_v3`);
  - a LSTM pede PPO com sequências (o estado oculto guardado no rollout) e, na submissão, estado entre
    chamadas do `act` (zerado no `reset`); conferir se o probe do verificador reproduz um agente com
    memória.
  *Estado (10/11): implementada* como médias móveis de sinais do adversário em 6 escalas, mais uma cabeça
  que adivinha o adversário (`treino/memoria.py`). O probe reproduz um agente com memória (3200/3200). O
  braço `b4c_memoria` está no job 231 (DIARIO, 10/11).
- **Política por entidades (atenção sobre jogadores e bola):** em vez de um vetor fixo, cada jogador e a
  bola viram um "token", e a rede aprende as relações (quem está mais perto, quem está livre). É a
  arquitetura que mais combina com o problema do enxame; combina com a `b6` e a `obs_v3`.
- **Destilar o MPC-oráculo na política (iteração de especialista, estilo AlphaZero). É a de maior
  valor esperado.** No Mac, o MPC com o simulador como modelo (H=16) levou a política B de +0,56 para
  +1,06 nas mesmas 32 partidas. O oráculo não cabe na arena (22–37 ms por decisão, e a arena não tem o
  cuju), mas as escolhas dele podem virar alvo de treino da rede. O loop: jogar com o MPC-oráculo na
  GPU, gravar (obs, ação escolhida), BC/KL da política em direção a essas escolhas, repetir.
  *Estado (10/11): testada, não entrou.* Uma iteração no Mac (`treino/destila_plano.py`): a rede reproduz só 3%
  das trocas do planejador e empata com o `my_team` na arena (DIARIO, 10/11).
- **Pré-treino com RL offline antes do PPO** (ideia do Fred, 10/11).
  - **O que temos hoje:** o pré-treino é imitação de um professor só (50M de DAgger do PassingMain_v2) e, depois,
    PPO com KL fixo para ele. A imitação copia o professor inteiro, erros incluídos, e não usa a recompensa.
  - **A proposta:** aprender de um conjunto de partidas já jogadas, com a recompensa, uma política que pode ser
    melhor que cada time dos dados, juntando o que cada um faz de melhor. Ela vira o ponto de partida do PPO.
  - **Os dados:** gerados no cuju, que é barato (~20 mil passos/s), com vários times jogando entre si.
    - Times: os 9 do GRF MARL (a `PoliticaGRF` joga dos dois lados), o template, as nossas redes e a IA em
      várias dificuldades.
    - Uma parte das partidas com ruído (ε), para os dados terem ações fora do que cada time faria.
    - Guardar obs_v2, ação, recompensa do treino (gol e checkpoints) e fim de partida, dos dois lados. Com 10M
      transições em float16 são ~3 GB.
  - **O algoritmo:** IQL (Kostrikov et al., 2021).
    - Q e V por regressão de expectil, sem avaliar ações que não estão nos dados.
    - A política sai de uma regressão ponderada pela vantagem (AWR) e é a mesma MLP do `AtorCritico`.
    - Alternativas: CQL discreto (Kumar et al., 2020) e Cal-QL (Nakamoto et al., 2023), feito para o ajuste
      online depois do offline.
  - **A ponte para o PPO:** o ator offline vira o `init` e o V do IQL inicia o crítico. O V do IQL é otimista
    (expectil), então o `aquecer_critico` corrige. Depois vem a fase online da receita atual (100M com KL fixo,
    aqui para a política offline).
  - **Os braços,** com o mesmo orçamento online:
    - `b5_offline_iql`: pré-treino IQL e 100M de PPO;
    - `b5_offline_bc`: imitação simples dos mesmos dados. Sem ele não dá para saber se o ganho veio do RL offline
      ou só de dados mais variados que um professor;
    - controle: destilação do PassingMain_v2 e KL fixo (as seeds 1 a 5 da `b4b`/`b4c`).
  - **Critérios:**
    - a política offline pura contra os 9 e a IA no cuju, antes de qualquer PPO;
    - depois do PPO, o torneio da arena contra o GRF MARL e o confronto com o `my_team`.
  - **Riscos:**
    - horizonte longo (3000 passos, γ = 0,993) com recompensa esparsa deixa o TD offline instável; usar
      retornos de n passos ou de Monte Carlo como alvo auxiliar;
    - times fortes quase não perdem a bola, então os dados mostram pouco do que não fazer (daí o ruído);
    - o V otimista do IQL pode atrapalhar o começo do PPO.
  - **Falta de código:**
    - o gerador dos dados (`treino/offline.py coleta`);
    - o IQL discreto (Q duplo, V e ator AWR);
    - a conversão para `AtorCritico`;
    - o braço na bateria.
  - **Custo estimado:** ~20 min de coleta, ~1 h de IQL e ~3 h de PPO por braço na 4090.
- **Modelo de mundo aprendido, além do MPC:** (a) ensemble com incerteza, para não trocar a ação onde o
  modelo não sabe (a falha observada); (b) treino com perda em vários passos; (c) dados com mais
  diversidade de ação (chutes e passes); (d) modelo por entidades (transformer sobre jogadores e bola);
  (e) Dyna/MBPO só depois que o MPC com o modelo aprendido parar de piorar a política.