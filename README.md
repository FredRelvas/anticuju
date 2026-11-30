# anticuju — projeto final de RL: Google Research Football 5 contra 5

Projeto do semestre da disciplina de Aprendizado por Reforço (BIA, 6º período). Equipe de 4.
Este repositório é autocontido: tudo o que o projeto usa está aqui.
Duas entregas:

1. **Um agente** (a pasta `my_team/`) que joga um torneio todos contra todos com as outras equipes,
   no cenário `5_vs_5` do Google Research Football (GRF). Só entra no torneio se o verificador do
   professor (`arena.check`) disser `PASS`.
2. **Um relatório** com a modelagem, o pipeline de treino reproduzível e **todos** os experimentos,
   inclusive os que não deram certo, cada resultado com dado e cada decisão com motivo observado.

Os documentos do professor para esta atividade (versão de 20/10/2026, o mesmo commit da arena
que usamos):

- [Enunciado](https://github.com/BrunoBSM/t-zero-learning/blob/6729aa1cf97aebd7be3b774b0462755210f247f3/assignments/gfootball.md): as duas entregas e o que o relatório cobra.
- [Ambiente GRF](https://github.com/BrunoBSM/t-zero-learning/blob/6729aa1cf97aebd7be3b774b0462755210f247f3/docs/gfootball-environment.md): cenários, observações, ações, recompensas.
- [Arena](https://github.com/BrunoBSM/t-zero-learning/blob/6729aa1cf97aebd7be3b774b0462755210f247f3/docs/arena.md) e [regras](https://github.com/BrunoBSM/t-zero-learning/blob/6729aa1cf97aebd7be3b774b0462755210f247f3/arena/rules.py): verificador, partidas, torneio, limites.

## A ideia em uma figura

```
  treino (rápido)                          avaliação oficial (fiel ao torneio)
  ───────────────                          ───────────────────────────────────
  cuju: o GRF reimplementado em lote  ──►  exportar (numpy + probe)  ──►  arena do professor
  CPU do Mac / RTX 4090 via SSH            treino/exportar.py              GRF real, no Docker
  treino/, configs/cuju/, baterias/                                         arena.check / match / tournament
```

O [cuju](https://github.com/AndreKoraleski/cuju) roda o **mesmo jogo** do GRF, bit a bit, mas com
milhares de partidas por vez: 6,5× mais rápido por núcleo de CPU, e muito mais na GPU. Treinamos
nele. A medida que vale é sempre a arena com o GRF real.

## Onde estamos

**Estado em 12/11/2026** (o detalhe de cada item está no índice do [`experimentos/DIARIO.md`](experimentos/DIARIO.md)):

- **Submissão:** o time se chama **DFDMv2**: DFDM são as iniciais dos quatro membros, e o v2 o diferencia do b11 que foi
  ao torneio amistoso como DFDM. Desde 29/11, o `my_team/` é o
  **`r10_de_sopa`**, do Daniel ([`baterias/r10_geracao.yml`](baterias/r10_geracao.yml)): a média dos pesos de quatro
  continuações do b11 e mais 1,5B passos com a receita do r8. Vence o r8 por +0,41 [+0,27, +0,55] no cuju, em 512
  partidas, empata com ele na arena em 60, +0,07 [−0,33, +0,46], e vence o Omega em 20 de 20 na arena
  (`relatorio/dados/r10_geracao/`). De 25/11 a 29/11 foi o **`r8_jogada02`**, o b11 com mais 1,5B passos, o passe curto e
  o gol de jogada, e de 20/11 a 25/11 o **treino longo com γ = 0,997** (`b11_longo_gamma997`).
- **Rodada 3 da liga** ([`baterias/b8d_liga_r3.yml`](baterias/b8d_liga_r3.yml)): sem KL para o PassingMain_v2, as
  ações iguais às dele caem de 42% para 16%, mas o time piora contra tudo (−1,43 contra M2). Não passa no portão.
- **Exploiters da rodada 2** (conta do Daniel, [`baterias/b8c_exploiters_r2.yml`](baterias/b8c_exploiters_r2.yml)):
  nenhum acha buraco em M2; o do currículo (`b8c_cur3`) empata com ele.
- **Rodada 4** ([`baterias/b8e_liga_r4.yml`](baterias/b8e_liga_r4.yml)): o meio-termo, KL 0,02, com o `b8c_cur3` no
  pool. Passa no portão e vira o `my_team`, mas o estilo quase não mexe (39% contra 42%).
- **Cada job do lab termina com o resultado completo:** primeiro o treino na GPU. Depois, na CPU:
  - o torneio no cuju, com o veredito do portão (`portao.md`);
  - a exportação conferida;
  - os exploiters contra o campeão.

  No Mac fica só o `arena.check` de quem virar `my_team`.
- **Vício e estilo:** o objetivo é um estilo próprio, sem ficar viciado em vencer só o GRF MARL ou só o Omega. O
  torneio no cuju ([`experimentos/scripts/torneio_cuju.py`](experimentos/scripts/torneio_cuju.py)) mede as duas
  coisas:
  - o saldo contra redes reservadas, que nunca entram no treino;
  - a fração de ações iguais às do PassingMain_v2, do GKBug_v0 e do Omega.
- **Parado:** a rede grande ([`baterias/b5_grande.yml`](baterias/b5_grande.yml)) joga no nível da geração 2 e não
  melhora com mais treino; a memória da partida e o treino contra o Omega sozinho não acrescentaram.
- **O modelo do André** (Omega Student, outra equipe) fica fora do git: copie a pasta `teams/omega_aluno` à mão (o
  Fred tem o zip).
- **Próximas ideias:** [`baterias/README.md`](baterias/README.md), seção "Hipóteses ainda sem código" (inclui o
  pré-treino com RL offline).
- **Para quem chega:**
  1. leia o índice do diário;
  2. para mandar job nas 4090, siga [`remoto/README.md`](remoto/README.md) (LAB150, 1 job por conta). Na primeira
     vez:
     - clone e `bash remoto/lab150/instalar.sh`;
     - `python experimentos/adversarios/grf_marl/montar.py` (os 9 times do GRF MARL em `teams/`);
     - `sbatch remoto/lab150/checar.sbatch`.

**Estado de 01/11/2026 (preparação).**

O relatório da fase de preparação é **[`relatorio/RELATORIO_PREPARACAO.md`](relatorio/RELATORIO_PREPARACAO.md)**.
Leia o resumo (§0) antes de qualquer coisa.

**Para acompanhar os treinos ao vivo:** as curvas de todos os runs das 4090 vão para o W&B, num
projeto público (qualquer um vê, sem login), agrupadas por bateria e com a hipótese de cada run:
**[wandb.ai/fredrelvas-ceia/gfootball-projeto](https://wandb.ai/fredrelvas-ceia/gfootball-projeto)**.
Para saber o que filtrar e como ler cada gráfico, veja a colinha
[`experimentos/WANDB.md`](experimentos/WANDB.md). O projeto é público só para facilitar a
visualização dentro da equipe: as configs e as hipóteses de cada run ficam visíveis lá, então **não
divulgue o link fora do grupo**.

Em uma tabela:

| Agente | Contra a IA do jogo (GRF real) | Torneio local (rating) |
|---|---|---|
| **Template scripted** (`experimentos/adversarios/template/`: corre para a bola, conduz, chuta perto) | saldo +1,83 por partida (6 partidas) | **1416** |
| **v0** = B: imitação da IA do GRF + PPO (25M passos, ~1 h de CPU) | 11V 7E 12D em 30 partidas (57–59); contra o template: 0V 10D (34–75) | 1023 |
| A: PPO do zero (25M passos) | 0V 7E 3D (1–5) | 891 |

Para ver como o v0 joga, há o vídeo de uma partida no [fim deste README](#resultados-iniciais-em-vídeo).

**Desde a tarde de 12/11, o `my_team/` é o `b8_principal_r2`** (liga, rodada 2: KL 0,05 e peso 3 para o defense_v3 e o Omega; DIARIO de 12/11). **Na manhã de 12/11, foi o `b8_principal_r1`** (liga com exploiters, rodada 1): mais 100M a partir da geração 2, com os nossos melhores e dois exploiters no pool, 30% do lote contra o GRF MARL, 10% contra o Omega e KL 0,1 para o PassingMain_v2 (DIARIO de 12/11). **De 09/11 a 12/11, o `my_team/` foi o `b4b_kl_fixo_s2`**: o aluno do PassingMain_v2 (seed 2) com mais 100M de
PPO e um KL 0,2 fixo para o professor. No lote, metade das partidas é contra os 9 do GRF MARL, 30% self-play, 10%
template e 10% IA 0,05. No torneio contra o GRF MARL é o 1º de 37 participantes (rating 1360) e o primeiro dos
nossos que não perde de nenhum dos 9 (vence 8 e empata com o GKBug_v0). Contra o aluno de origem, empata
(`relatorio/arena/b4b/`, `relatorio/arena/grf_marl/`, DIARIO de 09/11). **De 08/11 a 09/11, o `my_team/` foi o aluno
do PassingMain_v2** (`b4_dest_passe`): uma rede com a `obs_v2` que imita, por destilação (50M passos, DAgger), uma
das políticas públicas do GRF MARL (github.com/jidiai/GRF_MARL, treinadas com MAPPO). O relatório tem de dizer que o
agente imita um modelo público. **Na tarde de 08/11, o `my_team/` foi a liga** (`b3_liga_s1`): a receita v2 e mais 100M de liga controlando os 4
jogadores (40% self-play, 25% template, 25% IA, 10% estátuas e aleatório). Na arena, ela vence a s3 por
+8,65 e o template por +9,95 gols por partida. Contra as 9 políticas do GRF MARL, é a melhor das nossas:
rating 1053, contra 880 da s3 (`relatorio/arena/b3b/`, `relatorio/arena/grf_marl/`, DIARIO de 07/11).
A s3 tinha sido escolhida por ser robusta contra a IA forte, mas essa vantagem era um flanco decorado (o
espelho, DIARIO de 07/11). **De 05/11 a 08/11, o `my_team/` foi o 1→4:** imitar o template com a `obs_v2`, 100M de PPO controlando 1
jogador e mais 100M controlando os 4. Na seed 1, ele venceu o campeão anterior (a receita v2 com 1
jogador, no `my_team/` desde 04/11) por **+3,80 gols por partida** na arena. Com 5 seeds, desde 07/11 o
`my_team/` foi a **seed 3**: a melhor contra a IA na dificuldade máxima (+5,39 por partida) e a 2ª do 1→4
no torneio, onde vence o template por +3,50 (`relatorio/arena/b2b/`, DIARIO de 07/11). A receita v2 sozinha já vencia o template por +3,02 ± 0,81 em 60 partidas (`relatorio/arena/campeao/`). A tabela acima
é da preparação (31/10). Um agente só substitui o `my_team/` quando vence o atual no torneio local. As hipóteses para chegar lá estão nas **baterias** (`baterias/`), que
vamos rodar nas RTX 4090 do professor.

## O plano

"IA 0,05" é a IA do próprio jogo na dificuldade 0,05, a do cenário do torneio: fraca e passiva. É a
referência fixa de dificuldade. Os adversários de verdade no torneio são os agentes das outras
equipes.

```
 1. QUANTOS JOGADORES      2. CAMPEÃO             3. DE ONDE PARTIR E          4. GERAÇÕES (se a liga ajudar)
 b1: PPO do zero (feito) ─► confronto direto,  ──► CONTRA QUEM TREINAR    ──► candidatos treinam a partir do campeão
 b1c: 1 ou 4 jogadores,     40+ partidas contra    b2: imitar o template      contra campeões anteriores + template + IA;
 com o mesmo treino         o template na arena,   e partir dele no PPO       portão: só promove quem VENCE o campeão
                            dificuldades da IA     b3: controle × liga        (IC 95%) sem piorar contra os anteriores,
                            = CAMPEÃO                                         o template e a IA ─► novo campeão ─► repete
 adiadas (baterias/adiadas/): rodam só se um resultado pedir — especialistas (b5), modelo de mundo (b4), variações de b1/b2/b3
 marcos: os campeões vão para a ARENA (GRF original) no Mac; o my_team/ só muda se o campeão vencer o template
```

1. **Quantos jogadores** (`b1_ppo`, `b1c_um_jogador`): runs de 100M passos contra a IA. A `b1` mostrou
   que controlar 1 jogador aprende a chutar e empata com o template, mas perde de um agente de 4 no
   confronto direto. A `b1c` decide com o mesmo treino (1→1, 1→4, 4→4, 200M cada) e confirma com seeds.
2. **Campeão** (`runs/campeao.pt`): confronto direto entre os finalistas, 40+ partidas contra o
   template na arena e a varredura de dificuldade da IA.
3. **De onde partir e contra quem treinar** (`b2_imitacao`, `b3_selfplay`): imitar o template e
   partir dele no PPO; continuar contra a IA (controle) ou treinar contra uma liga (self-play +
   template + IA).
4. **Gerações** (`python -m baterias.geracoes baterias/geracoes.yml`), se a liga da `b3` vencer o
   controle: o ciclo que "vai sempre melhorando". A cada geração, candidatos treinam a partir do campeão atual contra todos os campeões
   anteriores. Um candidato só é promovido se **vencer o campeão atual** (intervalo de 95% acima de
   zero, partidas jogadas dos dois lados) sem perder para nenhum campeão anterior e sem piorar contra
   o template e a IA. Isso evita o defeito clássico do self-play: esquecer como vencer versões
   antigas. Também produz o que o relatório cobra: cada geração é uma fase com critério de passagem
   explícito, e o agente final é comparado com as próprias versões anteriores.

Detalhes, orçamento em GPU-horas e prioridades estão em [`baterias/README.md`](baterias/README.md).

### O que fica registrado (para saber o que testamos e repetir ou descartar)

Cada run grava em `runs/<bateria>/<run>/`:

| Arquivo | O que tem |
|---|---|
| `hipotese.json` | o que o run testa, de que bateria veio e quais mudanças |
| `config.yml` | todos os hiperparâmetros |
| `meta.json` | o commit do git (e se havia mudança não commitada), a máquina, a GPU e as versões |
| `progresso.csv` | as curvas de treino |
| `avaliacao.csv` | placar **e comportamento** a cada avaliação, contra a IA, o template e os rivais: posse de cada time e da bola sem dono (em voo, dividida, solta), disputa física, pressão sobre a posse de cada lado, trocas de posse, duração média das posses, bola parada nos pés do adversário, território, chutes e passes; e **jogo de time**: enxame (quantos correm para a bola), distância entre companheiros, posição média de cada jogador e passes certos |
| checkpoints | os `.pt` |

No W&B (público) os runs ficam agrupados por bateria, com a hipótese nas notas.

Para consolidar:

- `python -m baterias.resumir runs/<bateria> --diario` monta a tabela comparativa da bateria em
  `relatorio/dados/<bateria>/` (versionada) e escreve um rascunho curto no diário, com a linha do
  índice. Os números que decidem e a decisão são preenchidos por quem analisou.
- O ciclo de gerações mantém `runs/geracoes/<nome>/RELATORIO.md` com a história de promoções e os
  motivos de cada reprovação.

## Organização

| Pasta | O que tem |
|---|---|
| `treino/` | o nosso código: PPO, ambiente, imitação, modelo de mundo, avaliação, exportação (ver `treino/LEIAME.md`) |
| `configs/cuju/` | configs do treino: baselines de CPU e a base de GPU |
| `baterias/` | **as hipóteses para as 4090** em YAML, o lançador multi-GPU e a avaliação na arena (ver `baterias/README.md`) |
| `remoto/` | setup e roteiro das máquinas com 4090 via SSH |
| `experimentos/DIARIO.md` | **o diário de bordo.** Todo run, decisão ou experimento que deu errado entra aqui, com data, comando, tempo e números. O relatório é escrito a partir dele. Para ler rápido, o índice "Em uma tela" no topo |
| `experimentos/scripts/` | sondas e medições (vazão, professores, tempo estimado) |
| `relatorio/` | relatórios, figuras, resultados da arena e, em `relatorio/dados/`, os dados versionados por trás de cada resultado |
| `my_team/` | a submissão |
| `docker/`, `docker-compose.yml` | a imagem da arena (GRF original + verificador oficial) |
| `ferramentas/` | gráficos (SVG → PNG) e Markdown → PDF |
| `CLAUDE.md` | contexto completo do projeto (escrito para o Claude Code, mas útil para humanos: armadilhas, regras da arena) |
| `runs/`, `teams/`, `.venv/` | saídas de treino, submissões exportadas e venv: **não versionados** |

## Instalação

**Treino** (Mac ou Linux; Python 3.12 via [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/FredRelvas/anticuju.git && cd anticuju   # repositório privado: precisa ser colaborador
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-treino.txt
python -m cuju.check          # autoteste do cuju: tem que terminar em PASSED
python -m treino.testes       # a observação do treino == a da submissão, bit a bit
```

**Arena** (só para avaliar; precisa de Docker). A imagem é construída a partir deste repositório:
o motor original do GRF (o do torneio) mais o verificador oficial do professor, fixado num commit
(`docker/Dockerfile.arena`).

```bash
docker compose build arena                                   # ~4 min na primeira vez
docker compose run --rm arena python -m arena.check my_team  # tem que dizer PASS
```

## Comandos do dia a dia

```bash
source .venv/bin/activate
python -m treino.ppo --config configs/cuju/ppo_base.yml --set nome=meu_teste passos_totais=5000000
python -m treino.avaliacao runs/meu_teste/melhor.pt --partidas 64              # contra a IA, no cuju
python -m treino.exportar runs/meu_teste/melhor.pt --saida teams/meu_teste    # submissão + probe
docker compose run --rm arena python -m arena.check teams/meu_teste        # portão da entrega
bash baterias/avaliar_arena.sh rotulo runs/a/melhor.pt runs/b/melhor.pt        # check + partidas + torneio
python -m baterias.lancar baterias/b1_ppo.yml --dry-run                        # o que uma bateria rodaria
```

Cada run grava em `runs/<nome>/` a config, o `meta.json` (commit do git, máquina, GPU, versões),
as curvas em CSV e os checkpoints. Com `wandb: true` as curvas também vão para o W&B, num projeto
**público**: [wandb.ai/fredrelvas-ceia/gfootball-projeto](https://wandb.ai/fredrelvas-ceia/gfootball-projeto).

## Regras do grupo

1. **Todo experimento tem uma hipótese e entra no `experimentos/DIARIO.md`**, incluindo os que
   deram errado: o que motivou, o que rodou (comando, commit), quanto tempo levou, o que os números
   mostraram e a decisão. O enunciado cobra isso, e não dá para reconstruir no fim.
2. **Todo agente passa por `arena.check` antes de ser comparado.** O probe pega bugs de exportação
   que o treino não mostra.
3. **Tempo que vai para o relatório vem de run sozinho na máquina.** Runs em paralelo dividem a
   CPU/GPU e distorcem o relógio.
4. **Rode a partir de código commitado** sempre que possível. O `meta.json` marca o run como "sujo"
   se houver mudanças não commitadas.
5. **O `.env` (chave do W&B) nunca vai para o git.** `runs/` e `teams/` também não; os resultados que
   importam vão para o diário e para `relatorio/`.

## Máquinas com RTX 4090

O código chega às máquinas por `git clone`/`git pull`, as baterias rodam lá dentro de um `tmux`, e
os resultados voltam por `rsync`. O roteiro está em [`remoto/README.md`](remoto/README.md). A ordem
das baterias, o orçamento em GPU-horas e o critério de passagem estão em
[`baterias/README.md`](baterias/README.md).

## Resultados iniciais em vídeo

O v0 (imitação da IA do jogo + PPO, 25M passos, ~1 h de CPU) perdendo de **3–6 para o template** no
GRF original, o motor do torneio. O nosso time é o **FRQ** (azul-claro), que ataca para a direita. Dá
para ver o que os números mostram: ele chuta muito, quase não passa e não pressiona quem tem a bola.

[![Partida do v0 contra o template: clique para assistir no Google Drive](https://lh3.googleusercontent.com/d/1q6ic-ulKqAf4icHUumebbZAn-aknqcc_=w1000)](https://drive.google.com/file/d/1q6ic-ulKqAf4icHUumebbZAn-aknqcc_/view?usp=sharing)

*Clique na imagem para assistir no Google Drive.*
