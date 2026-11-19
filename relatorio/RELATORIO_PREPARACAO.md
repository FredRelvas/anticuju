# anticuju — relatório de preparação: baseline na CPU, imitação, modelo de mundo e baterias para as 4090

*31/10/2026. Trabalho feito pelo Claude a pedido do Fred, com o código em `treino/`, `baterias/`,
`experimentos/scripts/` e `remoto/`. Os números vêm de runs locais (Mac M4) registrados em
`experimentos/DIARIO.md`. Nada foi commitado.*

---

## 0. Resumo

- **Infraestrutura pronta.** O treino roda no **cuju** (GRF bit-exato em lote), com o mesmo código
  na CPU do Mac e nas 4090. A avaliação oficial é a arena com o GRF real. Toda exportação passa pelo
  `arena.check` com probe 100%. O probe pegou, logo de cara, um bug que teria passado silencioso.
- **Imitação do modelo padrão do Google.** A IA do jogo não expõe as ações que toma. Os rótulos foram
  inferidos por um **modelo de dinâmica inversa** (o método do VPT): 83% de acerto nas direções e
  quase nada nos chutes. O BC resultante (−0,91 contra a IA) não supera a própria IA, mas é um bom
  ponto de partida.
- **Dois baselines na CPU, 25M passos cada, ~1 h de computação cada:**
  - **A (PPO do zero):** estacionou entre −0,5 e −1 de saldo. Aprende a atacar, mas entrega a bola.
  - **B (BC da IA + PPO):** passou de zero aos 10M passos (26 min) e chegou a **+1,00** aos 23,6M.
  - No GRF real: **B 4V 3E 3D (23–21)** e **A 0V 7E 3D (1–5)** contra a IA.
- **"Por que não um PPO padrão?"** Três respostas medidas:
  1. Com o lote que o cuju permite, o PPO com hiperparâmetros de costume quase não atualiza a
     política (KL 0,001 por update).
  2. Corrigido isso, o PPO do zero estaciona abaixo de zero, e começar pela imitação muda o
     resultado.
  3. Os dois perdem feio para um **agente scriptado de 10 linhas** (o template): rating 1416 contra
     1023 do B no torneio. Parte disso é a **observação**: a `simple115v2` não diz onde está o
     *meu* jogador. Com 14 features egocêntricas (`obs_v2`), o BC do template sobe de 85% para 93% de
     acerto.
- **Quanto tempo:**

  | Meio | Vazão do treino | Tempo para 100M passos |
  |---|---|---|
  | M4 (medido) | ~7.200 passos/s | **~3,9 h** |
  | 4090 (estimado) | 10–23 mil passos/s | **1,2–2,8 h** |
  | GRF original, 1 processo | 568 passos/s | **~49 h** |

- **Modelos de mundo: a ideia vale, o nosso modelo ainda não.**
  - O modelo aprendido ganha da física ingênua a partir de ~5 passos, mas **engana o planejador**:
    o MPC com ele derruba a política de +0,56 para −1,6.
  - Com o **simulador perfeito como modelo** (oráculo, via `get_state`/`set_state`) e 1,6 s de
    imaginação, o MPC **melhora** a política para +1,06. Com horizonte curto, até o oráculo piora.
  - Gargalos: um modelo preciso por ≥ 16 passos e um crítico melhor. O passo de maior valor é
    **destilar o MPC-oráculo na política**.
- **Baterias engatilhadas:** 6 baterias com 61 runs (mais um teste local), lançador multi-GPU com fila,
  dependências e retomada (testado de ponta a ponta), setup da máquina e avaliação na arena. A ordem e o
  orçamento estão na §9.

---

## 1. O que foi pedido e as restrições que moldaram tudo

O pedido tinha cinco partes:

1. Treinar na CPU do Mac um baseline nosso que **começa imitando o modelo padrão do Google** e
   depois segue com **reforço (PPO)**, para saber quanto tempo o treino leva aqui.
2. Pesquisar na comunidade alternativas ao PPO que já funcionaram no GRF.
3. Deixar **baterias de treinos engatilhadas** para lançar várias hipóteses ao mesmo tempo quando
   chegar o acesso SSH às máquinas com RTX 4090.
4. Testar a hipótese de **modelos de mundo**: uma rede que prevê o simulador, usada pelo agente para
   imaginar as consequências das próprias ações.
5. Fechar com este relatório.

As restrições que pesaram, do enunciado e da arena (`CLAUDE.md` §4):

- O torneio é `5_vs_5` no **GRF real**, com a IA do jogo a 0,05 nos dois times, 3.000 passos, e de 1 a
  4 jogadores de linha controlados.
- A submissão roda em processo isolado, **só numpy/torch da imagem**, com média de **20 ms** por `act`
  somando os jogadores.
- O agente recebe **dicts brutos** do GRF. A conversão para a observação da rede tem de estar dentro
  da submissão e ser idêntica à do treino.
- No Mac a computação é a de um **Apple M4** (4 núcleos de desempenho + 6 de eficiência, 16 GB),
  sem GPU NVIDIA.

## 2. Por que o cuju e como o ambiente ficou

O professor recomendou o **cuju** (André Koraleski, v0.1.0 de 27/10/2026), uma reimplementação
**bit-exata** do GRF 2.10.3 em C++/CUDA que roda milhares de partidas em lote, na CPU ou na GPU.
A nossa imagem da arena compila o GRF exatamente no commit de referência do cuju (`3d9e754`, que
é também o `master` atual do GRF). O jogo é o mesmo, e as partidas só não batem bit a bit porque a
nossa imagem é glibc 2.35/arm64 e a referência do cuju é glibc 2.39/x86-64.

| Verificação | Resultado |
|---|---|
| `python -m cuju.check` (M4, CPU) | **PASSED**, 24/24 casos |
| Imagem da arena (`docker/Dockerfile.arena`: GRF original + verificador oficial do professor, fixado num commit) | arm64, 2,8 GB, ~4 min de build |
| `arena.check my_team` (template scripted) | **PASS**: 12–0 contra `random`, 2–0 contra `builtin` |
| Vazão do GRF original (Docker, 1 processo, 4 agentes) | **568 passos/s** (586 com 1 agente) |
| Vazão crua do cuju no M4 (`5_vs_5_l4_r0`, máquina parada) | **3.687 passos/s com 1 thread (6,5×)**; **19.865** com 10 threads e 160 partidas |
| Vazão do **nosso treino PPO** no M4 (rollout + update, 64 minibatches) | **~7.100–7.400 passos/s** (a atualização da rede leva ~45%; com 4 minibatches eram ~10.700, mas sem aprender, §6.1) |

A divisão de trabalho que saiu daí:

- **Treino no cuju**: na CPU no Mac, na GPU nas 4090, com o mesmo código, mudando só `device`.
- **Avaliação oficial na arena**: o GRF real no Docker, no Mac.
- **Ponte entre os dois**: o exportador. Ele gera a submissão em numpy puro e um **probe**, que o
  `arena.check` usa para conferir que a submissão faz exatamente o que a rede treinada fazia.

### Mapa do código novo

| Arquivo | O que faz |
|---|---|
| `treino/features.py` | `obs_v1` (127 floats) e `obs_v2` (+14 egocêntricas) em torch (treino) e em numpy (submissão), testadas **bit a bit** |
| `treino/rede.py` | ator-crítico MLP com normalização de observação **dentro** da rede (vai junto na exportação) |
| `treino/ambiente.py` | o lote do cuju visto pelo nosso time: IA (várias dificuldades), self-play e **template scripted** como adversários no mesmo lote, recompensa e shaping, escalonamento das partidas |
| `treino/ppo.py` | PPO com GAE, política compartilhada, avaliação periódica (IA e template), self-play com pool, âncora KL, aquecimento do crítico, **retomada de checkpoint**, config YAML |
| `treino/imitacao.py` | imitação da IA do GRF via modelo de dinâmica inversa (IDM, método do VPT); BC do template scripted com ruído DART |
| `treino/mundo.py` | modelo de mundo (direto ou residual sobre a física), erro acumulado, MPC com o modelo e **MPC-oráculo** com o próprio simulador, margem conservadora |
| `treino/avaliacao.py` | N partidas completas contra a IA, o template ou outra rede, com seeds fixas |
| `treino/exportar.py` | `.pt` → pasta de submissão (numpy + probe), com autoconferência |
| `treino/testes.py` | features numpy == torch; obs reconstruída do estado == obs real |
| `baterias/` | YAMLs das hipóteses, lançador multi-GPU com fila e dependências, resumo, avaliação na arena |
| `remoto/` | setup da máquina com 4090 e roteiro de SSH |
| `experimentos/scripts/` | sondas (vazão do cuju e do GRF, IA sem rótulo, professores), script dos baselines, estimativa de tempo |
| `ferramentas/figuras_preparacao.py` | as figuras deste relatório (motor SVG → PNG) |
| `configs/cuju/` | configs dos baselines de CPU e a base de GPU |

## 3. Modelagem do MDP adotada (vira a seção 1 do relatório final)

- **Jogadores controlados: 4**, com uma política compartilhada. Cada agente identifica o próprio
  jogador pelo one-hot do ativo, que no `5_vs_5_l4` é fixo durante a partida. A alternativa de 1
  jogador está na bateria `b1_agentes1`. Motivo: os companheiros da IA a 0,05 quase não fazem
  gol (§4), então delegar a eles é delegar a quem não ataca.
- **Observação `obs_v1` = `simple115v2` + `sticky_actions` + relógio + placar** (127 floats). Sem as
  sticky a rede não sabe que direção ou sprint estão ligados (`idle` não para o jogador). Sem o
  relógio, o valor não antecipa o fim. A conversão numpy roda na submissão e foi conferida bit a
  bit contra o cuju, inclusive na visão espelhada do time da direita. A **`obs_v2`** (+14 features
  egocêntricas do jogador controlado) existe como opção (`obs_versao: 2`) e é hipótese da `b1`,
  motivada pela §5.1.
- **Ações:** as 19 do conjunto padrão (a 19, `builtin_ai`, é proibida na arena).
- **Recompensa:** ±1 por gol mais o `checkpoints` do GRF (0,1 por zona com a bola no pé), por
  agente. Shaping denso (posse, avanço, perda de bola) existe no código, desligado nos baselines e
  testado em `b1_shaping`.
- **Fim de episódio:** em `5_vs_5` todo fim é o relógio. Tratamos como **terminal com o tempo no
  estado** (MDP com tempo no estado, Pardo et al. 2018): o placar final é o que conta, e com o
  relógio na observação a função de valor consegue prever o fim. A alternativa (bootstrap no
  truncamento) é a hipótese `b1_bootstrap`. A escolha final sai do dado, não de convenção.
- **γ = 0,993** (horizonte efetivo de ~14 s de jogo), λ = 0,95. Os valores 0,99 e 0,997 estão em `b1`.

## 4. O que descobrimos antes de treinar: a IA a 0,05 não marca

Para imitar o "modelo padrão" é preciso saber o que ele faz a cada passo. Duas sondas:

**A IA não deixa rótulo.** Com a ação 19 (`builtin_ai`), a IA joga pelos nossos jogadores, mas as
`sticky_actions` ficam zeradas em 100% dos passos (`experimentos/scripts/sonda_ia.py`). Não há
ação para copiar.

**Quem vale imitar?** 32 partidas completas por candidato, controlando os 4 de linha contra a IA
0,05 (`experimentos/scripts/sonda_professores.py`):

| Candidato | Gols pró | Gols contra | Saldo | V/E/D |
|---|---|---|---|---|
| IA × IA | 0,03 | 0,00 | +0,03 | 1/31/0 |
| IA pelos nossos 4 (ação 19) | 0,03 | 0,16 | −0,12 | 1/27/4 |
| `bot` do GRF (com `pressure`, ilegal na arena) | 0,19 | 0,53 | −0,34 | 2/20/10 |
| `bot` só com as ações 0–18 | 0,09 | 1,59 | −1,50 | 1/6/25 |
| Aleatório | 0,00 | 2,53 | −2,53 | 0/1/31 |
| **Parado** | 0,00 | 0,00 | 0,00 | **0/32/0** |
| **Template scripted, 1 jogador** (medido depois, 64 partidas) | **3,81** | 1,08 | **+2,73** | **59/2/3** |
| Template scripted nos 4 jogadores ("enxame", 64 partidas) | 2,14 | 1,36 | +0,78 | 34/11/19 |

Os números mostram três coisas:

1. **A IA a 0,05 não faz gol nem contra um time parado.** Contra ela, o difícil é **marcar**, não
   defender.
2. **Nenhum professor do Google vence a IA.** Imitá-los dá, no máximo, um empate.
3. O agente scriptado mais simples (correr para a bola, conduzir, chutar perto do gol; 10 linhas,
   o `arena/template` do professor) **ganha com folga**, e no fim do dia ganhou também de todos os
   nossos agentes treinados (§6.2).

Consequência para o projeto: vencer a IA da arena é pouco. A métrica que separa equipes é o
**torneio contra outros alunos**, e é razoável supor que muitos entreguem algo no mínimo parecido com
o template. Por isso o template virou adversário de treino e de avaliação (`frac_template`,
`avaliar_template`), e a bateria de adversários (`b3`) é central.

## 5. Imitação do modelo padrão: rótulos por dinâmica inversa (VPT)

**Ideia** (Baker et al., 2022, "Video PreTraining"). Quando o professor não expõe as ações,
treina-se um **modelo de dinâmica inversa (IDM)**, que dado o estado *e o que aconteceu depois*
diz qual ação foi tomada. Por olhar o futuro, a tarefa do IDM é bem mais fácil que a da política.
Ele é treinado em dados nossos, com ações conhecidas, e depois rotula as partidas da IA. Com os
rótulos, a clonagem de comportamento (BC) é supervisão comum.

**Dois detalhes que fizeram diferença:**

- **Ação canônica.** Várias ações do GRF têm o mesmo efeito: `idle` com "direita" apertada equivale
  a "direita"; `sprint` com sprint já ligado equivale a nada. Essas equivalências viraram um rótulo
  único, para o IDM não ter de adivinhar o indistinguível.
- **Sticky virtual.** A rede da arena vê as `sticky_actions` reais, mas a IA não as gera. Ao
  rotular, mantemos o estado sticky que *nós* teríamos se tivéssemos apertado os rótulos, e é
  esse estado que entra na observação do dataset. Assim a observação do BC é a mesma que a
  política verá na arena.

**Pipeline** (`python -m treino.imitacao tudo`, ~2 min no M4): 767 mil amostras rotuladas com o `bot`
do GRF mais trechos aleatórios; IDM MLP 3×512; 1,15 milhão de passos da IA rotulados; BC 256×256.

| Variante | Acerto do IDM | Chute / passe curto / passe alto | Rótulos da IA | BC det. × IA | BC estoc. × IA |
|---|---|---|---|---|---|
| v1: janela de 4 passos | 83,6% | 30% / 11% / 0% | 64% "direita" | −1,33 (3/28/33) | −2,36 |
| v2: janela de 8 | 83,8% | 31% / 12% / 0% | 58% "direita" | −1,81 (5/17/42) | −2,28 |
| v3: janela de 8 + perda balanceada | 82,4% | 36% / 17% / 5% | 60% "parado" | **−0,91** (0/36/28) | −1,91 |

**O que funcionou:** o IDM reconhece direções com 79–95% de acerto, e a pipeline inteira é barata.

**O que não funcionou:** o IDM quase não reconhece chutes e passes, e a distribuição dos rótulos
da IA **muda de figura entre variantes** ("direita" contra "parado"). É sinal de **mudança de
distribuição**: os dados do IDM (bot + aleatório) não cobrem bem o jogo da IA. O melhor BC fica
abaixo da própria IA (−0,91 contra −0,12). O BC v3 virou a inicialização do baseline B.

**Melhorias engatilhadas** (`b2_imitacao`): 8× mais dados, IDM com mais capacidade, janela 4 contra
8.

### 5.1 Professor scriptado e o que ele revelou sobre a observação

Uma alternativa barata, já implementada (`python -m treino.imitacao template`), é usar como
professor o agente scriptado do template. Ele tem rótulos exatos e vence a IA por +2,73. A coleta
usa ruído no estilo DART (Laskey et al., 2017): a ação executada às vezes é aleatória, o rótulo é
sempre o do professor, e assim o dataset mostra como se recuperar de um desvio.

| BC do template (64 partidas de dados, 8 épocas) | Acerto | Det. × IA | Estoc. × IA |
|---|---|---|---|
| 4 jogadores, `obs_v1` | 90,1% | −1,70 | −1,42 |
| 1 jogador, `obs_v1` | 85,3% | −0,98 | −0,95 |
| **1 jogador, `obs_v2`** | **93,0%** | −0,59 | **0,00** |
| *(o próprio template, 1 jogador)* | — | *+2,73* | — |

Uma regra trivial (direção para a bola ou para o gol, chutar perto) **não é bem aprendida a partir
da `simple115v2`**, porque a posição do *meu* jogador não é uma feature. A rede precisa obtê-la
multiplicando o one-hot do ativo pelas 5 posições, uma interação multiplicativa que MLP aprende mal.
Com 14 features egocêntricas (`obs_v2`: minha posição e velocidade, bola e gol relativos, "tenho a
bola", adversário mais próximo), o acerto sobe 8 pontos e o saldo estocástico vai de −0,95 a 0,00.
O resto da distância até o professor é erro composto e o chute, que é raro. A `obs_v2` está em todo
o caminho, inclusive na submissão, testada bit a bit, e é hipótese da `b1` e da `b2`.

## 6. Baselines de RL na CPU: quanto custa treinar aqui

Foram dois modelos no Mac, como pedido, rodados **um de cada vez** e com a mesma configuração.
Só o ponto de partida muda:

- **A, PPO do zero:** o "treino padrão", a pergunta-guia da seção 3 do enunciado.
- **B, imitação da IA do GRF (BC v3) + PPO:** começa do BC, aquece o crítico por 10 updates e
  usa uma âncora KL(π_BC‖π) com β = 0,2, decaindo a zero em 10M passos.

| | |
|---|---|
| Cenário | `5_vs_5`, 4 jogadores controlados com política compartilhada, contra a IA 0,05 |
| Lote | 160 partidas × 128 passos = 20.480 passos de ambiente (81.920 amostras) por update |
| PPO | 4 épocas, **64 minibatches**, clip 0,2, γ = 0,993, λ = 0,95, lr 5e-4 → 5e-5, entropia 0,005, grad 0,5 |
| Rede | MLP 256×256 tanh, ator e crítico separados, normalização da observação dentro da rede |
| Recompensa | gol ±1 + `checkpoints` do GRF |
| Orçamento | 25M passos de ambiente (100M amostras) |
| Avaliação | a cada ~1M passos, 32 partidas completas com seeds fixas, política determinística e estocástica |

### 6.1 O PPO "de livro" não sai do lugar com lote grande (o run A0, descartado)

O primeiro A usava 4 minibatches, o valor de costume. Depois de 6,9M passos ele ainda não
marcava, a entropia ficou em 2,6 (o máximo, uniforme, é 2,94) e o **KL por update ficou em
~0,001, com clipfrac de 0,3%**. Um PPO saudável roda com ~0,01 e ~10%: a política quase não mudava
entre updates.

Com lotes de 20 mil amostras, 4 minibatches dão só 16 passos de gradiente para 82 mil amostras,
~10× menos passos por amostra que o PPO do paper do GRF. Uma calibração curta resolveu:

| minibatches | lr | KL por update | clipfrac | passos/s |
|---|---|---|---|---|
| 4 (A0) | 3e-4 | 0,001 | 0,3% | ~10.000 |
| 32 | 3e-4 | 0,004 | 4% | ~8.300 |
| 64 | 3e-4 | 0,006 | 6–9% | 8.100 |
| 64 | 6e-4 | 0,009 | 10–15% | 7.200 |

**É a primeira resposta concreta a "por que não um PPO padrão?".** O cuju permite lotes 10–100×
maiores que os usuais, e os hiperparâmetros de costume, aplicados a eles, quase não atualizam a
política. A config de GPU tinha o mesmo defeito, ainda pior (8 minibatches de 131 mil amostras), e
foi corrigida antes de ir para as baterias. O número de minibatches virou hipótese da `b1`.

### 6.2 Resultados

![Saldo contra a IA durante o treino](figuras/prep_saldo.png)

![Gols sofridos](figuras/prep_det_gols_contra.png)

**O que as curvas mostram:**

- **A (PPO do zero)** sai de −1,8 e chega a −0,9 em 3M passos, depois **estaciona entre −0,5 e −1,2
  até os 25M**. O melhor ponto foi −0,28 (19,5M), e o final ficou em −0,50 (marca 0,56, sofre 1,06).
  Ele aprende a atacar: marca 0,3–0,7 por partida, enquanto o A0 nunca marcou. Mas **sofre 1–1,8 gols
  de uma IA que não marca nem num time parado**, ou seja, entrega a bola. O `checkpoints` paga levar
  a bola adiante, e nada na recompensa paga não perdê-la. Isso motivou a hipótese `b1_defesa`.
- **B (BC da IA + PPO)** começa defensivo (sofre 0,69 por partida no primeiro 1M, herança da
  imitação) e sem marcar. A entropia começa em 0,54, porque a política do BC é muito concentrada.
  **Passa de zero aos 10,2M passos**, justamente quando a âncora KL chega a zero, e cresce até
  **+1,00 aos 23,6M** (2,50 a 1,50; 20V 9E 3D). O final foi +0,09 determinístico e +0,53
  estocástico. A entropia subiu para ~2,0 depois do fim da âncora: a política recuperou exploração.
- Com o mesmo orçamento e a mesma configuração, **começar da imitação vale de 0,6 a 1,3 gol de saldo
  por partida** (final +0,09 × −0,50; melhor ponto +1,00 × −0,28), apesar de o BC sozinho ser fraco
  (−0,91) e os rótulos do IDM serem ruins. É uma seed só; a `b2` repete.

**Na arena (GRF real), 10 partidas contra a IA:** B 4V 3E 3D (23–21); A 0V 7E 3D (1–5); BC da IA
0V 6E 4D (0–4). Os três passam no `arena.check` com probe 800/800 e `act` de ~0,1 ms. A ordem é a
mesma do cuju: **o treino no cuju transfere para o motor do torneio.**

**Torneio local** (`arena.tournament`, 6 partidas por par, Bradley–Terry com IC 95%):

| # | Time | Rating [IC 95%] | V/E/D | Saldo |
|---|---|---|---|---|
| 1 | **template scripted** | **1416** [1304, 1613] | 28/1/1 | +141 |
| 2 | IA (`builtin`) | 1060 [976, 1148] | 13/10/7 | +6 |
| 3 | B: BC + PPO | 1023 [951, 1107] | 10/13/7 | +4 |
| 4 | BC da IA | 915 [855, 965] | 3/18/9 | −45 |
| 5 | A: PPO do zero | 891 [823, 974] | 4/14/12 | −32 |
| 6 | aleatório | 696 [588, 756] | 0/8/22 | −74 |

O template vence o B por 2,67 gols por partida e o A por 5,17. No cuju, contra o template, A faz
−6,31 e B −3,72. **Hoje, a melhor submissão que temos é o próprio `my_team/`** (o template, que dá
PASS).

### 6.2.1 O v0 jogando de verdade (01/11)

O B foi exportado como `teams/v0` e jogou mais partidas na arena, com o GRF original:

- **Contra a IA:** 30 partidas no total, **11V 7E 12D (57–59), saldo −0,07 por partida**. É um empate
  técnico, em jogos abertos com ~2 gols de cada lado.
- **Contra o template:** 10 partidas, **0V 10D (34–75)**.

O +1,00 do cuju era o *melhor* de 25 avaliações de 32 partidas, e escolher o máximo de medidas
ruidosas infla o resultado (viés de seleção). A medida honesta do v0 é a da arena. Para as baterias,
o checkpoint campeão deve ser confirmado com partidas novas, nunca com a mesma avaliação que o
escolheu.

O vídeo contra a IA (`bash experimentos/scripts/video_partida.sh teams/v0 builtin relatorio/video/x`)
mostrou um comportamento que os números não mostravam:

![Dois quadros, aos 18:01 e aos 36:01 do relógio de jogo: a mesma cena](video/1_preparacao_v0_01-02nov/v0_x_ia/q60_q120.png)

**A IA fica parada com a bola na frente da nossa área, e os nossos jogadores não a disputam.** No
cuju, a bola fica imóvel com o adversário em **13,4% de todos os passos**. Em 7 de 32 partidas
isso dura 30 s ou mais, e o pior caso chega a 3,8 min seguidos. A IA a 0,05 não chuta, então para o
PPO esse impasse é "seguro" (não custa gol), mas é tempo de ataque desperdiçado. A hipótese de
recompensa de posse (`b1_shaping`) ataca isso diretamente.

### 6.3 Quanto tempo leva

Tempos **de computação** (cronometrados pelo `ppo.py`, que exclui o sono do Mac), de runs feitos um
de cada vez. A avaliação periódica (2 × 32 partidas a cada ~1M passos) soma mais ~7 min por run de
25M. Na 4090 a faixa vai da vazão estimada do nosso treino (~10 mil passos/s, supondo o mesmo peso
da atualização que no M4) até a vazão crua do cuju medida pelo autor (22,7 mil com 4.096 partidas).
A `b0` mede o número real.

| | M4 (medido) | RTX 4090 (estimado) | GRF original, 1 processo (568 passos/s) |
|---|---|---|---|
| Imitação completa (dados do IDM, IDM, rótulos da IA, BC) | ~2 min | — | — |
| B até saldo ≥ 0 (10,2M passos) | **26 min** | 8–17 min | 5,0 h |
| B até saldo ≥ +0,5 (16,4M) | 39 min | 12–27 min | 8,0 h |
| B até saldo ≥ +1,0 (23,6M) | 54 min | 17–39 min | 11,5 h |
| Um baseline de 25M passos | 57–59 min | 18–42 min | 12,2 h |
| Um run das baterias (100M) | ~3,9 h | 1,2–2,8 h | ~49 h |
| A `b1` inteira (19 × 100M) | ~74 h (inviável) | 23–53 GPU-hora | ~39 dias |

**Leitura.** O M4 com o cuju aguenta **um** experimento de ~25M passos por hora, o suficiente para
pilotos como os deste relatório. Cada núcleo dele roda o cuju 6,5× mais rápido que o GRF original,
e os 10 núcleos juntos dão ~3,5× o que 10 processos do GRF dariam. As baterias de hipóteses (centenas
de milhões de passos cada) só fazem sentido nas 4090. Contra a IA 0,05, o PPO puro não chegou a
saldo positivo em 25M passos, e o B chegou em 10M. Para alcançar o template (+2,7 contra a IA, e
acima disso contra nós), a experiência da comunidade sugere de centenas de milhões a bilhões de
passos, mais adversários melhores (§8, §9).

## 7. Modelo de mundo: prever o simulador para decidir melhor

**A ideia** (sua). Em vez de aprender só *qual jogada fazer*, aprender *o que o simulador faz em
seguida*: f(estado, ações dos nossos 4) → próximo estado. Esse modelo vira um "ambiente próprio",
mais barato que o simulador, mas com erro que **se acumula** a cada passo imaginado. O uso
pretendido é o agente consultá-lo antes de agir ("se eu chutar agora, o que acontece?"). Para
pontuar onde a imaginação termina é preciso uma **função de valor** razoável, então o
planejamento só faz sentido em cima de um agente já treinado. Aqui ele usa o crítico do PPO.

É a família de Dreamer, MuZero e MBPO, aplicada a um caso com uma particularidade. No GRF a
"física" que o modelo precisa aprender inclui o **comportamento dos outros 6 jogadores da IA** (os
5 adversários e o nosso goleiro), que reagem às nossas ações. Não é só física de bola.

**O que foi implementado** (`treino/mundo.py`):

- **Estado global** (visão do nosso time): posições e velocidades dos 10 jogadores, bola (posição
  e velocidade em 3D), dono da bola e modo de jogo. As `sticky_actions` e o relógio são
  determinísticos e são atualizados exatamente, não aprendidos.
- **Modelo:** MLP 3×512 com LayerNorm. A entrada é o estado em t e em t−1 (para capturar
  aceleração), o dono, o modo, as sticky dos 4 agentes e as ações dos 4. A saída é a variação do
  estado contínuo (normalizada), o dono e o modo seguintes e o gol no passo (contra/nada/a favor,
  com peso maior porque é raro).
- **Três medições:**
  1. **Um passo**, contra a física ingênua de "velocidade constante" (posição += velocidade, que
     no GRF é o deslocamento por passo).
  2. **Malha aberta:** a partir de estados reais de partidas *nunca vistas*, encadear o modelo
     até 50 passos (5 s de jogo) com as ações reais, medindo o erro de posição da bola e dos
     jogadores e o acerto de quem tem a bola.
  3. **Uso para decidir (MPC):** quando um jogador nosso tem a bola, imaginar H passos para cada
     ação candidata do portador (as 4 mais prováveis da política mais os 4 passes e chutes). Os
     demais seguem a política, inclusive *dentro* da imaginação: a observação da rede é
     reconstruída do estado imaginado, e o teste `testa_obs_de_estado` confere que essa
     reconstrução é idêntica à observação real. A pontuação é (gol previsto + γ^H·V). O resultado
     é comparado com a política pura **nas mesmas partidas** (seeds fixas) contra a IA.

### 7.1 Resultados (política B; 384 mil transições de 128 partidas; ~90 s no total)

![Erro acumulado em malha aberta](figuras/prep_mundo_horizonte.png)

**O modelo é bom a longo prazo e ruim no detalhe.**

- **A longo prazo ganha da física ingênua:** em 16 passos (1,6 s) erra 0,11 na bola contra 0,17; em
  50 passos, 0,26 contra 0,61. Ele aprendeu interações como bola sendo dominada e jogadores mudando
  de direção.
- **Num passo de jogo corrido, perde para a física:** erra 4–18× mais que ela (mediana 0,00107
  contra 0,00025 nos jogadores). As reposições (2,4% das transições, saltos de até 1 unidade quando
  todos voltam ao centro depois de um gol) dominam a loss MSE.
- **A versão residual corrige parte disso:** prevendo só a correção à física, com a MSE apenas em
  jogo corrido, o erro de um passo cai 2,6–3×.
- **Quem tem a bola:** o acerto cai de 96% (1 passo) para 73% (16 passos) e 56% (50 passos).

**Usar o modelo para decidir piorou a política.** Todos os planejadores jogam as mesmas 32 partidas
contra a IA (seed 4242):

| Planejador | Saldo | Gols | V/E/D | Decisões trocadas | ms/decisão |
|---|---|---|---|---|---|
| Política pura (B) | **+0,56** | 2,25–1,69 | 21/8/3 | — | — |
| MPC, modelo aprendido, H = 4 / 8 | −1,62 / −1,62 | 0,00–1,62 | 0/8/24 | 87% / 88% | 0,9 / 1,8 |
| MPC, modelo residual, H = 4 / 8 / 16 | −1,44 / −2,09 / −1,56 | ~0–1,5–2,1 | ~0/5/27 | ~89% | 0,9–2,9 |
| MPC, residual + margem 0,05, H = 8 / 16 | −0,59 / −1,19 | 0,72–1,31 / 0,50–1,69 | 4/13/15 / 2/8/22 | **0,9% / 1,5%** | 0,8 / 1,5 |
| **MPC-oráculo** (o simulador como modelo), H = 4 | −1,59 | 0,03–1,63 | 0/5/27 | 36% | 22 |
| **MPC-oráculo**, H = 8 | −0,28 | 1,09–1,38 | 11/7/14 | 17% | 37 |
| **MPC-oráculo**, H = 16 | **+1,06** | **2,47–1,41** | **23/8/1** | 15% | 33 |

**O que isso diz sobre a hipótese:**

1. **A ideia funciona quando o modelo é bom.** Com o simulador perfeito e 1,6 s de imaginação, o
   planejamento leva a mesma política de +0,56 para +1,06, quase dobrando o saldo.
2. **A função de valor é o elo fraco em horizonte curto.** Com 0,4 s, até o oráculo piora a
   política (−1,59). O crítico do PPO não distingue bem as consequências imediatas de um passe ou
   chute. Ele só funciona como "fecho" quando a imaginação já mostrou o essencial (gol, perda de
   bola). Era exatamente a sua ressalva: depende de uma função de valor boa.
3. **O modelo aprendido engana o planejador.** Mesmo com a margem, que deixa trocar só 0,9% das
   decisões, o saldo cai de +0,56 para −0,59. As poucas trocas "confiantes" são justamente os
   lances em que o modelo mais erra: o planejador procura o máximo e encontra o erro do modelo
   (*maldição do otimizador*, ou *model exploitation*). Com chutes e passes raros nos dados, o
   modelo não aprendeu bem o efeito das ações decisivas.
4. **Custo:** o MPC com o modelo aprendido custa 1–3 ms por decisão em torch e caberia nos 20 ms da
   arena. O oráculo custa 22–37 ms e não cabe; além disso, a arena não tem o cuju.

**O caminho que esses números apontam** (engatilhado ou descrito na `b4` e em `baterias/README.md`):

- **Destilar o MPC-oráculo na política**, no estilo AlphaZero e iteração de especialista. Joga-se
  com o oráculo H=16 na GPU, grava-se a ação escolhida e treina-se a rede para imitá-la. Leva o
  ganho do planejamento para uma rede barata e dispensa o modelo aprendido.
- **Modelo aprendido que saiba o que não sabe:** ensemble com incerteza (não trocar a ação onde o
  modelo diverge), perda em vários passos, dados com mais chutes e passes, modelo por entidades.
- **Crítico melhor**, antes de qualquer imaginação curta.

## 8. O que a comunidade já validou no GRF

| Trabalho | O que fez | O que levamos daqui |
|---|---|---|
| Kurach et al., 2020 (paper do GRF, AAAI) | PPO, IMPALA e Ape-X DQN; o `checkpoints` acelera os métodos de gradiente de política; no 11v11 difícil, só o IMPALA com checkpoints e 500M passos teve saldo positivo | baseline PPO + checkpoints; orçamento na casa das centenas de milhões de passos |
| WeKick (Tencent, 1º no Kaggle 2020) | imitação (GAIL) + **liga** de self-play com pools de estilos diferentes; o self-play puro convergia para um estilo só | `b3_selfplay` (pool de snapshots); liga com exploradores como próxima bateria |
| TiKick (Huang et al., 2021) | **RL offline** a partir de replays do WeKick; multiagente a partir de demonstrações de um agente só | imitação como inicialização (`b2`); o pré-treino acelerou o MARL deles |
| TiZero (Lin et al., AAMAS 2023) | 11v11 **sem demonstrações**: MAPPO + **currículo adaptativo** + self-play com gestão do pool | `b3_ia_dificil` (currículo pela dificuldade da IA) e pool em `b3_sp80_pool` |
| Song et al., 2023 (GRF_MARL / Light-MALib) | benchmark de IPPO, MAPPO, HAPPO, A2PO e MAT; 5v5 e 11v11 em self-play populacional (PSRO, liga); IPPO bate a IA 1,0 no 11v11 em ~2M passos com população | política compartilhada tipo IPPO; população e PSRO como evolução da `b3` |
| Baker et al., 2022 (VPT) | IDM rotula vídeo sem ações → BC → fine-tuning por RL | o método da §5 |
| Dreamer, MuZero/EfficientZero, MBPO, TD-MPC2 | RL baseado em modelo: imaginação para treinar (Dreamer, MBPO) ou para buscar (MuZero) | a §7 e a `b4`. **Não achamos trabalho com modelo de mundo no GRF**: a hipótese é original |

**Por que o PPO continua sendo o algoritmo principal.** Com o cuju, o simulador deixa de ser o
gargalo e passa a viver no mesmo device da rede. Esse é o regime em que os métodos *on-policy* em
lote (PPO, MAPPO) brilham: milhares de partidas por update, sem replay buffer e sem atores
distribuídos.

Cada alternativa fica com um papel:

- **IMPALA/V-trace** resolve um problema que não temos: atores defasados em máquinas diferentes.
- **DQN/Ape-X** depende de replay buffer e aproveita mal o lote enorme do cuju. Foi o pior
  baseline no paper do GRF.
- **SAC discreto** não tem histórico no GRF.
- **MAPPO/HAPPO/MAT** são variações do PPO para vários agentes. A mais barata, o crítico
  centralizado, está na lista de próximas hipóteses. A nossa política compartilhada com valor
  por agente já é o IPPO.
- **RL offline (TiKick)** pede um dataset de especialistas que não temos. O que temos é a IA
  fraca, cujos rótulos o IDM infere com erro.
- **Modelos de mundo** entram como complemento do PPO (planejar na hora de agir, ou gerar
  experiência imaginada), não como substituto.

Fontes: [GRF, arXiv 1907.11180](https://arxiv.org/abs/1907.11180) ·
[TiKick, arXiv 2110.04507](https://arxiv.org/abs/2110.04507) ·
[TiZero, arXiv 2302.07515](https://arxiv.org/abs/2302.07515) ·
[GRF_MARL, arXiv 2309.12951](https://arxiv.org/abs/2309.12951) e [github.com/jidiai/GRF_MARL](https://github.com/jidiai/GRF_MARL) ·
[Light-MALib, arXiv 2305.09458](https://arxiv.org/abs/2305.09458) ·
[VPT, arXiv 2206.11795](https://arxiv.org/abs/2206.11795) ·
[Dreamer (Google Research)](https://research.google/blog/introducing-dreamer-scalable-reinforcement-learning-using-world-models/) ·
[WeKick (resumo secundário)](https://besthub.dev/articles/how-self-play-and-gail-powered-the-wekick-ai-to-win-the-first-google-football-kaggle-championship-5e6a63665bf1) ·
[Survey de self-play, arXiv 2408.01072](https://arxiv.org/abs/2408.01072).
Os detalhes do WeKick vêm de resumos secundários. O write-up original não foi encontrado.

## 9. Baterias engatilhadas para as 4090

Tudo em `baterias/` (detalhes, comandos e orçamento em `baterias/README.md`; setup da máquina em
`remoto/setup.sh`). Cada run muda **uma** coisa e carrega no YAML a hipótese que testa.

| Bateria | Pergunta | Hipóteses |
|---|---|---|
| `b0_infra` | Quanto a 4090 rende com o nosso treino? CPU e GPU aprendem igual? | vazão crua por lote; vazão do treino com 1k/4k/8k ambientes; paridade com o baseline A |
| `b1_ppo` (19) | O que o PPO precisa para jogar 5v5? | controlar 1, 2 ou 4 jogadores; só gol × checkpoints × shaping denso × **defesa** (gol sofrido 2× + perda de bola); **`obs_v2` egocêntrica**; γ 0,99/0,993/0,997; terminal × bootstrap; entropia; parada por KL; **passos de gradiente por amostra** (16/64/256 minibatches, lr 1e-3); rede 512×3; ReLU; rollout longo |
| `b1b_confirma` | Os ganhos de b1 se mantêm em 3 seeds? Combinados? | os 2–3 melhores de b1 e a combinação deles |
| `b2_imitacao` | Imitar acelera o PPO? Qual professor? Quanta âncora KL? | IDM com 8× mais dados (janela 4 × 8); PPO do BC com KL 0 / 0,2 / 1,0 × PPO do zero; **professor scriptado** (template, rótulos exatos, coleta com ruído DART) com 1 e 4 jogadores, obs v1 e v2, + PPO |
| `b3_selfplay` (7) | Contra quem treinar para o torneio? | continuar contra a IA; self-play 50% e 80% com pools diferentes; IA em 4 dificuldades no mesmo lote; **30% contra o template**; **"liga" mínima** (self-play + template + IA) |
| `b5_estilos` (6) | Especialistas como sparrings ajudam? (ideia do Fred) | defensor (gol sofrido pesa 3×) e atacante (só gols) a partir do campeão; uma rodada de coevolução; um principal treinado contra os 4 + template + IA, contra um controle sem eles |
| **gerações** (`baterias/geracoes.py`) | O self-play que vai sempre melhorando | candidatos a partir do campeão contra todos os campeões anteriores; promoção só se vencer o campeão (IC 95% > 0) sem piorar contra os anteriores, o template e a IA; relatório automático por geração |
| `b4_mundo` (6) | Por que o MPC piorou: modelo ou valor? | MPC-oráculo com 64 partidas e H 4/8/16; oráculo com margem; modelo aprendido com 4–8× mais dados, margem e versão residual; horizonte 1–2 |

O lançador (`python -m baterias.lancar <yml> --gpus 0 1 --por-gpu 2`) cuida de:

- distribuir os runs pelas GPUs;
- respeitar dependências (o PPO do BC espera o BC existir; `b3` e `b4` esperam `runs/campeao.pt`);
- retomar baterias interrompidas;
- separar os logs por run.

`baterias/avaliar_arena.sh` traz os finalistas de volta ao Mac, exporta cada um, roda o
`arena.check`, joga 10 partidas contra a IA no GRF real e um torneio Bradley–Terry entre eles e
o template.

**Ainda sem código, descritas no README:** **destilar o MPC-oráculo na política** (o de maior valor
esperado, pela §7); liga com exploradores; crítico centralizado (MAPPO); memória (LSTM ou pilha de
quadros); modelo de mundo com ensemble e incerteza, perda em vários passos e modelo por entidades;
Dyna/MBPO, só depois que o MPC com modelo aprendido parar de piorar a política.

**Testado no Mac:** o lançador inteiro (seeds, dependência entre runs, módulo que não é PPO, `init`
vindo de outro run, resumo), via `baterias/teste_local.yml`, e a retomada de checkpoint.

## 10. Limitações, riscos e o que fazer primeiro

**Limitações do que foi medido aqui:**

- **Uma seed por configuração** no Mac. As diferenças entre A e B, e entre política pura e MPC,
  são indícios, não conclusões. O erro-padrão do saldo em 32–64 partidas fica na casa de 0,1–0,2
  gol. As baterias repetem com seeds.
- **A métrica de treino é a IA a 0,05**, que não faz gol nem num time parado. Vencê-la é
  necessário, mas não basta: o torneio é contra outros alunos. O self-play (`b3`) e o torneio
  entre snapshots (`arena.tournament`) são a medida que importa daqui para a frente.
- **O tempo de relógio do Mac não serve como medida.** O macOS entrou em *Idle Sleep* duas vezes
  durante os runs (15 min sem teclado ou mouse bastam, mesmo com a CPU a 100%), e o treino
  congelou junto. Depois disso tudo passou a rodar sob `caffeinate`. Os tempos da §6 são os
  **cronometrados** pelo próprio `ppo.py` (`perf_counter`, que para durante o sono e portanto mede
  só computação), de runs feitos um de cada vez. Além disso, o M4 perde 15–20% de vazão sob carga
  sustentada: é um MacBook Air, sem ventoinha, que reduz o clock quando esquenta.
- **O cuju tem 4 dias de vida** (v0.1.0) e um único autor. A garantia bit a bit vale para o build
  de referência. O que importa para nós, que o jogo seja o mesmo, foi conferido pelo commit e
  pelo autoteste, e na prática pela arena: o agente treinado no cuju é avaliado no GRF real.
- **Retomada de checkpoint, já implementada:** o `ppo.py` salva o estado completo a cada
  `ckpt_cada` updates, e o lançador retoma runs interrompidos sozinho. O lote do cuju é
  reescalonado, então a retomada não é bit a bit.
- **O IDM rotula mal chutes e passes**, então o BC da IA herda isso. O professor scriptado (rótulos
  exatos) está implementado e engatilhado na `b2`.
- **O modelo de mundo foi treinado com dados de uma única política** (B, com 10% de ações
  aleatórias) e só 1 minuto de treino. A conclusão "o modelo engana o planejador" vale para este
  modelo. A do oráculo (o planejamento ajuda com horizonte longo) é mais geral.
- **Armadilhas que custaram tempo hoje**, todas registradas no `DIARIO` e no `CLAUDE.md`:
  - `tensor.numpy()` não copia os buffers do cuju; o probe pegou.
  - O shaping de avanço pagava por sofrer gol (a bola volta ao centro); corrigido antes de qualquer
    run usá-lo.
  - O Mac dorme e congela o treino.
  - Editar um script bash enquanto ele roda corrompe a execução (o bash lê o arquivo aos pedaços).

**Primeiro dia com as 4090, em ordem:**

1. `bash remoto/setup.sh` (autoteste do cuju na GPU, testes do projeto, vazão crua).
2. `b0_infra`: a vazão do *nosso* treino na 4090 e a paridade com o baseline de CPU. Esses números
   recalibram o orçamento de todas as baterias.
3. `b1_ppo` e `b2_imitacao` em paralelo, priorizando os runs listados em `baterias/README.md`.
4. Em paralelo, no Mac: levar os melhores `.pt` para a arena (`avaliar_arena.sh`). Um agente só
   substitui o `my_team/` se **vencer o template** no torneio local, porque o template (a submissão
   atual, que dá PASS) ainda é o nosso melhor agente.
5. Assim que houver um campeão (`runs/campeao.pt`), lançar `b3` (adversários) e `b4` (oráculo).

## Apêndice — como reproduzir

```bash
cd gfootball-projeto
uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install cuju pyyaml
python -m cuju.check && python -m treino.testes
python experimentos/scripts/sonda_professores.py                      # §4
python -m treino.imitacao tudo --saida runs/imitacao_v3 --janela 8 --balancear 0.5   # §5
bash experimentos/scripts/baseline_cpu.sh                             # §6 (A e depois B, ~2 h)
python -m treino.imitacao template --agentes 1 --obs-versao 2 --saida runs/imitacao_template1_v2  # §5.1
python -m treino.mundo tudo --politica runs/cpu_B_ppo_bc/melhor.pt --saida runs/mundo_B            # §7
python -m treino.mundo tudo --politica runs/cpu_B_ppo_bc/melhor.pt --saida runs/mundo_B_residual --residual --H 4 8 16
python -m treino.mundo oraculo --politica runs/cpu_B_ppo_bc/melhor.pt --saida runs/mundo_B --H 4 8 16
bash baterias/avaliar_arena.sh cpu runs/cpu_A_ppo_zero/melhor.pt runs/cpu_B_ppo_bc/melhor.pt runs/imitacao_v3/bc.pt
python experimentos/scripts/tempo_estimado.py runs/cpu_A_ppo_zero runs/cpu_B_ppo_bc --sps-grf 568
docker compose run --rm arena python experimentos/scripts/sonda_grf.py --agentes 4
python3 ferramentas/figuras_preparacao.py && python3 ferramentas/svg_para_png.py prep_
python -m baterias.lancar baterias/teste_local.yml --gpus cpu --por-gpu 2        # teste do lançador
```
