# anticuju — projeto final de RL: Google Research Football 5 contra 5

Repositório do **projeto do semestre** da disciplina de Aprendizado por Reforço (6º período de BIA,
prof. Bruno BSM): treinar um agente que joga um torneio de futebol `5_vs_5` contra as outras equipes
e escrever o relatório do processo. Equipe de 4 (seção 1).

**Este repositório é autocontido e só deste projeto.** O motivo é organização: o trabalho final
fica separado das atividades menores do semestre (que continuam no repositório delas), como uma
entrega completa deve ser. Tudo o que o treino, a avaliação e o relatório precisam está aqui. A
única peça externa é o verificador oficial do professor (`arena/`), que a imagem Docker baixa
fixado num commit (`docker/Dockerfile.arena`). Nos arquivos daqui, não misturar material nem
referências das outras atividades.

**Quem estiver operando** o Claude Code aqui pode ser qualquer um dos 4 membros da equipe (ou alguém
que o grupo convidou para rodar baterias). A equipe fala **português (pt-BR)**: escreva em português.
As regras de trabalho da seção 9 valem para todos. A memória do Claude Code é local de cada pessoa,
então regra que vale para o grupo entra neste arquivo.

---

## 1. As duas entregas

O enunciado completo é `referencia/enunciado-gfootball.md` (versão reescrita pelo professor em
20/10/2026). **`referencia/` é uma pasta local, fora do git**: cópias datadas dos documentos do
professor para consulta rápida. Os originais, no mesmo commit da arena, ficam no repositório
oficial do professor (`github.com/BrunoBSM/t-zero-learning`, commit `6729aa1`):
`assignments/gfootball.md` (enunciado), `docs/gfootball-environment.md`, `docs/arena.md` e
`arena/rules.py`. É para lá que os arquivos versionados apontam (links no `README.md`).

Resumo do que é cobrado:

**Entrega 1 — relatório em PDF**, com quatro seções nesta ordem:

1. **Modelagem do MDP** — estados (qual representação de observação e por quê), ações, recompensa,
   fim de episódio, fator de desconto, quantos jogadores controlamos e por quê. Se comparamos
   modelagens diferentes, elas entram aqui.
2. **Pipeline de treino do agente final** — reproduzível por outra pessoa: algoritmo, arquitetura
   da rede, e a **sequência de fases** (cenários, adversários, recompensas, **quanto tempo cada
   fase durou e o que determinou a passagem para a seguinte**). Hiperparâmetros podem ir numa
   tabela, sem justificar cada valor.
3. **Experimentos e resultados** — tudo que testamos, **inclusive o que não entrou no agente
   final**: o que motivou cada mudança, contra o que ela foi comparada, o que os dados mostraram.
   O enunciado formula a pergunta-guia desta seção assim: *"por que não simplesmente usar um treino
   padrão do PPO?"*. Termina com o agente final contra baselines de dificuldade e contra versões
   anteriores dele mesmo.
4. **Discussão** — o que funcionou, o que não funcionou e por quê, limitações do agente final, o
   que testaríamos em seguida.

Duas regras explícitas: **todo resultado precisa de dado** (tabela ou gráfico, com os runs
identificados) e **toda decisão precisa de motivo observado** — "achamos que ficaria melhor" não
vale; "o agente ficava parado com a bola, veja a figura X" vale.

**Entrega 2 — pasta de submissão**, que joga um torneio todos-contra-todos contra as outras equipes
no cenário `5_vs_5`. O treino é livre; só a *interface* da pasta é fixa:

```
my_team/
  agent.py        # class Agent: __init__(path), reset(), act(observations) -> list[int]
  manifest.yml    # team, members, controlled_players (1..4), deterministic, description
  weights/ ...    # o que o agente carregar
  probe.pkl       # opcional, fortemente recomendado
```

**Uma submissão que não retorna `PASS` em `arena.check` não entra no torneio.**

**Instruções de 03/11/2026** (`referencia/instrucoes-projeto-2026-11-03.md`): o relatório tem **no
máximo 6 páginas, em coluna dupla**, e além das duas entregas há **uma apresentação**. As taxas de
vitória pedidas são contra `random`, `builtin` e versões anteriores do próprio agente: o `random` entra
no protocolo final (`arena.match <time> random`). Os slides de boas práticas do professor
(`referencia/boas-praticas-drl-2026.pdf`) pedem, entre outras coisas, **várias seeds por variante**
(5 ou mais, com IQM e IC 95% por bootstrap, Agarwal et al. 2021) e citam Pardo et al. (2018) para o
fim de episódio por tempo, que é a nossa modelagem (relógio na observação, seção 7).

Prazo e distribuição de nota **não estão no enunciado** — vêm pelo Classroom. **A entrega final é em 01/12/2026**
(informado pelo Fred em 17/11).

**Equipe: 4 membros:** Daniel Rios Borges, Davi de Souza Andrade, Frederico Barbosa Relvas (o Fred)
e Marcos Vinicius Moreira dos Anjos (17/11/2026). Professores: Bruno Brandão e Telma Woerle. O nome do time é **DFDM**, as iniciais dos
quatro membros (decisão do Fred, 27/11/2026). O `my_team/manifest.yml` traz o nome e os quatro membros, que o
`treino/exportar.py` escreve com `--time DFDMv2 --membros "Daniel Rios Borges; Davi de Souza Andrade; Frederico Barbosa
Relvas; Marcos Vinicius Moreira dos Anjos"`: toda troca do `my_team` passa os dois. Desde 29/11, a submissão final se
chama **DFDMv2**, para não repetir o DFDM do b11, que foi ao torneio amistoso (decisão do Fred). O repositório
`github.com/FredRelvas/anticuju` foi **privado** de 01/11 a 30/11/2026 e é **público** desde então, porque o relatório
traz o link para o professor conferir o código (decisão do Fred). O dono é o Fred, que convida os membros como
colaboradores. É como o grupo acompanha o trabalho; o `README.md` é a porta de entrada dele.

---

## 2. Onde está o quê

| Caminho | Papel |
|---|---|
| `README.md` | porta de entrada para o grupo (estado, instalação, comandos, regras) |
| `CLAUDE.md` | este arquivo — contexto completo para o Claude Code |
| `referencia/` | **local, fora do git**: cópias datadas dos documentos do professor — leitura, não edição (originais: seção 1) |
| `my_team/` | a pasta de submissão. Desde 05/11, o campeão exportado: o 1→4 (imitar o template com `obs_v2` + 100M de PPO com 1 jogador + 100M com os 4); de 07/11 a 08/11, a seed 3 dele; na tarde de 08/11, a liga `b3_liga_s1` (a receita v2 + 100M de liga com os 4); na noite de 08/11, o aluno do PassingMain_v2 (`b4_dest_passe`: destilação de uma política pública do GRF MARL); de 09/11 a 12/11, esse aluno (seed 2) com mais 100M de PPO e KL fixo para o professor (`b4b_kl_fixo_s2`); na manhã de 12/11, o principal da liga, rodada 1 (`b8_principal_r1`); na tarde de 12/11, o da rodada 2 (`b8_principal_r2`: KL 0,05, peso 3 para o defense_v3 e o Omega); de 13/11 a 20/11, o da rodada 4 (`b8_principal_r4`: KL 0,02, o exploiter do currículo no pool), que passa no portão do torneio no cuju; de 20/11 a 25/11, o treino longo `b11_longo_gamma997` (1,5B a partir do r4, KL 0,02, γ = 0,997), que vence o r4 por +1,05 no portão; de 25/11 a 29/11, o `r8_jogada02` do Daniel (1,5B a partir do b11 com o passe e o gol de jogada), que vence o b11 por +0,30 no torneio de 2.048 partidas por par e é o melhor contra os 9 GRF MARL; desde 29/11, o `r10_de_sopa` do Daniel (a média dos pesos de 4 continuações do b11 e mais 1,5B), que vence o r8 por +0,41 no cuju e o Omega em 20 de 20 partidas na arena |
| `experimentos/adversarios/` | adversários de teste para a arena: o `template/` do professor (a submissão até 04/11, hoje o adversário de referência) e a `estatua/` |
| `treino/` | o nosso código de treino sobre o cuju: `ppo.py`, `ambiente.py`, `imitacao.py`, `mundo.py`, `exportar.py`… (`treino/LEIAME.md`) |
| `configs/cuju/` | configs YAML do treino (CPU e GPU) |
| `baterias/` | hipóteses para as 4090 em YAML + `lancar.py` (fila multi-GPU) + `geracoes.py` (ciclo de self-play com portão) + `resumir.py` + `avaliar_arena.sh`. Em `baterias/adiadas/`, braços que perderam prioridade (cada arquivo diz por quê) |
| `remoto/` | `setup.sh` e roteiro das máquinas com 4090 via SSH |
| `docker/Dockerfile.arena`, `docker-compose.yml` | a imagem e o serviço `arena`: GRF original + verificador oficial |
| `requirements-treino.txt` | versões fixas do ambiente de treino |
| `experimentos/DIARIO.md` | **o diário de bordo.** Leia a seção 8 antes de rodar qualquer coisa |
| `experimentos/WANDB.md` | colinha do W&B: os filtros de painéis (regex) e o que cada gráfico significa |
| `experimentos/scripts/` | sondas (vazão, professores, GRF) e scripts de medição |
| `relatorio/` | relatórios, figuras (`relatorio/figuras/`) e resultados da arena (`relatorio/arena/`) |
| `relatorio/dados/` | **o mínimo versionado dos resultados**: só o que sustenta uma figura ou tabela do relatório e o diário não substitui (curvas citadas, tabelas das baterias, checkpoints dos campeões). Tentativas ficam só no diário; o Fred não quer o repositório inflado (`relatorio/dados/LEIAME.md`) |
| `ferramentas/` | motor de gráficos SVG → PNG e Markdown → PDF (seção 9) |
| `teams/`, `runs/`, `.venv/` | submissões exportadas, saídas de treino e venv — **não versionados** |
| `.env` / `.env.example` | variáveis do W&B. O `.env` (com a chave) **nunca vai para o git**; o `.env.example` é o modelo |

---

## 3. Como rodar

Dois ambientes, com papéis separados:

- **Treino — venv com o cuju** (CPU no Mac, GPU nas 4090). Não precisa de Docker nem do GRF.
- **Arena — Docker com o GRF original** (o motor do torneio) e o verificador oficial. Precisa do
  OrbStack/Docker aberto.

**Treino:**

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-treino.txt          # no Mac: torch CPU; no Linux: torch com CUDA
python -m cuju.check && python -m treino.testes    # autoteste do cuju + features numpy == torch
python -m treino.ppo --config configs/cuju/ppo_base.yml [--set chave=valor ...]
python -m treino.avaliacao runs/<run>/melhor.pt --partidas 64
python -m treino.avaliacao A.pt --adversario B.pt --confronto     # confronto direto, cada um com os seus jogadores
python -m treino.avaliacao A.pt --parado-max 30 --dificuldade 0.05 0.3 0.6 0.95 1.0   # baselines de dificuldade
python -m treino.exportar runs/<run>/melhor.pt --saida teams/<nome>   # submissão + probe
```

Cada run grava em `runs/<nome>/`: `config.yml`, `meta.json` (commit do git, mudanças não
commitadas, máquina, GPU, versões), `progresso.csv`, `avaliacao.csv`, `melhor.pt`, `final.pt`,
`resumo.json`. Com `wandb: true` as curvas vão para o projeto **público**
`fredrelvas-ceia/gfootball-projeto`; o `ppo.py` lê o `.env` da raiz.

**Arena** (o portão da entrega tem que dizer `PASS`):

```bash
docker compose build arena                     # primeira vez, ~4 min no M4 (compila o motor do GRF)
docker compose run --rm arena python -m arena.check my_team
docker compose run --rm arena python -m arena.check teams/<nome> --matches 3 --json relatorio/check.json
docker compose run --rm arena python -m arena.match teams/<nome> builtin -n 10
docker compose run --rm arena python -m arena.match my_team builtin -n 2 --video relatorio/video/
docker compose run --rm arena python -m arena.tournament teams/<pasta> --out relatorio/torneio/ -n 10
bash baterias/avaliar_arena.sh <rotulo> <ckpt.pt> ...   # exporta + check + 10 partidas + torneio
```

Saídas do torneio em `--out`: `standings.csv`, `ratings.csv` (Bradley–Terry na escala Elo, centrado
em 1000, com intervalo bootstrap de 95 %), `pairwise_gd.csv`, `matches.jsonl`. O `matches.jsonl` é
escrito partida a partida, então **rodar o mesmo comando de novo retoma** um torneio interrompido,
e aumentar o `-n` depois joga só as partidas que faltam.

**Quando o professor atualizar a arena:** troque o `ARENA_REF` em `docker/Dockerfile.arena` pelo
commit novo, reconstrua a imagem (`docker compose build arena`), atualize as cópias em
`referencia/` e anote no diário.

---

## 4. As regras duras da arena

De `referencia/arena-rules.py` (cópia das regras congeladas que o verificador, as partidas e o
torneio todos leem):

| Regra | Limite |
|---|---|
| Cenário | `5_vs_5`, 3000 passos, goleiros sempre da IA do jogo |
| Jogadores controlados | 1 a 4 de linha |
| Ações válidas | 0 a 18 (19 ações) |
| Tamanho da pasta | 100 MB |
| `Agent(path)` | 30 s |
| Primeira chamada de `act` | 10 s (imports tardios, warm-up de JIT) |
| Qualquer `act` isolado | 1 s |
| Média de `act` na partida | **20 ms**, somando todos os nossos jogadores |
| `reset()` | 5 s |
| Ambiente | só CPU, **1 thread por agente**, sem rede, arquivos só leitura |
| Pacotes | só o que a imagem tem (numpy 2.2.6, torch 2.9.1 CPU, pyyaml); nada instalado em tempo de execução |
| Crash, timeout ou ação inválida | perde a partida, registrada como **0–3** |

O verificador também: reprova probe abaixo de **90 %** reproduzido (agente determinístico), avisa
abaixo de 99 %, e avisa quando **uma única ação passa de 90 %** de tudo o que o agente faz.

O agente roda num processo isolado que só consegue importar **a própria pasta** e os pacotes da
imagem — nem o cuju nem o nosso `treino/`. Tudo que a submissão precisa tem que estar dentro dela
(o `treino/exportar.py` cuida disso).

---

## 5. O jogo em uma página

Referência completa: `referencia/gfootball-environment.md` (vale ler inteira antes de mudar a
modelagem) e a documentação do cuju (`docs/` em github.com/AndreKoraleski/cuju).

| | |
|---|---|
| Observação padrão | `simple115v2`, 115 floats |
| Ações | 19 discretas (0–18) |
| Recompensa padrão | `scoring,checkpoints` (±1 por gol + 0,1 por zona) |
| Tempo por passo | 100 ms de jogo (10 passos = 1 s) |
| Partida `5_vs_5` | 3000 passos (o GRF conta 3001) |
| GRF original (M4, 1 processo) | ~570 passos/s |
| cuju (M4) | ~3.700 passos/s por núcleo, ~20 mil com 10 núcleos; o nosso treino PPO completo faz ~7.200 |

**O cenário do torneio, `5_vs_5`:** goleiro + 4 de linha por lado, 3000 passos, dificuldade da IA
**0,05 para os dois times** — nossos companheiros controlados pela IA são tão fracos quanto os
adversários. A IA a 0,05 **quase não faz gol, nem contra um time parado** (DIARIO, 31/10). Um gol
**não** encerra a partida: volta a saída de bola e o jogo segue até o tempo acabar. A saída de bola
alterna entre os times de uma partida para a outra.

**Coordenadas:** x ∈ [-1, 1] (gols em x = ±1), y ∈ [-0,42, 0,42], com **y crescendo para baixo**
(então "top" é y negativo). As observações são **sempre do ponto de vista do nosso time**: somos
`left_team` e atacamos para x = +1, em qualquer lado do campo em que de fato joguemos — o motor
espelha posições e ações do time da direita. Uma política treinada na esquerda joga na direita sem
mudança, e é isso que viabiliza self-play.

**Layout do `simple115v2`:** 0–21 posições do nosso time (11 slots), 22–43 velocidades, 44–65
posições do adversário, 66–87 velocidades, 88–90 bola (x, y, z), 91–93 velocidade da bola, 94–96
posse em one-hot (ninguém/nós/eles), **97–107 one-hot do jogador ativo**, 108–114 one-hot do
`game_mode`. Em `5_vs_5` os slots 5–10 de cada time são sempre -1. O jogador 0 é sempre o goleiro.
**O que o vetor não tem:** placar, relógio, `sticky_actions`, papéis, cansaço — e a posição do
*meu* jogador como feature direta. As nossas observações (`obs_v1`, `obs_v2` em `treino/features.py`)
acrescentam o que precisamos; a mesma conversão vai dentro da submissão.

**Ações que surpreendem:** direções, sprint e dribble são **persistentes** (ficam ligadas até outra
direção, ou até `release direction` 14 / `release sprint` 15 / `release dribble` 18). `idle` (0)
**não** para o jogador. Passes e chutes são mirados pela direção atualmente mantida.
`obs["sticky_actions"]` mostra o que está ligado.

**Recompensa `checkpoints`:** +0,1 por cada uma de 10 zonas alcançadas **com a bola no pé**, cada
zona paga **uma vez por partida**, e um gol paga as zonas que faltavam. Em `5_vs_5`, depois do
primeiro ataque **não há mais shaping pelos 3000 passos restantes**. Shaping extra (posse, avanço,
perda de bola, peso do gol sofrido) está em `treino/ambiente.py`. **Recompensa só afeta o treino,
nunca a submissão.**

**Adversários no cuju:** o sufixo `_l<A>_r<B>` do cenário diz quantos agentes há em cada lado
(`5_vs_5_l4_r0` = 4 nossos contra a IA; `_l4_r4` = self-play). Um mesmo lote mistura cenários,
lados e dificuldades da IA. O `treino/ambiente.py` monta isso (IA, self-play com pool, template
scripted como adversário).

**Cenário próprio** (`referencia/gfootball-environment.md` §3.3 e `docs/custom-scenarios.md` do
cuju): um arquivo com `build_scenario(builder)` controla `game_duration`, dificuldades, `offsides`,
`end_episode_on_*` e jogadores `lazy`. É o caminho para um currículo de verdade. O torneio é sempre
`5_vs_5`.

---

## 6. Por que um trainer próprio

O GRF original roda uma partida por processo (~570 passos/s nesta máquina). O cuju roda o mesmo jogo
— bit a bit, mesmo commit de motor — em lote, na CPU ou na GPU, com tensores PyTorch e reset
automático. Esse formato pede um trainer pensado para lote, e por isso `treino/` tem PPO, ambiente,
avaliação e exportação próprios. O enunciado é explícito sobre o resto: self-play, liga, currículo,
shaping e vários jogadores *"é de vocês projetar"*.

**A avaliação que vale é sempre a arena** (GRF original + verificador oficial, na imagem do
`docker/Dockerfile.arena`). O treino no cuju transfere para ela (DIARIO, 31/10: a ordem dos agentes
no cuju se manteve no GRF original).

**Exportação:** o `treino/exportar.py` gera o `agent.py` em numpy puro (com a mesma `obs_np`
testada bit a bit contra o treino), os pesos em `.npz` e um **probe**. O agente é determinístico, com
**anticongelamento** (`--parado-max`, padrão 30 passos): com a bola imóvel há 3 s, ele sorteia da
própria rede, porque contra a IA a ação mais provável pode repetir "pare" até o fim da partida
(DIARIO, 03/11). Sempre conferir com
`arena.check`: o probe é a única defesa automática contra "funciona no treino, lixo no torneio" —
e já pegou um bug real (DIARIO, 31/10).

---

## 7. Armadilhas verificadas

### Do jogo e da arena

- **`5_vs_5` sempre termina pelo relógio** — 3000 passos e um gol não encerra. Sem o relógio na
  observação, o fim teria de ser tratado como truncamento (bootstrap com V da última observação).
  **No nosso trainer** o relógio (`steps_left`) está na observação e o fim é tratado como terminal
  de um MDP com tempo no estado; o bootstrap é a hipótese `b1_bootstrap`. O `done` do cuju não
  distingue o relógio de outros fins.
- **Nunca identifique jogadores pela posição na lista.** Uma linha de observação é um *slot de
  controle*, não um jogador fixo: com menos agentes que jogadores, o motor move o slot para o
  jogador mais relevante durante a partida. A identidade é `obs["active"]` (ou o one-hot 97–107).
- **Estatística de normalização tem que ser buffer da rede** (`NormCorrente` em `treino/rede.py`),
  exportada para o `.npz` da submissão — estatística guardada fora da rede não vai para o torneio.
- **Pixels não existem no torneio.** As partidas rodam sem renderização e renderizar não cabe nos
  20 ms. `simple115v2` e SMM servem porque são calculados do dict bruto.
- **Ação 19 (`builtin_ai`) não é aceita na arena.** Ela existe no `action_set` v2 e é tentadora como
  "delega para a IA", mas a submissão só pode devolver 0–18.
- **Renderizar é ~10 passos/s** contra ~570 sem render. `--video` é para uma ou duas partidas de
  ilustração, não para medir. Grave com `bash experimentos/scripts/video_partida.sh <A> <B> <pasta>`:
  o vídeo usa OpenGL, e dentro do contêiner o `xvfb-run` **trava** esperando um sinal do Xvfb (o
  script sobe o Xvfb à mão). No vídeo o nosso time é o **FRQ** (azul-claro, ataca para a direita)
  nas partidas pares. Os mp4 ficam fora do git, em `relatorio/video/`, organizados por fase do projeto, com um índice no `relatorio/video/LEIAME.md` que diz quem joga de que lado: o que ilustra o projeto (o v0 perdendo de 3–6 para o
  template) está no Google Drive, com link e miniatura no fim do `README.md`.
- **Partidas da arena não são reprodutíveis** gol a gol: cada uma usa uma seed nova do motor. Jogue
  partidas suficientes para ver tendência — e para o relatório, use os intervalos do `ratings.csv`.
  A seed fica no `matches.jsonl`, e `arena.match.play_specs(A, B, seed=...)` repete o placar **sem**
  render; com `video_path` a partida diverge (DIARIO, 05/11). Para gravar um tipo de resultado (uma
  derrota), rejogue a seed com vídeo e confira o placar.

### Do cuju e do treino

- **Tensores do cuju são buffers reaproveitados a cada passo**, e `tensor.numpy()` na CPU **não
  copia**. Guardar qualquer coisa do lote exige `.clone()`/`.copy()` (custou um probe reprovado).
- **Todas as partidas de um lote começam juntas.** Sem o `escalonar()` do `ambiente.py`, cada
  rollout veria uma única fase do jogo.
- **Lote grande pede muitos minibatches.** Com 4 minibatches o KL por update foi 0,001 e a política
  não saiu do aleatório (run A0); com 64, o PPO aprende. Olhe KL e clipfrac no `progresso.csv`.
- **Cada processo do cuju na GPU reserva ~8,9 GiB da 4090** só para os kernels: no máximo 2
  processos por GPU com 4.096 ambientes. A reserva cresce com os SMs: na 5070 Ti, um processo com
  4.096 ambientes ocupa 8,6 GiB no pico (medido, `b0_infra_5070ti`), então numa placa de 16 GB é 1
  processo por GPU.
- **Lote pequeno na GPU é lento:** um passo do cuju na GPU custa ~0,1 s com 64 ou com 1.024
  partidas. Avaliar 64 partidas na GPU levava ~10 min, 2/3 de um run de 100M na 5070 Ti. Com o
  treino na GPU, a avaliação roda numa cópia da rede na CPU (`avaliar_na_cpu`: na 5070 Ti, 1,1 min
  na CPU contra 10,3 na GPU, com o mesmo saldo sem sorteio), e o
  `baterias.lancar` divide os núcleos entre os runs simultâneos (`threads`/`torch_threads`). O
  portão do ciclo de gerações também roda na CPU.
- **`--gpus` segue o `nvidia-smi`** (o lançador fixa `CUDA_DEVICE_ORDER=PCI_BUS_ID`). Bateria que
  mede a máquina (`b0_infra`) vai com `--rotulo <placa>`, para uma máquina não sobrescrever a outra.

### Da máquina e das medições

- **O Mac dorme e o treino congela.** Após ~15 min sem teclado/mouse o macOS entra em "Idle Sleep"
  mesmo com a CPU a 100% — o processo para e o relógio interno (`perf_counter`) também. Treino
  longo no Mac: `caffeinate -is -w <pid>` (o `experimentos/scripts/baseline_cpu.sh` já faz).
  Diagnóstico: `pmset -g log | grep -E "Sleep|Wake"`.
- **O Mac da preparação (MacBook Air M4 do Fred) não tem ventoinha:** perde 15–20% de vazão sob carga longa.
- **Tempo de relógio não sobrevive ao paralelismo.** Um teste curto rodado junto com um treino
  derrubou o treino de ~10 mil para ~5 mil passos/s. Como o enunciado cobra **quanto tempo cada fase
  durou**, os tempos do relatório vêm de runs feitos **um de cada vez** (e o `ppo.py` registra o
  tempo de computação cronometrado).
- **Não edite um script bash enquanto ele roda** — o bash lê o arquivo aos pedaços e executa lixo.
- **A entity do W&B é `fredrelvas-ceia`, não `fredrelvas`.** Username e entity divergem; usar o
  username dá 404. O projeto `gfootball-projeto` é público (`USER_READ`) por decisão do Fred
  (01/11/2026): facilita a visualização na equipe. Configs e hipóteses ficam visíveis lá, então o link
  não é divulgado fora do grupo (não é grave se vazar: é um trabalho de faculdade).
- **O `.env` vale sobre o shell:** o `treino.ppo` e o `baterias.lancar` leem o `.env` da raiz e as
  variáveis dele têm precedência sobre as exportadas no terminal. A chave do W&B **nunca** deve ser
  impressa: ao inspecionar, `grep -v API_KEY .env`; nunca `env` cru.

---

## 8. O diário de bordo não é opcional

Releia a seção 1: o relatório cobra **quanto tempo cada fase do treino durou e o que determinou a
passagem para a seguinte**, e **os experimentos que não entraram no agente final, com o que motivou
cada mudança e contra o que ela foi comparada**.

Isso não se reconstrói no fim. É registro feito na hora. `experimentos/DIARIO.md` existe para
isso, e manter ele atualizado é parte do trabalho, não burocracia: cada entrada é material bruto
de uma frase do relatório.

Toda vez que um run terminar, uma decisão for tomada ou um experimento der errado, **escreva a
entrada antes de passar para a próxima coisa**. Inclua sempre: data, o que foi rodado (config,
seed, caminho do run, commit, link do W&B), quanto tempo levou, o que os números mostraram, e a
decisão que saiu dali. Um experimento abandonado é tão importante quanto um que funcionou — a seção
3 do relatório é feita deles.

**O diário tem de continuar legível para o grupo** (pedido do Fred, 02/11/2026). No topo há o índice
"Em uma tela", uma linha por entrada: é o que a equipe lê. Toda entrada nova ganha a sua linha
(entre os marcadores `<!-- indice -->`). As entradas são curtas: tabela grande de bateria vai para
`relatorio/dados/<bateria>/` e o diário fica com o link, os números que decidem e a decisão. O
`baterias.resumir --diario` e o `baterias.geracoes --diario` já escrevem assim (`baterias/diario.py`).

---

## 9. Como trabalhamos

**O Claude escreve o código direto nos arquivos** — algoritmo, política, infraestrutura,
ferramental, figuras e relatório. Combinado em 01/11/2026; vale para quem estiver operando. Não
precisa perguntar antes de implementar.

**Git fica com quem estiver operando.** Nada de `git commit` nem `git push` por iniciativa própria —
só quando a pessoa pedir explicitamente.

**Commits sem co-autoria.** Nenhuma linha `Co-Authored-By:` nem "Generated with Claude Code" em
commits ou PRs, mesmo quando o harness mandar incluí-las. Esta regra do grupo tem precedência.

**O repositório é só deste projeto** (ver o topo): nada de material, configs ou referências de
outras atividades da disciplina.

**Preferências da equipe para relatórios:**

1. **Curto e direto.** Um parágrafo por pergunta; começar enxuto em vez de escrever completo e
   cortar depois. Este relatório **exige** tabelas e gráficos (regra do enunciado), então a
   concisão vale para o texto, não para os dados.
2. **Cores categóricas nos gráficos** — matiz distinto por série (azul, laranja, verde-água,
   amarelo, magenta), nada de rampa ordinal de uma cor só, e rótulo direto na ponta da linha. Pasta
   de figuras só com PNG.
3. **Termos técnicos em inglês:** escrever **loss**, não "perda". Idem baseline, bootstrap, replay
   buffer, batch.
4. Cada explicação **abre dizendo o que se observa no gráfico**, e só depois entra no mecanismo.
5. O limite é de **6 páginas em coluna dupla** (03/11): **renderizar e conferir a contagem antes de
   entregar**. Cada figura e tabela tem de caber numa coluna ou valer a largura toda.
6. **Texto corrido, contando a evolução** (pedido do Fred, 17/11): parágrafos que dizem o que tentamos, o que vimos e o
   que mudou, em vez de tópicos separados ou listas. **Negrito só no início do parágrafo**, quando necessário, nunca
   no meio do texto. O relatório final não tem resumo. **Sem parênteses** no texto, nas legendas e nas tabelas: o que
   importa vai entre vírgulas, o resto sai; citações numeradas [1] e intervalos de confiança entre colchetes. **Sem dois
   pontos no meio do texto** (17/11): a frase vira duas, ou a explicação vai entre vírgulas. Na seção 1, cada item
   que o enunciado pede abre o seu parágrafo em negrito (Estados, Ações, Recompensa, Fim de episódio, Fator de
   desconto, Jogadores controlados), para o professor achar cada um.
7. **Fácil de acompanhar** (pedido do Fred, 23/11): cada seção abre dizendo o que vai responder; cada termo é explicado
   em palavras simples na primeira vez que aparece (cuju, arena, portão, âncora, enxame, IC 95%...); um ou dois
   números decisivos por parágrafo, e o resto vai para as tabelas; nomes de run nas tabelas e legendas, pouco no
   texto; parágrafos curtos; na seção 3, cada subseção é uma pergunta e termina com um parágrafo **Resposta.** curto.
   O caminho dos dados de cada figura e tabela vai num comentário HTML (`<!-- dados: ... -->`), que o
   `md_para_html.py` tira do PDF.
8. **Tabelas e legendas como num artigo em LaTeX** (pedido do Fred, 23/11): estilo booktabs, com filetes só em cima, sob
   o cabeçalho e embaixo; cabeçalho e células de texto com maiúscula inicial; colunas de número alinhadas à direita
   (`---:` no separador). A legenda vai **embaixo** da tabela e da figura, começando por `Tabela n: ` ou `Figura n: `,
   sem negrito. A fonte continua sem serifa, Helvetica 10pt: a Times foi testada em 24/11 e o Fred não gostou.
   **Tabela na largura toda fecha a página** (24/11): no meio da página, o leitor não sabe se o texto continua na outra
   coluna ou depois da tabela. O `md_para_html.py` tira a tabela das colunas e quebra a página depois dela. No `.md`,
   ela vai logo depois do parágrafo que enche a página, e duas seguidas fecham a página juntas. Toda mudança de texto
   mexe nisso: renderizar e conferir onde cada tabela caiu.

**Pipeline de relatório** em `ferramentas/`: `grafico.py` é o motor de SVG puro (sem matplotlib) e
`figuras_preparacao.py` é o modelo de script de figuras (lê os CSVs de `relatorio/dados/` e de `runs/`) — **copie e
troque as séries**, o motor não precisa mudar. Depois `svg_para_png.py` (via `qlmanage`) e
`md_para_html.py` seguido do Chrome headless com `--print-to-pdf`. A máquina não tem pandoc, LaTeX
nem matplotlib, e o `pip` do sistema falha com erro de SSL (o `uv` funciona). Detalhes em
`ferramentas/README.md`. **Sempre renderizar e olhar a figura antes de dar por pronta.**

---

## 10. Próximos passos

1. ~~Primeiro commit e push~~ — feito em 02/11/2026 (`7215fb5`). O código chega às máquinas por
   `git clone`/`git pull`. Um colaborador com **duas RTX 5070 Ti** (WSL2) passou no setup em 02/11 e
   roda a `b0_infra` numa GPU, sozinha (`--rotulo 5070ti`); depois, as duas placas com um run cada.
2. **Acesso às 4090** (LAB150, liberado em 03/11): é uma fila SLURM, com 1 job por pessoa e 1 RTX 4090
   por job; desde 19/11, 2 jobs por pessoa, conferido com o `sacctmgr show assoc`, sem Docker. Os scripts estão em `remoto/lab150/`: `instalar.sh` na máquina de acesso,
   `checar.sbatch` (testes e vazão com 1 e 2 processos na placa) e `bateria.sbatch` (uma bateria por
   job). Roteiro em `remoto/README.md`. A `b0_infra` inteira não é pré-requisito: o `checar` e o
   `progresso.csv` da primeira bateria medem a placa.
3. **`b1_ppo` rodou em 03/11** (6 braços): **controlar 1 jogador** (`b1_agentes1`) aprendeu a chutar,
   foi o melhor contra a IA e empatou com o template na arena, mas perde do `b1_gamma997` (4
   jogadores) no confronto direto. A **`b1c_um_jogador`** decide 1 × 4 com o mesmo treino (1→1, 1→4,
   4→4, 200M cada). O panorama e a ordem das baterias estão em `baterias/README.md` (revisão de 03/11,
   DIARIO): só o crucial fica na fila, `b1c` → campeão → `b2` (imitar o template com 1 jogador) e
   `b3` (controle × liga) → gerações, se a liga vencer. O que só vale dependendo dos resultados
   (`b4`, `b5`, variações de `b1`/`b2`/`b3`) está em `baterias/adiadas/`.
4. **Campeão** (`runs/campeao.pt`; no Mac do Fred hoje é o v0, provisório, com cópia versionada em
   `relatorio/dados/preparacao/v0.pt`). Os runs que partem dele controlam os mesmos jogadores (o
   lançador lê o número do checkpoint). O **ciclo de gerações** (`python -m baterias.geracoes
   baterias/geracoes.yml`) promove um campeão novo só se ele vencer o atual com IC 95% > 0 sem piorar
   contra os anteriores, o template e a IA. Um agente só substitui o `my_team/` se **vencer o
   template** no torneio da arena.
5. Destilar o MPC-oráculo na política (a hipótese de maior valor esperado, ainda sem código).
6. `b6_jogadores` (jogadores especializados: rede compartilhada × papel como entrada × cabeça por
   jogador × uma rede por jogador), para comparar com os times especializados da `b5`. Sem código
   ainda; plano em `baterias/README.md`.

---

## 11. Estado em 01/11/2026

- **O treino roda no cuju** (github.com/AndreKoraleski/cuju, recomendado pelo professor), na CPU do
  Mac ou nas RTX 4090 que o professor vai liberar por SSH. A arena roda na imagem própria
  `anticuju-arena:latest` (GRF original + verificador oficial). Detalhes, números e decisões:
  `relatorio/RELATORIO_PREPARACAO.md` e `experimentos/DIARIO.md`.
- **Resultados de 31/10** (Mac M4, uma seed):
  - Baseline B (BC da IA + PPO, 25M passos, ~57 min de CPU) chegou a +1,00 contra a IA no cuju e fez
    4V 3E 3D no GRF original. O PPO do zero (A) estacionou abaixo de zero.
  - **O template scripted (até 04/11 o `my_team/`, hoje em `experimentos/adversarios/template/`) vencia
    todos os nossos agentes treinados** (torneio local: 1416 contra 1023 do B). Em 04/11 a receita v2
    o venceu por +3,02 ± 0,81 em 60 partidas na arena e virou o `my_team/` (DIARIO, 04/11); em 05/11 o
    1→4 (a mesma receita e mais 100M controlando os 4 jogadores) a venceu por +3,80 e tomou o lugar
    dela (DIARIO, 05/11); em 07/11, entre 5 seeds do 1→4, ficou a s3, e em 08/11 a liga, que vence a s3 por +8,65 e é a melhor
    das nossas contra o GRF MARL (DIARIO, 07/11), e na mesma noite o aluno do PassingMain_v2, o 1º no torneio contra
    o GRF MARL (DIARIO, 08/11). Em 09/11, o aluno com 100M de PPO e KL fixo para o professor
    (`b4b_kl_fixo_s2`), o 1º de 37 no GRF MARL e sem derrota contra nenhum dos 9 (DIARIO, 09/11). Em 03/11, o
    `b1_agentes1` (1 jogador, 100M passos na GPU) foi o primeiro a empatar com ele: −0,2 ± 0,5 de
    saldo por partida em 46 partidas na arena (DIARIO, 03/11).
  - `obs_v2` (features egocêntricas) melhora o BC do template de 85% para 93% de acerto.
  - O MPC com modelo de mundo aprendido piora a política; com o simulador como modelo (oráculo,
    H=16) melhora (+0,56 → +1,06).
- **Em 10/11:**
  - a memória da partida foi implementada (`treino/memoria.py`, `memoria=true aux_adv=0.05`, braço
    `b4c_memoria`);
  - a `b4c_kl_fixo` roda no LAB150 (job 234);
  - a destilação do planejador não entrou;
  - o Omega Student, de outra equipe (André), vence os nossos no cuju (+0,66 contra o `my_team`, +0,88 contra os 4
    melhores; DIARIO, 10/11). O modelo dele fica fora do git (`teams/omega_aluno`, montado por nós só com o aluno).
- **Em 11–12/11:** o LAB150 não tem Docker: a escolha do `my_team` passou a ser por um torneio no cuju no lab
  (`experimentos/scripts/torneio_cuju.py`, com reservados e estilo), e a arena no Mac só confirma o vencedor. O
  `my_team` virou o principal da liga, rodada 1, e depois o da rodada 2 (DIARIO, 12/11). Rodada 3 (`b8d_liga_r3`, sem
  KL): o estilo se solta (42% → 16% de ações iguais às do PassingMain_v2), mas o time piora em tudo e não passa;
  nenhum exploiter da rodada 2 (conta do Daniel) acha buraco. Rodada 4 (`b8e_liga_r4`): KL 0,02, o meio-termo; passa no portão e vira o `my_team` em 13/11. Em 20/11, o treino longo com âncora e γ = 0,997 (`b11_longo_gamma997`, 1,5B a partir do r4) vence o r4 por +1,05 [+0,84, +1,25] no portão e vira o `my_team`. Em 25/11, o `r8_jogada02` do Daniel (1,5B a partir do b11, com o passe curto e 0,2 a mais no gol de posse com passe) vira o `my_team`: no torneio de 24–25/11, com 2.048 partidas por par, vence o b11 por +0,30 [+0,22, +0,37], empata com o `r7_lr1e4` e faz +3,07 contra os 9 GRF MARL. Em 29/11, o `r10_de_sopa` do Daniel vira o `my_team`, com o nome DFDMv2: a média dos pesos de quatro continuações do b11 (`r7_lr1e4`, `r8_jogada02`, `b15_controle_lr1e4_s2`, `b15_passe_lr3e5`) e mais 1,5B com a receita do r8. Vence o r8 por +0,41 [+0,27, +0,55] no cuju em 512 partidas, empata com ele na arena em 60, +0,07 [−0,33, +0,46], e vence o Omega em 20 de 20. O lab permitia 1 job por pessoa; desde 19/11, 2.
  Toda fila termina com `experimentos/scripts/fechamento.py` (torneio + portão, exportação, exploiters, na CPU); no Mac, só o
  `arena.check` de quem virar `my_team`. Medir sempre vício (reservados) e estilo (pedido do Fred). Desde 19/11, o portão tem dois grupos de reservados, o antigo, de enxame, e o de estilos diferentes, e quem passa roda as checagens do começo: estátuas, aleatório, IA em 5 dificuldades e campo espelhado.
- **Decisão de modelagem:** fim de partida **terminal**, com o relógio na observação (MDP com tempo
  no estado). O bootstrap é a hipótese `b1_bootstrap`.
- Primeiro commit (`7215fb5`, 02/11/2026) em `github.com/FredRelvas/anticuju` (privado até 30/11, público desde então).
