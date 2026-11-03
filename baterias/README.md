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
| `b1_ppo` | O que o PPO precisa para jogar 5v5 (jogadores, recompensa, defesa, observação egocêntrica, γ, fim, entropia, passos de gradiente, rede, lote)? | 19 | 100M | b0 | os 2–3 melhores → `b1b_confirma` |
| `b1b_confirma` | As melhorias de b1 se mantêm em 3 seeds? E combinadas? | 4×3 | 100M | b1 | **campeão** → `runs/campeao.pt` |
| `b2_imitacao` | Imitar acelera o PPO? A IA do GRF (rótulos do IDM) ou o template scripted (rótulos exatos, obs v1/v2)? Quanto de âncora KL? | 5 CPU + 7 | 100M | — (paralelo a b1) | se BC+PPO > zero, vira o ponto de partida do campeão |
| `b3_selfplay` | Contra quem treinar: IA 0,05, IA mais difícil, self-play, pool, **template scripted**, liga? | 7 | 200M | campeão | o vencedor do **torneio entre snapshots** (não a recompensa) |
| `b4_mundo` | Por que o MPC piorou no Mac: modelo ou valor? (oráculo = simulador como modelo; margem conservadora; modelo residual) | 6 CPU | — | campeão | se o oráculo ganhar, investir em modelo melhor; se não, em crítico melhor |
| `b5_estilos` | Especialistas como sparrings: defensor e atacante (com uma rodada de coevolução) e um principal treinado contra eles, comparado com um controle sem eles | 6 | 100–200M | campeão | o principal, se vencer o controle, o campeão anterior e o template |
| **gerações** (`geracoes.yml`) | O self-play que "vai sempre melhorando": candidatos a partir do campeão contra todos os campeões anteriores (+ especialistas, template, IA); promove só quem vence o campeão com IC 95% > 0 sem piorar contra os anteriores, o template e a IA | 2 por geração | 50M | campeão (e a b5, opcional) | um campeão novo por geração; para após 3 gerações sem promoção |

**Campeão:** depois de `b1b` (ou `b2`), copie o melhor `.pt` para `runs/campeao.pt`. Os runs de
`b3`, `b4` e `b5` têm `requer: [runs/campeao.pt]` e esperam por ele, e o ciclo de gerações parte
dele (`campeao_inicial` em `geracoes.yml`). No Mac, hoje, `runs/campeao.pt` é o v0 (provisório).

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
- b1b (4 × 3 seeds × 100M = 1,2B): ~34 GPU-hora.
- b2 (7 × 100M na GPU + imitação na CPU): ~20 GPU-hora.
- b3 (7 × 200M = 1,4B): ~40 GPU-hora.
- b5 (4 × 100M + 2 × 200M = 0,8B): ~23 GPU-hora.
- Gerações: ~100M por geração (2 candidatos de 50M) + portão: ~3 GPU-hora por geração.

Esses números supõem a vazão por processo acima. Se a b0 medir o dobro, tudo cai pela metade.

**Medido na RTX 5070 Ti** (`b0_infra_5070ti`, 02/11; `relatorio/dados/b0_infra_5070ti/vazao.csv`): o
treino com 4.096 × 64 faz **14,7 mil passos/s**, 88% da vazão crua (o update pesa pouco na GPU).
Um run de 100M leva ~1,9 h de treino, mais 8 min de `escalonar` e ~20–40 min de avaliações na CPU:
**~2,5 h**. Cabe 1 processo por placa de 16 GB (8,6 GiB no pico). A b1 inteira dá ~48 GPU-hora numa
5070 Ti. Na 4090, a b0 dela mede de novo; atenção à memória com 2 processos por placa (~8,9 GiB
de reserva do cuju + ~2,7 GiB de lote e rede cada, perto dos 24 GB).

Se o tempo de máquina for curto, a prioridade é: `b0` → `b1_ref`, `b1_agentes1`, `b1_shaping`,
`b1_gamma997`, `b1_bootstrap`, `b1_mb256` → `b2_bc_kl02` × `b2_tpl_ppo4` × `b2_zero` → `b3_sp50` × `b3_ia_dificil`.

**Depois da b1 (03/11):** controlar 1 jogador foi o melhor contra a IA e o template, mas perde de um
agente de 4 jogadores no confronto direto (DIARIO, 03/11). A segunda leva é a `b1c_um_jogador.yml`:
1 ou 4 jogadores com o mesmo treino (1→1, 1→4 e 4→4, 200M cada, partindo de runs da `b1`) e o que
melhora o de 1 jogador (2 seeds de confirmação, treino contra o template, 2 jogadores, γ=0,997). São 8 runs, ~9 h
nas duas 5070 Ti. Se o campeão passar a ser de 1 jogador, as baterias que partem dele (`b3`, `b5`,
gerações) precisam de `agentes: 1` no YAML: o `init` não traz o número de jogadores (o `ppo.py`
avisa quando os dois divergem).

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
bash baterias/avaliar_arena.sh b1 runs/b1_ppo/b1_ref_s1/melhor.pt runs/b1_ppo/b1_gamma997_s1/melhor.pt
```

Isso exporta cada `.pt` para uma submissão (com probe), roda o `arena.check`, joga 10 partidas
contra a IA no **GRF real** e um torneio entre eles e o agente scriptado do template.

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
- **Sorteio de adversários por dificuldade (PFSP):** hoje o pool sorteia por igual. O certo é jogar mais
  contra quem ainda nos vence.
- **Crítico centralizado (MAPPO) e recompensa de time:** hoje cada agente tem seu valor (IPPO). Como a
  `simple115v2` já vê o campo inteiro, a diferença deve ser pequena, mas é barata de testar.
- **Memória (LSTM ou pilha de 4 observações):** o GRF tem inércia e animações que a observação de um
  passo não mostra.
- **Destilar o MPC-oráculo na política (iteração de especialista, estilo AlphaZero). É a de maior
  valor esperado.** No Mac, o MPC com o simulador como modelo (H=16) levou a política B de +0,56 para
  +1,06 nas mesmas 32 partidas. O oráculo não cabe na arena (22–37 ms por decisão, e a arena não tem o
  cuju), mas as escolhas dele podem virar alvo de treino da rede. O loop: jogar com o MPC-oráculo na
  GPU, gravar (obs, ação escolhida), BC/KL da política em direção a essas escolhas, repetir.
- **Modelo de mundo aprendido, além do MPC:** (a) ensemble com incerteza, para não trocar a ação onde o
  modelo não sabe (a falha observada); (b) treino com perda em vários passos; (c) dados com mais
  diversidade de ação (chutes e passes); (d) modelo por entidades (transformer sobre jogadores e bola);
  (e) Dyna/MBPO só depois que o MPC com o modelo aprendido parar de piorar a política.