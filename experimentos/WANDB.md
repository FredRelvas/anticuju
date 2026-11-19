# Colinha do W&B: o que filtrar e como ler

Projeto: [wandb.ai/fredrelvas-ceia/gfootball-projeto](https://wandb.ai/fredrelvas-ceia/gfootball-projeto)
(público, mas o link não sai do grupo). Os runs são agrupados por bateria (*Group*), e a hipótese de
cada um fica nas notas. O eixo x é sempre `passos` de ambiente.

## Como filtrar

1. Abra o projeto. A tela que aparece é o **Workspace**: runs à esquerda, painéis à direita.
2. Na caixa de busca **de painéis** (lupa, no topo da área dos gráficos), cole um dos filtros abaixo.
   Ela aceita regex; se nada aparecer, ligue o modo regex (ícone `.*`) ou busque uma palavra só.
3. Para ver só uma bateria: na busca **de runs** (à esquerda), digite o prefixo (`b1_`, `b2_`...), ou
   agrupe por *Group*.
4. Curva de treino ruidosa: aumente o *smoothing* (configurações do painel ou do workspace).
5. Salve a vista filtrada no menu de *views* do topo, para não digitar de novo.

O filtro do núcleo, pronto para copiar:

```
aval/(det|est|tpl)_(saldo|chutes)$|^(ent|kl|clipfrac|explained_var)$
```

Na tabela abaixo, as barras `|` aparecem como `\|` no arquivo cru por causa da tabela em markdown.
Copie da página renderizada (GitHub) ou tire as barras invertidas.

| filtro | quando usar |
|---|---|
| `aval/(det\|est\|tpl)_(saldo\|chutes)$\|^(ent\|kl\|clipfrac\|explained_var)$` | **o núcleo** (10 painéis): sempre |
| `^(explained_var\|vf\|pg\|grad_norm\|kl\|clipfrac\|ent\|sps)$` | saúde do treino PPO |
| `aval/det_(maior_impasse_s\|parada_deles\|parada_nossa\|acao_dominante\|acao_dominante_id)$` | a bola parada e o congelamento |
| `aval/(det\|tpl)_(posse_nossa\|territorio\|gols_pro\|gols_contra)$` | o que explica o placar |
| `aval/det_(enxame\|dist_companheiros_m\|amplitude_papeis\|x_j[1-4]\|nossos_perto_bola)$` | jogo de time (só com 2 ou 4 jogadores) |
| `aval/(det_\|vs_.*_)(passes_curtos\|bolas_longas)$` | passe curto certo e chutão por partida (b13, a partir de 19/11) |
| `aval/vs_` | contra outras redes (só em runs com `avaliar_contra`) |

Nos nomes com `aval/`, o prefixo diz contra quem e como o agente jogou:

| prefixo | adversário | como o nosso agente escolhe a ação |
|---|---|---|
| `det_` | IA do jogo a 0,05 (a do torneio) | sempre a mais provável |
| `est_` | IA do jogo a 0,05 | sorteando pelas probabilidades da rede (como no treino) |
| `tpl_` | o template scripted do professor | sempre a mais provável |
| `vs_<nome>_` | outra rede nossa | sempre a mais provável |

Cada avaliação joga 64 partidas inteiras com seeds fixas (as mesmas a cada vez), a cada ~5M passos.
A submissão joga como o `det_` mais o anticongelamento, então o `det_` subestima o agente quando ele
trava.

## O núcleo: o que cada gráfico diz

| gráfico | o que é | como ler | referência (nossos runs) |
|---|---|---|---|
| `aval/det_saldo` | gols pró − contra por partida contra a IA 0,05 | o progresso principal. Satura nos agentes fortes | `b1_ref` +1,0; `b1_agentes1` +6,8 |
| `aval/est_saldo` | o mesmo, sorteando a ação | `det` bem abaixo de `est`: a política determinística trava (congelamento). `est` bem abaixo de `det`: ainda muito aleatória | — |
| `aval/tpl_saldo` | saldo contra o template | **o que mais prevê o torneio**, porque não satura | 4 jogadores −3 a −4; `b1_agentes1` ~0 |
| `aval/*_chutes` | chutes por partida do jogador com a bola | marca quando o agente aprende a finalizar: de ~0 para dezenas | 4 jogadores 0–25; 1 jogador ~50 |
| `ent` | entropia da política. 2,94 = as 19 ações por igual | cai devagar = o agente passa a decidir. Despencar cedo = parou de explorar (colapso prematuro) | 1 jogador cai para ~1,8; 4 jogadores ~2,4; partindo da imitação começa em ~0,3 |
| `kl` | quanto a política muda a cada update | ~0,003–0,006 é o normal. Perto de 0 = parou de aprender. Picos = saltos grandes | cai para ~0,001 no último quarto, porque a taxa de aprendizado desce a 3e-5 |
| `clipfrac` | fração das amostras em que o PPO cortou a mudança (limite de 20%) | alta e persistente = taxa de aprendizado alta demais. ~0 = nada muda | 0,06 no começo, ~0,002 no fim |
| `explained_var` | quanto o crítico explica dos retornos. 1 = perfeito, 0 = inútil, < 0 = atrapalha | começa negativo e sobe. **Uma queda súbita costuma anteceder o colapso** (vem antes do saldo cair) | 0,8–0,93 nos runs bons |

## Diagnóstico (quando algo parece errado)

| gráfico | o que é | como ler |
|---|---|---|
| `vf` | loss do crítico | deve cair e estabilizar; explosões acompanham quedas do `explained_var` |
| `pg` | loss da política | olhe a tendência, nunca o valor |
| `grad_norm` | tamanho do gradiente antes do corte (0,5) | picos = updates instáveis (ex.: a taxa que volta a 3e-4 numa fase 2, a saída da imitação) |
| `sps` | passos de ambiente por segundo | saúde da máquina: ~15 mil numa 5070 Ti, ~25 mil numa 4090; uma queda = outro processo dividindo a máquina |
| `beta_kl`, `kl_ref` | peso e tamanho da âncora para a política de referência (a imitação, na `b2`) | `beta_kl` vai a zero em `kl_passos`; depois disso, o agente pode se afastar da imitação |
| `gols_pro`, `gols_contra` (sem `aval/`) | gols nas partidas do próprio treino | parecido com o saldo, mas mistura adversários (self-play, template) e é ruidoso |
| `aval/det_maior_impasse_s` | maior trecho de bola parada, em segundos, nas 64 partidas | centenas de segundos = alguma partida travou. É o máximo, então uma partida basta |
| `aval/det_parada_deles`, `_nossa` | fração do tempo com a bola parada no pé de cada time | a prevalência do impasse (o `b1_ref` chegou a 32% no pé deles) |
| `aval/det_acao_dominante`, `_id` | fração da ação mais usada e qual é (tabela abaixo) | o verificador da arena avisa acima de 90%. `_id` = 14 com o saldo travado = congelamento |
| `aval/*_posse_nossa`, `territorio` | posse e posição média da bola (x > 0 = campo deles) | explicam o placar: muita posse e saldo baixo = não finaliza |
| `aval/tpl_gols_contra` | gols sofridos do template | a defesa contra quem ataca (o `b1_agentes1` sofre 4,7) |
| `aval/*_linha_fundo` | bolas que mandamos pela linha de fundo deles, por partida | ~0,3 contra a IA; 4 a 6 contra um adversário que avança (o ataque corre reto e sai sem chutar) |
| `aval/*_escanteios` | escanteios a nosso favor, por partida | — |

**Padrões que já vimos:**
- **Congelamento contra a IA:** `det_saldo` muito abaixo de `est_saldo`, `det_maior_impasse_s` alto e ação dominante 14 (DIARIO, 03/11).
- **Parou de aprender:** `kl` e `clipfrac` perto de 0 com o saldo parado. No fim de cada run isso é a taxa de aprendizado descendo, e é esperado.
- **Colapso:** o `explained_var` despenca e o `vf` explode, depois o saldo cai. É hora de olhar o último checkpoint bom.

**Pode ignorar:** `lr` e `ent_coef` (são a programação, conhecida de antemão), `update`, `minutos`,
`partidas`, `sps_rollout`, `aval/*_segundos`, `aval/*_partidas`, e `recompensa_por_passo`, que muda
com o shaping e não compara runs diferentes.

## As 19 ações (para o `acao_dominante_id`)

| id | ação | id | ação | id | ação |
|---|---|---|---|---|---|
| 0 | idle (não para o jogador) | 7 | baixo | 14 | solta a direção (para) |
| 1 | esquerda | 8 | baixo-esquerda | 15 | solta o sprint |
| 2 | cima-esquerda | 9 | passe longo | 16 | carrinho |
| 3 | cima | 10 | passe alto | 17 | drible |
| 4 | cima-direita | 11 | passe curto | 18 | solta o drible |
| 5 | **direita (rumo ao gol deles)** | 12 | **chute** | | |
| 6 | baixo-direita | 13 | sprint | | |

Direções, sprint e drible ficam ligados até outra direção ou a ação de soltar (14, 15, 18).
