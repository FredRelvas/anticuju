# Trabalhar nas máquinas com RTX 4090 (SSH)

## LAB150: as 4090 do professor (fila SLURM)

Acesso liberado em 03/11/2026. O endereço, a porta e o login estão no manual do LAB150 que o professor
entregou (cópia local, fora do git). Não é uma máquina com GPUs para usar direto, e sim uma **fila**:

- você entra numa **máquina de acesso** sem GPU (edita, instala, lê resultados) e manda **jobs**;
- **1 job por pessoa** ao mesmo tempo, **1 RTX 4090 por job**, até 2 dias por job;
- sem `sudo` nem Docker; o `nvidia-smi` pode responder "permissão negada", e o `remoto/setup.sh` não
  serve lá (precisa de GPU na sessão);
- se o PC da sala cair, o job **recomeça do zero**: o lançador retoma (runs com `resumo.json` são
  pulados e o PPO continua do último `retomada.pt`).

```bash
# uma vez, na máquina de acesso (o repositório é público desde 30/11: o clone não pede credencial)
git clone https://github.com/FredRelvas/anticuju.git ~/anticuju && cd ~/anticuju
bash remoto/lab150/instalar.sh                 # uv + venv com as versões fixas, na pasta pessoal

# cada bateria é um job (os argumentos vão para o baterias.lancar; --gpus 0 = a placa do job).
# --checar roda antes, no mesmo job, os testes da placa (~5 min: núcleos, autotestes, vazão); se um
# falhar, a bateria não começa. Só os testes: sbatch remoto/lab150/checar.sbatch
git pull
sbatch remoto/lab150/bateria.sbatch --checar baterias/b2_imitacao.yml --gpus 0 --por-gpu 1 --cpu-paralelos 2
squeue -u $USER                                # PD = esperando, R = rodando; scancel <JOBID> para cancelar
tail -f ~/runs/anticuju-bateria-<JOBID>.out
```

**Job longo com fila dinâmica (`remoto/lab150/fila.sbatch`), o modo padrão desde 03/11.** O gargalo
do laboratório é conseguir a placa (1 job por pessoa, poucos PCs ligados), não o limite de tempo
(2 dias por job). O job pega a 4090, roda os testes e passa pelos comandos de `~/fila/fila.txt`
(fora do clone; uma linha por comando, como `python -m baterias.lancar baterias/b3_selfplay.yml
--gpus 0 --por-gpu 1`). Para acrescentar trabalho com o job rodando, basta editar o arquivo: no fim
de cada passada ele faz `git pull` e, se a fila mudou, passa por ela de novo. Repetir uma linha é
seguro, porque o lançador pula o que já terminou. Se a fila não mudou numa passada inteira, o job
termina e libera a placa; uma linha `PARAR` encerra antes. Não segure dependências com truques no
meio de uma bateria: se nada estiver rodando e um run esperar um arquivo que não existe, o lançador
encerra a bateria (foi o que derrubou o PPO v2 da `b2` no job 154).

**Toda fila termina com o fechamento** (desde 12/11, pedido do Fred: cada job entrega o resultado completo e
validado, sem passo no Mac). Depois das linhas de treino, a última linha é:

```bash
python experimentos/scripts/fechamento.py --contas /home/<outra conta>/anticuju/runs
```

Na CPU, ainda dentro do job, ele acha sozinho:
- **o campeão:** o checkpoint de onde o `my_team/` foi exportado;
- **os runs terminados que ainda não foram avaliados,** nesta conta e nas outras listadas.

E faz:
- **o torneio no cuju** com os reservados, o estilo e o veredito do portão;
- **a exportação conferida** de quem PASSA;
- **o confronto de cada exploiter** contra o campeão.

Tudo sai em `runs/fechamento/<data-hora>/LEIA.md`, que também vai para o log do job. No Mac fica só o `arena.check`
de quem virar `my_team`. A pasta `~/anticuju` de cada conta é legível pelas outras, e o `.env` não é. Para começar
o registro sem reavaliar o que já foi visto, use `fechamento.py --so-marcar`.

```bash
sbatch ~/fila/fila.sbatch                   # ou remoto/lab150/fila.sbatch depois do commit
tail -f ~/runs/anticuju-fila-<JOBID>.out
ssh lab150 bash -s < remoto/lab150/estado.sh  # do Mac: job, GPU, run em andamento e quanto falta
```

**Um run por job (`--por-gpu 1`).** Medido na primeira hora (03/11, job 154): o cuju cru faz 25,1 mil
passos/s com 4.096 partidas e ocupa 11,0 GB; dois processos juntos somam 23,4 mil (11,7 + 11,7) e
ocupam 21,8 GB só com o jogo. Não rende mais, e com o PPO por cima passaria dos 24 GB.

Os jobs pedem 12 núcleos (o máximo por job) e 48 GB (`checar` 32 GB) e 8 h de limite (`sbatch -t HH:MM:SS ...` muda).
Os resultados ficam em `~/anticuju/runs/<bateria>/` e voltam para o Mac por `rsync` (seção "Trazer
resultados") ou pelo pacote (`baterias.empacotar`). Com uma conta por membro da equipe, são até 4
jobs (4 placas) ao mesmo tempo.


## O fluxo combinado

**O código vai por git, roda na máquina dentro de um `tmux`, e os resultados voltam por `rsync`.**

```
 Mac (ou qualquer um do grupo)                   máquina com 4090
 ─────────────────────────────                   ────────────────
 git commit + git push      ──── GitHub ────►    git pull
                                                 tmux: python -m baterias.lancar baterias/bN.yml
 rsync (CSV, JSON, .pt finais) ◄──────────────   runs/<bateria>/<run>/
 bash baterias/avaliar_arena.sh  (GRF real)
```

Por que não rodar "daqui" (um `ssh maquina python ...` preso ao terminal):

- **O treino não pode depender do Mac.** Se ele dormir (dormiu duas vezes em 31/10) ou a conexão
  cair, um processo preso à sessão SSH morre junto. Dentro do `tmux`, na máquina, ele continua.
- **Cada run fica ligado a um commit.** O `meta.json` de cada run grava o hash e marca o run como
  "sujo" se havia mudança não commitada. É o "runs identificados" que o relatório exige.
- **O grupo vê e participa.** Qualquer um dos 4 pode dar `git pull` e lançar ou acompanhar uma bateria.

Os dois jeitos não se excluem. Do Mac dá para (e o Claude Code consegue) **operar a máquina por
comandos `ssh`** (atualizar o código, abrir a bateria num `tmux`, ler os logs, trazer os
resultados), enquanto os processos vivem e morrem lá.

**Plano B, para iterar rápido sem commitar cada correção:** sincronize a árvore de trabalho com
`rsync -av --exclude runs/ --exclude .venv/ --exclude teams/ --exclude .git/ ./ maquina:anticuju/`.
Os runs saem marcados como sujos no `meta.json`. Antes de qualquer resultado ir para o relatório,
commite e rode de novo a partir do commit.

## O que perguntar ao professor antes

- SO, driver NVIDIA e versão do CUDA. O cuju 0.1.0 pede torch ≥ 2.3 com CUDA, e o wheel traz o
  kernel para sm_89 (a 4090).
- Python puro com `uv`/venv (o caminho deste setup) ou Docker com `nvidia-container-toolkit`.
- Se a GPU é **exclusiva** ou compartilhada. Cada processo do cuju reserva ~8,9 GiB da 4090 só para
  os kernels (ver `baterias/README.md`).
- Limite de sessão, se dá para usar `tmux`, disco persistente para `runs/`.
- Saída para a internet (GitHub, PyPI, W&B). Sem PyPI, leve um wheelhouse
  (`uv pip download -r requirements-treino.txt`).

## Atalho de SSH (no Mac de cada um)

```
# ~/.ssh/config
Host rl4090
    HostName <endereço que o professor passar>
    User <usuário>
    IdentityFile ~/.ssh/id_ed25519
    ControlMaster auto                  # reaproveita a conexão: comandos seguidos sem novo login
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 4h
    ServerAliveInterval 60
```

## Acesso ao repositório

Desde 30/11 o repositório é público, e o `git clone`/`git pull` não pede credencial. Até lá ele era privado, e a
máquina remota precisava de uma credencial do GitHub. Para dar `git push` de uma máquina remota, escolha uma:

- **Deploy key só de leitura** (recomendado numa máquina compartilhada): `ssh-keygen -t ed25519 -f
  ~/.ssh/anticuju -N ""` na máquina, e cadastre o `.pub` em *Settings → Deploy keys* do repositório
  (sem permissão de escrita). Clone com `git clone git@github.com:FredRelvas/anticuju.git`, usando
  `GIT_SSH_COMMAND="ssh -i ~/.ssh/anticuju"` ou uma entrada no `~/.ssh/config` da máquina.
- **Token pessoal de curta duração**, só com leitura deste repositório (*fine-grained token*), usado
  no `git clone https://<token>@github.com/...`. Apague-o depois e não o deixe no histórico do shell.
- **`gh auth login`** na máquina, só se ela for de uso exclusivo seu.

Não deixe credencial com permissão de escrita numa máquina que outros usam.

## Primeira sessão

```bash
ssh rl4090
git clone https://github.com/FredRelvas/anticuju.git && cd anticuju
bash remoto/setup.sh                      # venv com versões fixas, cuju.check na GPU, testes, vazão crua
exit
scp .env rl4090:anticuju/.env             # do Mac: chave do W&B (nunca commitar)
ssh rl4090 'cd anticuju && tmux new -d -s b0 "source .venv/bin/activate && python -m baterias.lancar baterias/b0_infra.yml --gpus 0 --por-gpu 1 --rotulo 4090"'
```

A `b0_infra` mede a placa, então cada máquina grava a sua em `runs/b0_infra_<rotulo>/` e uma não
sobrescreve a outra.

## No dia a dia

```bash
ssh rl4090 'cd anticuju && git pull'                                    # código novo
ssh rl4090 'cd anticuju && tmux new -d -s b1 "source .venv/bin/activate && python -m baterias.lancar baterias/b1_ppo.yml --gpus 0 --por-gpu 2"'
ssh rl4090 'cd anticuju && cat runs/b1_ppo/status.json && nvidia-smi'   # andamento
ssh rl4090 'cd anticuju && tail -3 runs/b1_ppo/logs/b1_ref_s1.log'      # um run
ssh -t rl4090 tmux attach -t b1                                         # entrar na sessão (Ctrl-b d sai)
```

As curvas também aparecem no W&B (projeto público
[fredrelvas-ceia/gfootball-projeto](https://wandb.ai/fredrelvas-ceia/gfootball-projeto)), desde
que a máquina tenha internet. Elas são logadas com a chave do `.env` que estiver lá.

## Trazer resultados para o Mac

`runs/` é ignorado pelo git. Das 4090 os resultados voltam por `rsync`, só com CSV, JSON, YAML e os
`.pt` finais; os checkpoints intermediários ficam na máquina. (De máquina sem SSH com o Mac, como o PC
de um colaborador, voltam por pacote: `baterias.empacotar` / `baterias.receber`, seção "Outras
máquinas".)

```bash
rsync -av --include='*/' --include='*.csv' --include='*.json' --include='*.yml' \
      --include='melhor.pt' --include='final.pt' --include='bc.pt' --exclude='*' rl4090:anticuju/runs/b1_ppo/ runs/b1_ppo/
python -m baterias.resumir runs/b1_ppo --diario      # tabela em relatorio/dados/b1_ppo/ + rascunho no diário
bash baterias/avaliar_arena.sh b1 runs/b1_ppo/<melhor_run>/melhor.pt ...
```

## Regras que valem lá também

- Tempo de relógio que vai para o relatório vem de run **sozinho na GPU**. Anote em
  `experimentos/DIARIO.md` se havia outros processos (`nvidia-smi`).
- Máquina compartilhada entre os 4 do grupo (ou com outras equipes): combinar quem usa qual GPU e
  usar `--por-gpu 1` se houver dúvida sobre memória. O `--gpus` segue a numeração do `nvidia-smi`.
- **A avaliação periódica roda na CPU** (na GPU, lote pequeno custa ~0,1 s por passo e a avaliação
  levava ~10 min). O lançador divide os núcleos entre os runs simultâneos; veja quantos a máquina
  tem (`nproc`) e, se outras equipes usam a mesma CPU, reduza com `--set threads=N torch_threads=N`.
- O `.env` com a chave do W&B nunca vai para o git nem para log.

## Outras máquinas (ex.: Windows com uma RTX da série 50)

O código de treino é Python puro (torch + cuju), sem nada específico de Linux. Os scripts `.sh`
(setup, arena, baseline) precisam de bash. O que muda de máquina para máquina é a **instalação do
cuju**:

| Placa | O que o cuju precisa |
|---|---|
| RTX 20/30/40 (sm_75/86/89), A100, L4, T4 | o wheel do PyPI funciona direto (`uv pip install -r requirements-treino.txt`; no Windows, o torch CUDA antes, ver abaixo) |
| **RTX 50** (Blackwell, sm_120), H100 (sm_90), B200 | **compilar o cuju do código-fonte**: o wheel não traz kernels para essas placas e falha com "no kernel image is available for the device" |
| qualquer máquina, sem GPU | `device=cpu`: o wheel funciona em qualquer CPU x86-64 com AVX2 (ou Arm) |

**Caminho recomendado no Windows: WSL2 com Ubuntu.** O `remoto/setup.sh` detecta a placa e, se ela
não estiver no wheel (RTX 50), compila o cuju sozinho e roda o autoteste longo. Antes, uma vez:

```bash
# no Windows: driver NVIDIA recente (CUDA 12.8 ou mais novo). No Ubuntu do WSL2: NÃO instale driver
# NVIDIA, só o CUDA toolkit "WSL-Ubuntu" da NVIDIA (12.8 ou mais novo) e as ferramentas de compilação.
sudo apt install -y build-essential cmake git tmux python3.12-dev
```

Depois, o roteiro inteiro de um colaborador:

```bash
git clone https://github.com/FredRelvas/anticuju.git && cd anticuju    # aceitar o convite do repo antes
bash remoto/setup.sh            # ~10-20 min: instala, compila o cuju, autotestes, sonda de vazão
# (com duas GPUs: CUDA_VISIBLE_DEVICES=1 bash remoto/setup.sh, na placa sem monitor)
# -> mande a saída do setup (as últimas ~40 linhas) para o grupo e espere o OK antes de treinar

tmux new -s bateria             # o treino sobrevive a fechar o terminal (volta com: tmux attach -t bateria)
source .venv/bin/activate
python -m baterias.lancar baterias/b0_infra.yml --gpus 0 --por-gpu 1 --rotulo 5070ti   # o rótulo é a placa
python -m baterias.empacotar runs/b0_infra_5070ti   # gera resultados/b0_infra_5070ti__<máquina>__<data>.tar.gz
# -> mande o .tar.gz para o grupo (Drive, WeTransfer...). Depois, as baterias que o grupo combinar:
python -m baterias.lancar baterias/b2_imitacao.yml --gpus 0 1 --por-gpu 1 [--somente run1 run2 ...] [--set n_envs=2048]
python -m baterias.empacotar runs/b2_imitacao
```

- **Duas GPUs** (`--gpus 0 1`): o número é o do `nvidia-smi`. A `b0_infra` roda numa placa só, a
  que não tem o monitor, e sozinha, porque ela mede tempo. Nas outras baterias, use as duas, um run
  por placa (`--por-gpu 1`; dois processos não cabem em 16 GB). Na placa do monitor, jogo ou vídeo
  aberto rouba memória e tempo dos runs dela; o `sps` de cada update fica no `progresso.csv`, então dá
  para ver depois.
- **O PC não pode dormir.** Se o Windows suspender, o WSL2 congela junto e o treino para. Deixe a
  suspensão em "Nunca" enquanto a bateria roda (e cuidado com reinício do Windows Update).

- **`--somente`**: o grupo divide os runs entre as máquinas, e cada um roda só os seus (dois
  computadores rodando o mesmo run é trabalho jogado fora; o `receber` não sobrescreve).
- **`--set n_envs=2048`**: só se a placa tiver pouca memória (vale para todos os runs de PPO e fica
  gravado no `hipotese.json`). Na `b0_infra`, que mede justamente a vazão por `n_envs`, não use.
- **Se o treino cair** (PC desligou, erro): rode o mesmo comando de novo. Run terminado é pulado, e
  run interrompido continua do último `retomada.pt`.
- **Quem recebe o pacote** (quem tem a chave do W&B): `python -m baterias.receber <arquivo>` põe os
  runs em `runs/`, sobe as curvas offline para o W&B do grupo e diz o próximo passo
  (`baterias.resumir`). Os resultados **não são commitados**: `runs/` fica fora do git, e o que sustenta
  o relatório vai para `relatorio/dados/` depois da análise.

**Windows nativo** também funciona para os módulos Python (`treino.ppo`, `baterias.lancar`,
`baterias.geracoes`), com o torch CUDA instalado **antes** do cuju (`--index-url .../cu128`, porque o
torch padrão do PyPI no Windows é só CPU) e o cuju compilado com o MSVC do Visual Studio 2022. Os
scripts `.sh` não rodam ali. Prefira o WSL2.

**Cuidados nessa máquina:**
- **Memória:** as RTX 50 vão de 8 GB (5050, 5060) a 32 GB (5090); a 5070 tem 12 GB e a 5070 Ti e a
  5080 têm 16 GB. Confira com `nvidia-smi`. A rede é minúscula (MLP 256×256, ~0,1M parâmetros); quem
  ocupa a memória é o simulador. O cuju reserva, uma vez por processo, a memória local dos kernels
  para todas as threads que a GPU roda ao mesmo tempo, então ela cresce com o número de SMs, não com
  os GB da placa: ~8,9 GiB na 4090 (128 SMs), uns ~5 GiB estimados numa 5070 Ti (70 SMs). Some
  ~0,37 MiB por partida (1,5 GiB com 4.096), o buffer do rollout (~0,6 GiB) e o contexto do torch.
  Use `--por-gpu 1` e `n_envs` de 2.048 a 4.096 (`--set n_envs=2048`); com 8 GB, comece por 1.024.
  A sonda e o `treino.ppo` imprimem a memória ocupada na placa (e o pico vai para o `resumo.json`).
  O número exato sai antes de criar o lote: `cuju.memory_estimate(...)` e o atributo
  `local_memory_bytes` do resultado. No Windows e no WSL2, memória a mais **transborda
  para a RAM** em vez de dar erro, e o treino fica ~10× mais lento: se aparecer um `UserWarning` do
  cuju sobre memória, ou "memória compartilhada da GPU" > 0 no Gerenciador de Tarefas, reduza `n_envs`.
- **W&B:** a chave do grupo não sai do grupo. Sem chave na máquina (sem `.env` nem `wandb login`), o
  `treino.ppo` grava as curvas **offline** dentro de cada run, sozinho; o `baterias.empacotar` as leva
  junto e o `baterias.receber` as sobe.
- **Tempo:** a vazão de outra placa não é comparável à da 4090. O `meta.json` de cada run grava a GPU.
  Para o relatório, tempos só de runs na mesma máquina.
- **Resultados:** o cuju garante o mesmo jogo bit a bit em qualquer placa **depois** de passar no
  `cuju.check --long`. Então as curvas por passo de treino são comparáveis com as das 4090.
