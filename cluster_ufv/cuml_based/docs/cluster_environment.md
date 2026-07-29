# Ambiente do cluster GPU da UFV

Este documento separa fatos encontrados nos arquivos do projeto de informações
que precisam ser medidas novamente no cluster. A auditoria considerou o checkout
atual do `SSCAD 2026` e os arquivos históricos provenientes do repositório-fonte
[`Math-BUG/INF-494`](https://github.com/Math-BUG/INF-494), inclusive os arquivos
`*.slm` que eram ignorados por `.gitignore`.

## O que foi possível inferir

| Item | Evidência encontrada | Estado |
|---|---|---|
| Agendador | `#SBATCH`, `SLURM_JOB_ID`, `SLURM_ARRAY_TASK_ID` e `SLURM_SUBMIT_DIR` nos quatro arquivos `*.slm` anteriores | Slurm confirmado |
| Extensão dos novos jobs | O requisito pede `.sbatch` para Slurm; `*.slm` também era ignorado pelo repositório | Os novos arquivos usam `.sbatch` |
| Módulos | Todos os jobs GPU carregavam `GCCcore/12.2.0` e `CUDA/12.6.0` após `module --force purge` | Versões históricas conhecidas; não constituem o catálogo atual de módulos |
| Ambiente Python | `setup_venv_cluster.sh` cria `cluster_ufv/.venv`; os jobs antigos ativavam `.venv` no diretório de submissão ou no pai | Convenção preservada, com hooks para outro ambiente |
| Pacotes | `cupy-cuda12x` e `cuml-cu12` em `requirements_cuml_cluster.txt`; NumPy, pandas, scikit-learn e matplotlib no arquivo básico | Instalação de usuário, sem instalação durante o job |
| Sistema operacional | O README declara Linux x86_64 como alvo e os scripts usam Bash | Distribuição e versão exatas não foram registradas |
| Python | O README pede Python 3.10 ou versão compatível com RAPIDS | Executável e versão exatos não foram registrados |
| CUDA Toolkit | Módulo histórico `CUDA/12.6.0` | O caminho real de `nvcc` não foi registrado |
| Driver, GPU e memória | Os jobs chamavam `nvidia-smi`, mas nenhum log correspondente foi encontrado | Driver, modelo e memória exatos permanecem desconhecidos |
| Compute capability | O runner e dois jobs antigos usavam `75` como valor padrão | Isso é apenas um default histórico, não confirmação de que a GPU atual seja `sm_75` |
| Partição e QoS | Os jobs anteriores continham `scientific` e `scientific-qos` | Valores históricos; confirmar antes de reutilizar |
| Conta/projeto | Nenhuma diretiva `--account` foi encontrada | Desconhecida |

As solicitações históricas abaixo demonstram configurações que já foram
tentadas, mas não revelam os limites atuais do cluster:

| Job anterior | GPUs | CPUs | Memória | Tempo | Observação |
|---|---:|---:|---:|---:|---|
| Verificação rápida | 1 | 4 | 16 GiB | 20 min | `check_dbscan_gpu.slm` |
| Array de benchmark | 1 por tarefa | 8 | 128 GiB | 48 h | quatro shards concorrentes |
| Benchmark no mesmo nó | 4 | 64 | 512 GiB | 48 h | quatro workers locais |
| Merge | 0 | 2 | 8 GiB | 1 h | somente CPU |

Use `sinfo`, a documentação da UFV ou a equipe administradora para confirmar
partição, QoS, conta e limites. Os arquivos `.sbatch` deliberadamente não fixam
esses valores. Memória, CPUs e tempo são fornecidos no comando `sbatch`, pois
variáveis shell não são expandidas dentro de diretivas `#SBATCH`.

## Scripts fornecidos

- `scripts/check_cluster_environment.sh`: imprime host, sistema, comandos
  Slurm, módulos, `nvidia-smi`, GPU, memória, driver, `which nvcc`,
  `nvcc --version`, Python, CuPy, cuML e a arquitetura recomendada.
- `scripts/build_cluster_ufv.sh`: configura e compila com CMake, usando o
  `nvcc` do `PATH` e `CUDA_ARCH` detectado ou informado.
- `scripts/run_smoke_test.sh`: compila, gera um conjunto pequeno e executa
  `seq`, `multi_eps`, `multi_minpts` e `multi_both`; valida layouts, partições,
  core points e, quando disponível, compara o caso sequencial com cuML.
- `scripts/submit_smoke.sbatch`: job Slurm com exatamente uma GPU.
- `scripts/submit_validation.sbatch`: executa os testes Python contra cuML em
  uma GPU e grava XML do pytest.
- `scripts/submit_benchmark.sbatch`: executa um shard por tarefa de array, com
  exatamente uma GPU por tarefa e retomada por checkpoint.

Os defaults novos são relativos a `cluster_ufv/cuml_based`:

```text
build/
logs/{smoke,validation,benchmark}/
results/{smoke,validation,benchmark}/
```

Os jobs antigos usavam `$HOME/dados/dbscan_multi` com subdiretórios `outputs`
e `work_*`. Para preservar resultados, mantenha `results` em armazenamento
compartilhado. Um diretório temporário do nó, quando existir, só deve ser usado
para `DBSCAN_WORK_DIR`; não coloque o `output-dir` persistente nele.

## Configuração por variáveis

| Variável | Uso |
|---|---|
| `UFV_MODULES` | Lista de módulos; default histórico: `GCCcore/12.2.0 CUDA/12.6.0` |
| `UFV_MODULE_HOOK` | Arquivo Bash do usuário que carrega módulos; substitui o default |
| `UFV_PURGE_MODULES=0` | Preserva módulos já carregados |
| `UFV_SKIP_MODULES=1` | Só para ambiente já configurado sem Modules/Lmod |
| `CUML_BASED_PYTHON_ACTIVATE` | Caminho para `bin/activate` |
| `CUML_BASED_ENV_HOOK` | Hook Bash para conda, micromamba ou outro ambiente |
| `CUDA_ARCH` | Compute capability sem ponto, por exemplo `80`; nunca é fixada no código |
| `CUML_BASED_BUILD_DIR` | Build compartilhado; default `cuml_based/build` |
| `CUML_BASED_BUILD_JOBS` | Paralelismo do build; default `SLURM_CPUS_PER_TASK` |
| `CUML_BASED_ROOT_OVERRIDE` | Local do projeto quando o job não é submetido a partir do repositório |
| `CUML_BASED_LOGS_DIR` / `CUML_BASED_RESULTS_DIR` | Raízes persistentes alternativas |
| `DBSCAN_WORK_DIR` | Raiz temporária opcional; o job sempre acrescenta `shard_ÍNDICE` |
| `DBSCAN_OUTPUT_SUFFIX` | Permitido somente com um shard; arrays usam sufixo único automático |

`CUDA_ARCH` é detectado primeiro pelo dispositivo lógico 0 do CuPy (que respeita
`CUDA_VISIBLE_DEVICES`), depois pelo identificador visível consultado com
`nvidia-smi` e, como último fallback, pela primeira GPU listada por
`nvidia-smi --query-gpu=compute_cap`. Se não houver GPU visível, o build falha
em vez de adotar silenciosamente o antigo valor `75`.

## Execução no cluster GPU da UFV

Os exemplos assumem que o checkout está em armazenamento compartilhado. Defina
uma vez o caminho absoluto e mantenha a mesma shell durante a preparação e a
submissão (a variável-array `SBATCH_SITE_ARGS` não pode ser exportada):

```bash
export REPO_ROOT='/caminho/absoluto/SSCAD 2026'
test -f "$REPO_ROOT/cluster_ufv/cuml_based/CMakeLists.txt"
```

### 1. Carregar módulos

Confirme primeiro quais versões existem:

```bash
module avail GCCcore
module avail CUDA
```

Para reproduzir o ambiente referenciado pelos jobs anteriores:

```bash
module --force purge
module load GCCcore/12.2.0
module load CUDA/12.6.0
```

Se essas versões tiverem sido removidas, defina as versões confirmadas sem
editar os scripts:

```bash
export UFV_MODULES='GCCcore/<versao-confirmada> CUDA/<versao-confirmada>'
```

### 2. Criar ou ativar o ambiente

Crie a venv no nó de login, antes dos jobs. Esta é a única etapa que pode
precisar de acesso ao índice de pacotes:

```bash
cd "$REPO_ROOT/cluster_ufv"
DBSCAN_INSTALL_CUML=1 bash setup_venv_cluster.sh
source .venv/bin/activate
python -m pip install -r cuml_based/requirements-test.txt
python -c "import cupy, cuml, pytest; print(cupy.__version__, cuml.__version__)"
```

Não execute `pip install` em nós de computação. Se a instalação local usar
outro ambiente:

```bash
export CUML_BASED_PYTHON_ACTIVATE=/caminho/permitido/venv/bin/activate
```

### 3. Registrar o ambiente real

No login, o script ainda registra informações de CPU, módulos e compilador, mas
é normal que a seção de GPU esteja indisponível:

```bash
cd "$REPO_ROOT/cluster_ufv/cuml_based"
bash scripts/check_cluster_environment.sh
```

GPU, driver, memória e compute capability devem ser registrados dentro de uma
alocação. O job de smoke faz isso automaticamente e salva
`results/smoke/JOB_ID/environment.txt`.

Se `CUDA_ARCH`, `DBSCAN_CUDA_ARCH` ou `CMAKE_CUDA_ARCHITECTURES` já estiverem
definidas, a detecção compara o valor configurado com a GPU visível e falha
explicitamente em caso de divergência; uma variável herdada não pode selecionar
silenciosamente outra arquitetura.

### 4. Configurar argumentos específicos do site

Partição, conta e QoS são opcionais neste bloco: se ficarem vazias, Slurm usa
os defaults da conta do usuário.

```bash
export UFV_PARTITION=''
export UFV_ACCOUNT=''
export UFV_QOS=''

SBATCH_SITE_ARGS=()
if [[ -n "$UFV_PARTITION" ]]; then SBATCH_SITE_ARGS+=(--partition="$UFV_PARTITION"); fi
if [[ -n "$UFV_ACCOUNT" ]]; then SBATCH_SITE_ARGS+=(--account="$UFV_ACCOUNT"); fi
if [[ -n "$UFV_QOS" ]]; then SBATCH_SITE_ARGS+=(--qos="$UFV_QOS"); fi
```

Depois de confirmar que os valores históricos ainda são válidos, eles podem ser
informados como:

```bash
export UFV_PARTITION=scientific
export UFV_QOS=scientific-qos
```

### 5. Compilar

O caminho recomendado é deixar o smoke detectar a GPU e compilar dentro do job.
Para uma compilação leve no login, somente se a política local permitir e a
arquitetura já tiver sido confirmada:

```bash
cd "$REPO_ROOT/cluster_ufv/cuml_based"
export CUDA_ARCH='<compute-capability-confirmada-sem-ponto>'
bash scripts/build_cluster_ufv.sh
```

O comando CMake executado pelo script é equivalente a:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DDBSCAN_CUDA_ARCH="$CUDA_ARCH"
cmake --build build --parallel "${SLURM_CPUS_PER_TASK:-1}"
```

O binário resultante é `build/cuml_based_dbscan`.

### 6. Submeter o teste rápido

O exemplo usa os recursos do antigo job de verificação como ponto de partida,
não como limite ou recomendação definitiva:

```bash
cd "$REPO_ROOT/cluster_ufv/cuml_based"
UFV_SMOKE_CPUS="${UFV_SMOKE_CPUS:-4}"
UFV_SMOKE_MEM="${UFV_SMOKE_MEM:-16G}"
UFV_SMOKE_TIME="${UFV_SMOKE_TIME:-00:20:00}"

SMOKE_JOB_ID="$(
  sbatch --parsable \
    "${SBATCH_SITE_ARGS[@]}" \
    --cpus-per-task="$UFV_SMOKE_CPUS" \
    --mem="$UFV_SMOKE_MEM" \
    --time="$UFV_SMOKE_TIME" \
    scripts/submit_smoke.sbatch
)"
SMOKE_JOB_ID="${SMOKE_JOB_ID%%;*}"
echo "$SMOKE_JOB_ID"
```

O cabeçalho do job solicita `--gres=gpu:1`. O smoke recusa execução fora de
uma alocação Slurm, a menos que um administrador tenha autorizado outro host e
o usuário defina explicitamente `CUML_BASED_ALLOW_NON_SLURM_GPU=1`.

### 7. Acompanhar jobs e localizar logs

```bash
squeue -j "$SMOKE_JOB_ID"
sacct -j "$SMOKE_JOB_ID" \
  --format=JobID,JobName,Partition,Account,AllocTRES,Elapsed,State,ExitCode
tail -f "logs/smoke/${SMOKE_JOB_ID}.log"
```

Há também os arquivos iniciais do scheduler no diretório de submissão:

```text
slurm-cuml-dbscan-smoke-JOB_ID.out
slurm-cuml-dbscan-smoke-JOB_ID.err
```

Os resultados do smoke ficam em:

```text
results/smoke/JOB_ID/
├── environment.txt
├── build.log
├── execution.log
├── smoke_report.json
└── job_status.txt
```

Para cancelar:

```bash
scancel "$SMOKE_JOB_ID"
```

### 8. Submeter a validação contra cuML

Comece com recursos pequenos e aumente somente se os testes indicarem
necessidade:

```bash
cd "$REPO_ROOT/cluster_ufv/cuml_based"
UFV_VALIDATION_CPUS="${UFV_VALIDATION_CPUS:-4}"
UFV_VALIDATION_MEM="${UFV_VALIDATION_MEM:-16G}"
UFV_VALIDATION_TIME="${UFV_VALIDATION_TIME:-00:20:00}"

VALIDATION_JOB_ID="$(
  sbatch --parsable \
    "${SBATCH_SITE_ARGS[@]}" \
    --dependency="afterok:${SMOKE_JOB_ID}" \
    --cpus-per-task="$UFV_VALIDATION_CPUS" \
    --mem="$UFV_VALIDATION_MEM" \
    --time="$UFV_VALIDATION_TIME" \
    scripts/submit_validation.sbatch
)"
VALIDATION_JOB_ID="${VALIDATION_JOB_ID%%;*}"
echo "$VALIDATION_JOB_ID"
```

O job executa `python -m pytest tests`, exige CuPy/cuML e grava:

```text
logs/validation/JOB_ID.log
results/validation/JOB_ID/environment.txt
results/validation/JOB_ID/pytest.xml
results/validation/JOB_ID/job_status.txt
```

A dependência `afterok` também evita que smoke e validação configurem o mesmo
`build/` simultaneamente. A validação só entra na fila de execução depois que o
smoke e seu build terminarem com sucesso.

### 9. Submeter benchmarks por shards

O binário CMake deve estar pronto antes do array, para que tarefas concorrentes
não tentem configurar o mesmo build. O runner pode compilar a implementação
experimental uma vez por shard, mas nunca uma vez por repetição.

O exemplo abaixo reproduz a divisão histórica em quatro shards. Os tamanhos
devem ser ajustados após o smoke; DBSCAN exato pode ter custo quadrático:

```bash
cd "$REPO_ROOT/cluster_ufv/cuml_based"
test -x build/cuml_based_dbscan

export DBSCAN_RUN_ID="rodada_$(date +%Y%m%d)"
export DBSCAN_NUM_SHARDS=4
export DBSCAN_IMPLEMENTATION=all
export DBSCAN_DATASETS='dense_blobs_2d,heterogeneous_blobs_2d,spiral_2d'
export DBSCAN_N_POINTS='4000,16000'
export DBSCAN_REPETICOES=3
export DBSCAN_N_EPS=3
export DBSCAN_N_MINPTS=4

UFV_BENCH_CPUS="${UFV_BENCH_CPUS:-8}"
UFV_BENCH_MEM="${UFV_BENCH_MEM:-128G}"
UFV_BENCH_TIME="${UFV_BENCH_TIME:-48:00:00}"
UFV_ARRAY_CONCURRENCY="${UFV_ARRAY_CONCURRENCY:-4}"

BENCHMARK_JOB_ID="$(
  sbatch --parsable \
    "${SBATCH_SITE_ARGS[@]}" \
    --dependency="afterok:${VALIDATION_JOB_ID}" \
    --array="0-$((DBSCAN_NUM_SHARDS - 1))%${UFV_ARRAY_CONCURRENCY}" \
    --cpus-per-task="$UFV_BENCH_CPUS" \
    --mem="$UFV_BENCH_MEM" \
    --time="$UFV_BENCH_TIME" \
    --export=ALL \
    scripts/submit_benchmark.sbatch
)"
BENCHMARK_JOB_ID="${BENCHMARK_JOB_ID%%;*}"
echo "$BENCHMARK_JOB_ID"
```

Os valores de 8 CPUs, 128 GiB e 48 h vêm do antigo array; confirme que continuam
permitidos. Cada tarefa solicita uma GPU, grava um checkpoint próprio e usa:

```text
results/benchmark/DBSCAN_RUN_ID/
logs/benchmark/DBSCAN_RUN_ID/
```

Depois que todos os shards terminarem, o merge é uma operação de CPU e pode ser
feito no login:

```bash
cd "$REPO_ROOT/cluster_ufv"
source .venv/bin/activate
python run_dbscan_cluster.py \
  --implementation "$DBSCAN_IMPLEMENTATION" \
  --output-dir "cuml_based/results/benchmark/${DBSCAN_RUN_ID}" \
  --num-shards "$DBSCAN_NUM_SHARDS" \
  --datasets "$DBSCAN_DATASETS" \
  --n-points "$DBSCAN_N_POINTS" \
  --repeticoes "$DBSCAN_REPETICOES" \
  --n-eps "$DBSCAN_N_EPS" \
  --n-minpts "$DBSCAN_N_MINPTS" \
  --merge-only
```

O merge é estrito: todos os CSVs devem existir, não podem conter erros e devem
ter exatamente as combinações esperadas por esses mesmos argumentos. Um shard
ausente ou parcial produz saída não zero, em vez de um agregado incompleto.

### 10. Retomar uma execução interrompida

Não use `DBSCAN_NO_RESUME=1`. Preserve exatamente `DBSCAN_RUN_ID`,
`DBSCAN_NUM_SHARDS`, datasets, tamanhos e índices. Por exemplo, para repetir
somente os shards 1 e 3:

```bash
cd "$REPO_ROOT/cluster_ufv/cuml_based"
export DBSCAN_RUN_ID='rodada_20260728'
export DBSCAN_NUM_SHARDS=4
# Reexporte também DBSCAN_DATASETS, DBSCAN_N_POINTS e demais parâmetros originais.

RESUME_JOB_ID="$(
  sbatch --parsable \
    "${SBATCH_SITE_ARGS[@]}" \
    --array='1,3' \
    --cpus-per-task="$UFV_BENCH_CPUS" \
    --mem="$UFV_BENCH_MEM" \
    --time="$UFV_BENCH_TIME" \
    --export=ALL \
    scripts/submit_benchmark.sbatch
)"
RESUME_JOB_ID="${RESUME_JOB_ID%%;*}"
echo "$RESUME_JOB_ID"
```

O runner reutiliza os CSVs
`resultados_brutos_cuml_justo_shardXX_of_YY.csv` e ignora combinações já
concluídas. Acompanhe a retomada com:

```bash
squeue -j "$RESUME_JOB_ID"
sacct -j "$RESUME_JOB_ID" \
  --format=JobID,JobName,Elapsed,State,ExitCode
```

## Limitações da auditoria

Nenhum job foi submetido durante esta implementação e nenhum benchmark foi
executado no nó de login. Por isso, permanecem pendentes até a primeira
execução do `check_cluster_environment.sh` em uma alocação:

- distribuição e versão do Linux;
- driver NVIDIA;
- modelo e memória total da GPU;
- compute capability e `CUDA_ARCH` efetivamente usado;
- caminho real do `nvcc`;
- versão exata do Python, CuPy e cuML;
- partição, QoS, conta e limites vigentes;
- IDs, estados, logs e resultados de jobs reais.

Anexe o `environment.txt` e o `job_status.txt` ao relatório final da execução
para transformar essas incertezas em fatos reproduzíveis.
