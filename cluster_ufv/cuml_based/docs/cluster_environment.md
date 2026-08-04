# Ambiente do cluster GPU da UFV

Este documento separa o ambiente efetivamente observado na UFV de informações
que precisam ser medidas novamente após mudanças no código. A auditoria
considerou o checkout atual do `SSCAD 2026` e os arquivos históricos
provenientes do repositório-fonte
[`Math-BUG/INF-494`](https://github.com/Math-BUG/INF-494), inclusive os arquivos
`*.slm` que eram ignorados por `.gitignore`.

## Ambiente confirmado

| Item | Evidência dos jobs 4710, 4714 e 4720 | Estado |
|---|---|---|
| Agendador | `sbatch`, `squeue` e `sacct` executados com sucesso | Slurm confirmado |
| Módulos | `GCCcore/13.3.0 CUDA/12.6.0 Python/3.12.3-GCCcore-13.3.0 CMake/3.29.3-GCCcore-13.3.0` | Defaults atuais dos scripts |
| Ambiente Python | `/home/es112688/cluster_ufv/.venv/bin/python3` | Python 3.12.3 |
| Pacotes GPU | CuPy 14.1.1 e cuML 26.06.00 importados no job 4714 | Baseline confirmado |
| CUDA Toolkit | `/opt/apps/easybuild/software/CUDA/12.6.0/bin/nvcc`, release 12.6, V12.6.20 | Confirmado |
| GPU e memória | `NVIDIA A100-SXM4-80GB`, 81920 MiB | Confirmado no nó GPU |
| Driver | `575.57.08` | Confirmado |
| Compute capability | CuPy informou `80` | Build deve usar `CUDA_ARCH=80` |
| Partição, conta e QoS | `scientific`, `scientific`, `scientific-qos` | Confirmados nas submissões |
| Sistema operacional | Ubuntu 22.04.5 LTS, kernel 5.15.0-161, Linux x86_64 e Bash | Confirmado no relatório do job 4714 |

As solicitações históricas abaixo orientam os recursos, mas não substituem os
limites publicados pelo cluster:

| Job anterior | GPUs | CPUs | Memória | Tempo | Observação |
|---|---:|---:|---:|---:|---|
| Verificação rápida | 1 | 4 | 16 GiB | 20 min | `check_dbscan_gpu.slm` |
| Array de benchmark | 1 por tarefa | 8 | 128 GiB | 48 h | quatro shards concorrentes |
| Benchmark no mesmo nó | 4 | 64 | 512 GiB | 48 h | quatro workers locais |
| Merge | 0 | 2 | 8 GiB | 1 h | somente CPU |

Use `sinfo`, a documentação da UFV ou a equipe administradora para confirmar
limites antes de aumentar a rodada. Smoke e validação recebem memória, CPUs e
tempo no comando `sbatch`. O wrapper completo fixa no próprio arquivo os
valores já usados pelo fluxo multi-GPU do INF-494: partição/conta/QoS
`scientific`, uma GPU, 64 CPUs, 512 GiB e 48 horas. O pedido de quatro GPUs
permanece documentado abaixo apenas como configuração histórica/alternativa.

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
- `scripts/submit_full_benchmark.sbatch`: caminho recomendado; uma única
  submissão faz preflight, compila, inicia um worker por GPU alocada e agrega os
  shards.
- `scripts/submit_backend_ab.sbatch`: triagem controlada e serial dos cinco
  braços de grafo/distância nos 11 casos `multi-minPts/N=16000` que perderam
  para cuML.
- `scripts/write_source_manifest.py`: registra hashes SHA-256 dos fontes,
  scripts, testes e runner usados por cada job.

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
| `UFV_MODULES` | Lista de módulos; default confirmado: `GCCcore/13.3.0 CUDA/12.6.0 Python/3.12.3-GCCcore-13.3.0 CMake/3.29.3-GCCcore-13.3.0` |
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
| `DBSCAN_DISTANCE_BACKEND` | `auto`, `direct`, `tiled` ou `cublas`; controla apenas o cálculo de distâncias do `cuml_based` |
| `DBSCAN_GRAPH_BACKEND` | `auto`, `csr`, `packed` ou `streaming`; `auto` estima densidade e memória para escolher a representação |
| `DBSCAN_PREFLIGHT` | `1` por padrão no wrapper completo; executa smoke e pytest antes dos shards |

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

Para reproduzir o ambiente confirmado pelo job 4714:

```bash
module --force purge
module load GCCcore/13.3.0
module load CUDA/12.6.0
module load Python/3.12.3-GCCcore-13.3.0
module load CMake/3.29.3-GCCcore-13.3.0
```

Se essas versões forem removidas, defina as versões disponíveis sem
editar os scripts:

```bash
export UFV_MODULES='GCCcore/<versao> CUDA/<versao> Python/<versao> CMake/<versao>'
```

### 2. Criar ou ativar o ambiente

Crie a venv no nó de login, antes dos jobs. Esta é a única etapa que pode
precisar de acesso ao índice de pacotes:

```bash
cd "$REPO_ROOT/cluster_ufv"
DBSCAN_INSTALL_CUML=1 bash setup_venv_cluster.sh
source .venv/bin/activate
python -c "import cupy, cuml, pytest; print(cupy.__version__, cuml.__version__)"
```

`setup_venv_cluster.sh` instala tanto os requisitos do runner quanto os da
suíte pytest.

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

Os jobs 4710, 4714 e 4720 confirmaram os valores abaixo. Se a política da UFV
mudar, ajuste-os antes de submeter:

```bash
export UFV_PARTITION=scientific
export UFV_ACCOUNT=scientific
export UFV_QOS=scientific-qos

SBATCH_SITE_ARGS=()
if [[ -n "$UFV_PARTITION" ]]; then SBATCH_SITE_ARGS+=(--partition="$UFV_PARTITION"); fi
if [[ -n "$UFV_ACCOUNT" ]]; then SBATCH_SITE_ARGS+=(--account="$UFV_ACCOUNT"); fi
if [[ -n "$UFV_QOS" ]]; then SBATCH_SITE_ARGS+=(--qos="$UFV_QOS"); fi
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

### 9. Submeter o benchmark completo com um único script

O fluxo recomendado replica o `run_dbscan_multi_gpu.slm` do projeto
`INF-494`, atualizado para o SSCAD. A partir de `cluster_ufv/cuml_based`, basta:

```bash
sbatch scripts/submit_full_benchmark.sbatch
```

Não é necessário exportar a grade, montar um array nem executar o merge
manualmente. O script:

1. solicita uma GPU por default (ou uma GPU por shard quando o pedido é
   sobrescrito explicitamente no `sbatch`);
2. carrega os módulos validados da UFV;
3. compila o binário `cuml_based` uma única vez;
4. executa smoke e validação contra cuML em uma GPU alocada;
5. inicia um shard retomável por GPU;
6. espera todos os shards;
7. executa o `--merge-only` com a mesma configuração;
8. valida a estrutura das saídas dos kernels durante a rodada;
9. termina com erro se o preflight, um shard, a integridade dos fontes ou o
   merge falhar.

Os defaults da rodada estão concentrados no próprio arquivo:

```text
DBSCAN_RUN_ID=benchmark_completo
DBSCAN_IMPLEMENTATION=all
DBSCAN_DISTANCE_BACKEND=auto
DBSCAN_GRAPH_BACKEND=auto
DBSCAN_N_POINTS=4000,16000
DBSCAN_REPETICOES=3
DBSCAN_N_EPS=3
DBSCAN_N_MINPTS=4
DBSCAN_SEED=42
DBSCAN_NUM_SHARDS=quantidade de GPUs visíveis
DBSCAN_PREFLIGHT=1
DBSCAN_VALIDATE_KERNEL_OUTPUTS=1
```

Consulta:

```bash
squeue -j JOB_ID
sacct -j JOB_ID \
  --format=JobID,JobName,AllocTRES,MaxRSS,Elapsed,State,ExitCode
tail -f "logs/benchmark/benchmark_completo/JOB_ID_0.log"
```

Ao final, o próprio job cria:

```text
results/benchmark/benchmark_completo/resultados_brutos_cuml_justo.csv
results/benchmark/benchmark_completo/resultados_agregados_cuml_justo.csv
results/benchmark/benchmark_completo/job_status.txt
results/benchmark/benchmark_completo/source_manifest.json
results/benchmark/benchmark_completo/source_manifest_pre_workers.json
results/benchmark/benchmark_completo/source_manifest_post_workers.json
results/benchmark/benchmark_completo/preflight/JOB_ID/smoke/smoke_report.json
results/benchmark/benchmark_completo/preflight/JOB_ID/pytest.xml
```

Se houver interrupção, submeta o mesmo arquivo novamente. Como o
`DBSCAN_RUN_ID` é estável e `DBSCAN_NO_RESUME=0`, os checkpoints compatíveis
são reutilizados. O arquivo `job_status.txt` informa `RUNNING`, `COMPLETED` ou
`FAILED`; um lock impede dois jobs de escreverem simultaneamente no mesmo
`RUN_ID`. Para uma rodada independente:

```bash
export DBSCAN_RUN_ID=benchmark_completo_2
sbatch --export=ALL scripts/submit_full_benchmark.sbatch
```

Exporte primeiro qualquer variável com lista separada por vírgulas
(`DBSCAN_DATASETS`, `DBSCAN_N_POINTS`) e use apenas `--export=ALL`; não coloque
essas listas diretamente na opção `--export` do Slurm. O wrapper deve ser
submetido como job normal, nunca com `--array`.

### 9.1 A/B controlado dos backends nos 11 casos perdedores

Antes de alterar a heurística `auto`, meça os backends sobre a mesma entrada e
na mesma A100. O wrapper dedicado fixa os 11 datasets em que o benchmark
original perdeu para cuML em `multi-minPts/N=16000` e executa os cinco braços
serialmente:

| Braço | Grafo solicitado | Distância solicitada |
|---|---|---|
| `auto` | `auto` | `auto` |
| `packed` | `packed` | `auto` |
| `csr` | `csr` | `auto` |
| `streaming` | `streaming` | `auto` |
| `csr+tiled` | `csr` | `tiled` |

Submissão recomendada:

```bash
cd "$REPO_ROOT/cluster_ufv/cuml_based"
export DBSCAN_AB_RUN_ID=backend_ab_11cases_v1
export DBSCAN_AB_REPETICOES=5
AB_JOB_ID="$(
  sbatch --parsable --export=ALL scripts/submit_backend_ab.sbatch
)"
AB_JOB_ID="${AB_JOB_ID%%;*}"
echo "$AB_JOB_ID"
```

O script solicita uma GPU, 16 CPUs, 128 GiB e 24 horas. Ele recusa arrays,
mais de uma GPU visível e, por padrão, qualquer GPU que não seja A100. O build,
binário congelado, seed, datasets, parâmetros e alocação são comuns aos cinco
braços. Há smoke/pytest antes das medições e validação estrutural das saídas em
cada execução. `DBSCAN_AB_REPETICOES` deve ser um inteiro positivo; cinco é o
default de triagem e dez pode ser usado para confirmação.

Acompanhe a execução pelo status raiz, que informa também o braço atual:

```bash
squeue -j "$AB_JOB_ID"
sacct -j "$AB_JOB_ID" \
  --format=JobID,JobName,AllocTRES,MaxRSS,Elapsed,State,ExitCode
cat "results/benchmark/backend_ab/$DBSCAN_AB_RUN_ID/job_status.txt"
tail -F "logs/benchmark/backend_ab/$DBSCAN_AB_RUN_ID/${AB_JOB_ID}.log"
```

Cada braço grava seu próprio checkpoint em `arms/NOME/`. Depois de todos os
braços, o wrapper exige exatamente `11 × DBSCAN_AB_REPETICOES` linhas sem erro
por braço, confirma os backends forçados e a identidade comum da GPU e cria:

```text
results/benchmark/backend_ab/RUN_ID/ab_manifest.json
results/benchmark/backend_ab/RUN_ID/source_manifest.json
results/benchmark/backend_ab/RUN_ID/source_manifest_pre_arms.json
results/benchmark/backend_ab/RUN_ID/source_manifest_post_arms.json
results/benchmark/backend_ab/RUN_ID/resultados_brutos_backend_ab.csv
results/benchmark/backend_ab/RUN_ID/resultados_resumo_backend_ab.csv
results/benchmark/backend_ab/RUN_ID/corretude_backend_ab.csv
results/benchmark/backend_ab/RUN_ID/job_status.txt
results/benchmark/backend_ab/RUN_ID/arms/ARM/resultados_brutos_cuml_justo.csv
```

O resumo contém a mediana de `total`, `neighborhood`, `graph_or_union` e cuML
para `multi-minPts`, além do speedup. Antes de publicar esses tempos, o job
compara as quatro configurações `multi-minPts` de cada braço com `auto`, exige
máscaras core idênticas e `ARI=AMI=1` e registra cada verificação em
`corretude_backend_ab.csv`. Reenviar o mesmo `RUN_ID` retoma os checkpoints
compatíveis. Para economizar tempo após um baseline já registrado,
`DBSCAN_AB_SKIP_CUML=1` desabilita cuML; preserve a rodada com cuML para a
comparação final. `DBSCAN_AB_PREFLIGHT=0` deve ser usado somente quando smoke e
pytest da mesma revisão já estiverem arquivados. Uma GPU diferente pode ser
usada com `DBSCAN_AB_REQUIRE_A100=0`, mas a rodada deve receber outro `RUN_ID` e
não pode ser agregada diretamente à medição da A100.

### 9.2 Alternativa avançada: array de shards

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
export DBSCAN_DISTANCE_BACKEND=auto
export DBSCAN_GRAPH_BACKEND=auto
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
  --distance-backend "$DBSCAN_DISTANCE_BACKEND" \
  --graph-backend "$DBSCAN_GRAPH_BACKEND" \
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
`DBSCAN_NUM_SHARDS`, `DBSCAN_DISTANCE_BACKEND`, `DBSCAN_GRAPH_BACKEND`,
datasets, tamanhos e índices.
Por exemplo, para repetir somente os shards 1 e 3:

```bash
cd "$REPO_ROOT/cluster_ufv/cuml_based"
export DBSCAN_RUN_ID='rodada_20260728'
export DBSCAN_NUM_SHARDS=4
# Reexporte também DBSCAN_DISTANCE_BACKEND, DBSCAN_GRAPH_BACKEND, DBSCAN_DATASETS,
# DBSCAN_N_POINTS e os demais parâmetros originais.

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

## Estado ainda pendente

Os jobs históricos desta rodada confirmaram Slurm, módulos, driver, A100,
memória, compute capability, `nvcc`, Python, CuPy/cuML e os argumentos do site.
Ainda precisam ser registrados:

- limites máximos vigentes de memória, CPUs, GPUs e tempo;
- smoke/pytest e ARI/AMI da revisão atual, que inclui cuBLAS, grafo streaming,
  reutilização monotônica e path compression;
- job ID, logs e CSVs do benchmark completo atual.

Nenhum benchmark pesado foi executado no nó de login. Anexe o
`environment.txt`, `pytest.xml`, `job_status.txt` e os CSVs da nova submissão
ao relatório final.
