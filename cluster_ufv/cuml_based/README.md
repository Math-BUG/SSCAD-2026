# DBSCAN CUDA multiparâmetro baseado na arquitetura do cuML

Esta implementação integra o projeto **SSCAD 2026**. O repositório
[`Math-BUG/INF-494`](https://github.com/Math-BUG/INF-494) é somente a fonte
usada para iniciar o working tree do projeto.

Esta pasta contém uma implementação independente de DBSCAN para `seq`,
Multi-EPS, Multi-minPts e Multi-Both. O cuML não é dependência do binário: é
usado apenas como referência documentada e baseline de teste/benchmark.

O caminho principal é genérico para qualquer `n_eps >= 1` e
`n_minpts >= 1`, limitado por memória e pelos índices `int32`. Não existem
kernels para exatamente 3 `eps`, 4 `minPts` ou 12 combinações.

## Estrutura

```text
include/       API, grade, workspace e Union-Find
src/           vizinhança, CSR, core, componentes, border, wrappers e CLI
tests/         corretude, cuML, monotonicidade, batching e robustez
scripts/       build, inspeção do ambiente, smoke e jobs Slurm
docs/          auditoria do cuML, arquitetura, ambiente UFV e validação
```

Leia:

- `docs/cuml_code_map.md` para o snapshot e mapa do cuML;
- `docs/architecture.md` para algoritmos, layouts e memória;
- `docs/validation.md` para critérios e estado dos testes;
- `THIRD_PARTY_NOTICES.md` para licença e proveniência.

## Build

Com CMake:

```bash
export CUDA_ARCH='<compute-capability-sem-ponto>'
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DDBSCAN_CUDA_ARCH="$CUDA_ARCH"
cmake --build build --parallel
```

Ou com Make:

```bash
make CUDA_ARCH="$CUDA_ARCH"
```

Nenhuma arquitetura é fixada no código ou no build. No cluster, prefira:

```bash
bash scripts/build_cluster_ufv.sh
```

## CLI

Entrada é `N*D` valores `float32` row-major sem cabeçalho. Labels e core masks
são `int32` sem cabeçalho.

```text
cuml_based_dbscan seq input labels core N D eps minPts
cuml_based_dbscan multi_eps input labels core N D minPts E eps...
cuml_based_dbscan multi_minpts input labels core N D eps M minPts...
cuml_based_dbscan multi_both input labels core N D E M eps... minPts...
```

Opções:

```text
--batch-rows N
--config-batch-size N
--max-graph-mbytes MiB
--memory-fraction F
--threads N
--counts-output caminho.bin
--final-relabel 0|1
--no-warmup
```

Parâmetros podem estar desordenados ou repetidos. A saída preserva a ordem
original:

```text
labels[(e * M + m) * N + i]
core[(e * M + m) * N + i]
counts[e * N + i]
```

O stdout é uma linha `chave=valor`, incluindo as quatro fases, `total_ms`,
`timing_scope=gpu_stages_only`, `final_relabel`, workspace, `nnz`, batch sizes
e larguras de índices.

## Testes

```bash
python -m pip install -r requirements-test.txt
export DBSCAN_MULTI_BIN="$PWD/build/cuml_based_dbscan"
python -m pytest -q tests
```

Os testes cuML exigem o ambiente RAPIDS. Para smoke no cluster:

```bash
bash scripts/run_smoke_test.sh
```

O script recusa executar GPU fora de uma alocação Slurm por padrão.

## Execução no cluster GPU da UFV

O ambiente histórico usa Slurm, `GCCcore/12.2.0`, `CUDA/12.6.0` e
`cluster_ufv/.venv`. GPU, driver, compute capability e módulos atuais devem
ser medidos no job, não presumidos.

Preparação no login:

```bash
export REPO_ROOT='/caminho/absoluto/SSCAD 2026'
cd "$REPO_ROOT/cluster_ufv"
DBSCAN_INSTALL_CUML=1 bash setup_venv_cluster.sh
source .venv/bin/activate
python -m pip install -r cuml_based/requirements-test.txt
cd cuml_based
bash scripts/check_cluster_environment.sh
```

Submissão inicial, mantendo smoke e validação serializados para não configurarem
o mesmo diretório de build ao mesmo tempo:

```bash
UFV_CPUS="${UFV_CPUS:-4}"
UFV_MEM="${UFV_MEM:-16G}"
UFV_TIME="${UFV_TIME:-00:20:00}"
SMOKE_JOB_ID="$(sbatch --parsable --cpus-per-task="$UFV_CPUS" \
  --mem="$UFV_MEM" --time="$UFV_TIME" scripts/submit_smoke.sbatch)"
SMOKE_JOB_ID="${SMOKE_JOB_ID%%;*}"
VALIDATION_JOB_ID="$(sbatch --parsable --dependency="afterok:$SMOKE_JOB_ID" \
  --cpus-per-task="$UFV_CPUS" --mem="$UFV_MEM" --time="$UFV_TIME" \
  scripts/submit_validation.sbatch)"
VALIDATION_JOB_ID="${VALIDATION_JOB_ID%%;*}"
printf 'smoke=%s validation=%s\n' "$SMOKE_JOB_ID" "$VALIDATION_JOB_ID"
```

Consulta:

```bash
squeue -j "$SMOKE_JOB_ID,$VALIDATION_JOB_ID"
sacct -j "$SMOKE_JOB_ID,$VALIDATION_JOB_ID" \
  --format=JobID,JobName,Elapsed,State,ExitCode
tail -f "logs/smoke/${SMOKE_JOB_ID}.log"
```

Benchmark em shards, depois que `build/cuml_based_dbscan` existir:

```bash
export DBSCAN_RUN_ID="${DBSCAN_RUN_ID:-rodada_$(date +%Y%m%d)}"
export DBSCAN_NUM_SHARDS="${DBSCAN_NUM_SHARDS:-4}"
export DBSCAN_IMPLEMENTATION=all
UFV_BENCH_CPUS="${UFV_BENCH_CPUS:-8}"
UFV_BENCH_MEM="${UFV_BENCH_MEM:-128G}"
UFV_BENCH_TIME="${UFV_BENCH_TIME:-48:00:00}"
sbatch --dependency="afterok:$VALIDATION_JOB_ID" \
  --array="0-$((DBSCAN_NUM_SHARDS-1))" \
  --cpus-per-task="$UFV_BENCH_CPUS" --mem="$UFV_BENCH_MEM" \
  --time="$UFV_BENCH_TIME" --export=ALL scripts/submit_benchmark.sbatch
```

Os três defaults de recursos do benchmark vêm do array histórico; confirme-os
com a política e a conta atuais antes da submissão.

Para retomar, reenvie somente os índices incompletos com o mesmo
`DBSCAN_RUN_ID`, `DBSCAN_NUM_SHARDS`, datasets, parâmetros e seed. Não use
`--no-resume`.

Comandos completos para módulos opcionais do site, criação do ambiente,
detecção de `CUDA_ARCH`, logs, merge e retomada estão em
`docs/cluster_environment.md`.

## Limitações

- brute force continua `O(N²*D)` em cálculo;
- o CSR de `max(eps)` pode ficar denso e é limitado a `INT_MAX` arestas;
- apenas uma GPU, L2, `float32` e `int32`;
- sem `sample_weight`, RBC, cosine ou dados precomputed;
- resultados GPU/UFV dependem de executar os jobs fornecidos.
