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

O cálculo L2 possui três backends exatos: `direct`, o kernel simples de
referência; `tiled`, que reutiliza dados em memória compartilhada; e `cublas`,
que usa GEMM FP32 pedante em dimensões altas e refina comparações próximas de
`eps` com L2 direto. A escolha `auto` é auditável e pode ser sobrescrita pela
CLI.

Há três backends de grafo. `packed` calcula cada distância não ordenada uma
vez e guarda apenas `first_eps` no triângulo superior compacto. `streaming`
mantém somente um tile e troca memória por passagens adicionais. `csr`
preserva o grafo esparso materializado para entradas de baixa densidade.
`auto` amostra a densidade e considera o orçamento/cap de memória para escolher
entre CSR, packed e streaming.

O CSR possui um caminho especializado para eps fixo: mantém o self-neighbor
nas contagens, omite a diagonal e o vetor `edge_level`, calcula somente pares
`i<j` e usa um bitset adaptativo de um bit por par para evitar a segunda
avaliação L2 quando houver memória. O autotuner de distância de packed e
streaming usa medianas de cinco amostras em regiões representativas, histerese
de 5% e publica os tempos candidatos no CSV.

## Estrutura

```text
include/       API, grade, workspace e Union-Find
src/           vizinhança, CSR/packed/streaming, core, componentes, border, wrappers e CLI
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
--distance-backend auto|direct|tiled|cublas
--graph-backend auto|csr|packed|streaming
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
`timing_scope=gpu_stages_only`, `final_relabel`, workspace, `nnz`, batch sizes,
densidade/`nnz` estimados e larguras de índices. Em todos os backends, `nnz`
significa arestas dirigidas fora da diagonal em `max(eps)`; as contagens de
vizinhos continuam incluindo o próprio ponto. `estimated_nnz` usa teto
conservador com a mesma definição. A seleção também é auditável por
`distance_backend_requested`, `distance_backend_resolved`,
`graph_backend_requested`, `graph_backend_resolved` e pelas dimensões do tile
efetivamente usado.

## Testes

```bash
python -m pip install -r requirements-test.txt
export DBSCAN_MULTI_BIN="$PWD/build/cuml_based_dbscan"
python -m pytest -q tests
```

Para comparar os caminhos manualmente, mantenha a entrada e os parâmetros e
varie `--distance-backend direct|tiled|cublas` ou
`--graph-backend csr|packed|streaming`. A suíte automatizada exige igualdade exata de
contagens/core masks e equivalência das partições.

Os testes cuML exigem o ambiente RAPIDS. Para smoke no cluster:

```bash
bash scripts/run_smoke_test.sh
```

O script recusa executar GPU fora de uma alocação Slurm por padrão.

## Execução no cluster GPU da UFV

O ambiente confirmado pelos jobs da UFV usa Slurm,
`GCCcore/13.3.0`, `CUDA/12.6.0`,
`Python/3.12.3-GCCcore-13.3.0`,
`CMake/3.29.3-GCCcore-13.3.0` e `cluster_ufv/.venv`. Os scripts ainda
registram GPU, driver, compute capability e módulos dentro de cada job.

Preparação no login:

```bash
export REPO_ROOT='/caminho/absoluto/SSCAD 2026'
cd "$REPO_ROOT/cluster_ufv"
DBSCAN_INSTALL_CUML=1 bash setup_venv_cluster.sh
source .venv/bin/activate
cd cuml_based
bash scripts/check_cluster_environment.sh
```

Os jobs separados abaixo são opcionais para diagnóstico. O wrapper completo
executa os dois internamente, portanto você não precisa submetê-los antes do
benchmark. Se quiser isolá-los, mantenha smoke e validação serializados para não
configurarem o mesmo diretório de build ao mesmo tempo:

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

Benchmark completo no mesmo modelo multi-GPU do `INF-494`:

```bash
sbatch scripts/submit_full_benchmark.sbatch
```

Esse único job solicita uma GPU por default, compila `cuml_based_dbscan` uma
vez, executa smoke e a suíte contra cuML, inicia um shard retomável e faz o
merge estrito automaticamente. Se mais GPUs forem solicitadas explicitamente
ao `sbatch`, ele inicia um shard por GPU alocada. Se o
preflight falhar, o benchmark não começa. A configuração padrão está no
próprio script: todas as 30 bases, incluindo `D=64,128,256`,
`N=4000,16000`, três repetições, implementação `all`, backends `auto` e
validação estrutural das saídas de cada
kernel. O setup instala também as dependências de teste. Os principais
resultados ficam em:

```text
results/benchmark/benchmark_completo/resultados_brutos_cuml_justo.csv
results/benchmark/benchmark_completo/resultados_agregados_cuml_justo.csv
results/benchmark/benchmark_completo/source_manifest.json
results/benchmark/benchmark_completo/job_status.txt
results/benchmark/benchmark_completo/preflight/JOB_ID/pytest.xml
```

Reenviar o mesmo script retoma checkpoints incompletos. Para iniciar uma rodada
independente, exporte outro identificador antes da submissão:

```bash
export DBSCAN_RUN_ID=benchmark_completo_2
sbatch --export=ALL scripts/submit_full_benchmark.sbatch
```

Use esse formato também para sobrescrever listas com vírgulas, como
`DBSCAN_DATASETS` e `DBSCAN_N_POINTS`: exporte a variável na shell e passe
somente `--export=ALL`. O wrapper recusa arrays, reserva apenas as GPUs
entregues pelo Slurm, impede dois jobs simultâneos com o mesmo `RUN_ID` e
escreve `job_status.txt` atomicamente. O manifesto SHA-256 liga os CSVs à
revisão exata dos fontes, e o binário executado é congelado dentro do diretório
da rodada.

Para confirmar a causa das regressões de `multi-minPts` em `N=16000`, existe
uma rodada A/B controlada que também é submetida com um único arquivo:

```bash
export DBSCAN_AB_RUN_ID=backend_ab_11cases_v1
export DBSCAN_AB_REPETICOES=5
sbatch --export=ALL scripts/submit_backend_ab.sbatch
```

O job exige exatamente uma GPU (A100 por padrão), compila e congela o binário
uma vez e executa serialmente, na mesma alocação, os braços `auto`, `packed`,
`csr`, `streaming` e `csr+tiled`. A entrada é fixa nos 11 casos perdedores do
benchmark original (`dense_blobs_12d/14d/16d`, `moons_10d/12d/14d/16d` e
`rings_10d/12d/14d/16d`), todos com `N=16000`, seed 42 e quatro `minPts`.
Somente o número de repetições precisa ser ajustado; o default é cinco. O
preflight e o baseline cuML ficam habilitados por padrão.

Os braços têm checkpoints e diretórios separados. O job só termina como
`COMPLETED` depois de validar a cobertura e ausência de erros nas
`11 × DBSCAN_AB_REPETICOES` linhas de cada braço (55 por padrão), além de gerar
os arquivos combinados:

```text
results/benchmark/backend_ab/backend_ab_11cases_v1/ab_manifest.json
results/benchmark/backend_ab/backend_ab_11cases_v1/job_status.txt
results/benchmark/backend_ab/backend_ab_11cases_v1/resultados_brutos_backend_ab.csv
results/benchmark/backend_ab/backend_ab_11cases_v1/resultados_resumo_backend_ab.csv
results/benchmark/backend_ab/backend_ab_11cases_v1/corretude_backend_ab.csv
results/benchmark/backend_ab/backend_ab_11cases_v1/arms/ARM/resultados_brutos_cuml_justo.csv
```

Antes de publicar os tempos, o wrapper também compara cada configuração
`multi-minPts` dos quatro braços forçados com `auto`: exige máscaras core
idênticas e `ARI=AMI=1` para as partições, tolerando apenas renumeração de
clusters.

Reenvie com o mesmo `DBSCAN_AB_RUN_ID` para retomar. Use um identificador novo
para uma rodada independente. `DBSCAN_AB_SKIP_CUML=1` remove as medições cuML
repetidas e `DBSCAN_AB_PREFLIGHT=0` pula a validação apenas quando ela já tiver
sido registrada para exatamente o mesmo manifesto de fontes.

Alternativa avançada em array, depois que `build/cuml_based_dbscan` existir:

```bash
export DBSCAN_RUN_ID="${DBSCAN_RUN_ID:-rodada_$(date +%Y%m%d)}"
export DBSCAN_NUM_SHARDS="${DBSCAN_NUM_SHARDS:-4}"
export DBSCAN_IMPLEMENTATION=all
export DBSCAN_DISTANCE_BACKEND=auto
export DBSCAN_GRAPH_BACKEND=auto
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
`DBSCAN_RUN_ID`, `DBSCAN_NUM_SHARDS`, `DBSCAN_DISTANCE_BACKEND`,
`DBSCAN_GRAPH_BACKEND`, datasets, parâmetros e seed. Não use `--no-resume`.

Comandos completos para módulos opcionais do site, criação do ambiente,
detecção de `CUDA_ARCH`, logs, merge e retomada estão em
`docs/cluster_environment.md`.

## Limitações

- brute force continua `O(N²*D)` em cálculo;
- `tiled` e `cublas` reduzem custo constante, mas não mudam essa complexidade;
- o caminho `csr` explícito ainda pode ficar denso e é limitado a `INT_MAX`
  arestas; `auto` prioriza CSR no regime esparso calibrado quando ele não tem
  desvantagem estimada de cálculo, usa packed fora desse regime quando o
  triângulo compacto cabe e streaming quando precisa remover o grafo
  persistente, mantendo estado
  `O(B*N + E*N)` para um lote de `B` configurações;
- apenas uma GPU, L2, `float32` e `int32`;
- sem `sample_weight`, RBC, cosine ou dados precomputed;
- resultados GPU/UFV dependem de executar os jobs fornecidos.
