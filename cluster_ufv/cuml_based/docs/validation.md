# Validação

## Critérios

IDs crus de clusters não são comparados. Para cada configuração, a validação
mede ou verifica:

- core mask e número de core points;
- número de clusters e de noise points;
- partição induzida nos core points;
- Adjusted Rand Index (ARI);
- Adjusted Mutual Information (AMI).

Em casos sem border ambíguo, o esperado contra uma chamada individual do cuML
é `ARI = 1.0` e `AMI` aproximadamente `1.0`.

## Suíte automatizada

| Arquivo | Cobertura |
|---|---|
| `test_small_cases.py` | um/dois clusters, noise, duplicados, `minPts=1`, igualdade `distance==eps`, grade 1×1, parâmetros desordenados/repetidos e batching |
| `test_monotonicity.py` | contagens por `eps`, core por `minPts`, `E=257`, `M=257` e seleção `uint16` |
| `test_border_points.py` | border alcançável por dois componentes sem fundi-los |
| `test_against_cuml.py` | os quatro modos, edge cases e grade tiled em `D=33`; cada slice contra uma chamada individual do cuML |
| `test_cli_validation.py` | contagens inválidas, NaN, `minPts=0`, tamanho exato da entrada, precedência CLI/ambiente e valores inválidos dos backends |
| `test_distance_backends.py` | igualdade `direct`/`tiled`/`cublas`, tails de dimensão/lote, limites `N=31/32/33`, grafo denso, `distance==eps`, `E=257`, política CSR `auto` e caso `D=257` contra scikit-learn |
| `test_graph_backends.py` | igualdade CSR/packed/streaming nos quatro modos com `direct`, `tiled` e `cublas`, além das decisões auditáveis de `graph_backend=auto` |
| `test_packed_levels_contract.py` | bijeção do triângulo compacto, largura segura do sentinela em `E=255/256`, contagens/core, união, border, tiles e lotes de configurações contra um oráculo denso |
| `test_streaming_graph_contract.py` | oráculo CPU das três passagens, cobertura única do triângulo superior e border determinístico entre tiles |
| `test_component_reuse.py` | path splitting/compression, varredura conjunta de `minPts` e reaproveitamento monotônico de componentes em CSR e packed |
| `test_static_generic.py` | ausência de dispatch/símbolos especializados por cardinalidade no caminho novo |
| `../tests/test_runner_contract.py` | fingerprint/schema, cache confiável do binário experimental, persistência no CSV, merge de shards e encaminhamento dos três backends somente ao `cuml_based` |
| `../tests/test_graph_backend_contract.py` | build, CLI, runner, metadados, scripts Slurm e datasets `D=64,128,256` dos backends CSR/packed/streaming e do seletor automático |
| `../tests/test_fixed_eps_csr_contract.py` | scan sem `degree`, diagonal/edge levels omitidos, caminho triangular, bitset adaptativo e metadados de eps fixo |
| `../tests/test_submission_script_contract.py` | alocação fail-closed de GPUs, isolamento dos shards, locks, status, merge estrito, warm-up explícito e contrato do A/B serial com cinco braços/11 casos |
| `../tests/test_source_manifest.py` | cobertura e estabilidade do manifesto SHA-256 que identifica os fontes executados |

Os testes leem labels/core como `int32` group-major e calculam ARI/AMI com
scikit-learn. `DBSCAN_MULTI_BIN` seleciona o binário a testar.

## Comandos

Depois do build, em um job com uma GPU:

```bash
cd "SSCAD 2026/cluster_ufv/cuml_based"
export DBSCAN_MULTI_BIN="$PWD/build/cuml_based_dbscan"
python -m pytest -q tests/test_small_cases.py tests/test_monotonicity.py
python -m pytest -q tests/test_border_points.py tests/test_cli_validation.py
python -m pytest -q tests/test_against_cuml.py
python -m pytest -q tests ../tests
```

O job reproduzível é:

```bash
sbatch --cpus-per-task=<CPUS> --mem=<MEMORIA> --time=<HH:MM:SS> \
  scripts/submit_validation.sbatch
```

Ele exige CuPy e cuML, grava `pytest.xml` no formato xUnit 1 e falha se o
baseline não puder ser importado. Cada comparação cuML inclui propriedades
`*_ari` e `*_ami` no XML, além das asserções de equivalência.

## Smoke

`scripts/run_smoke_test.sh` gera oito pontos, executa os quatro modos com
cardinalidades recebidas em runtime, força ainda execuções `seq` com
distância `tiled`/grafo `streaming` e distância `direct`/grafo `packed`,
valida tamanho/ordem de labels e core masks e compara `seq` com cuML. O job
`submit_smoke.sbatch` define `SMOKE_REQUIRE_CUML=1`.

## Evidência observada e validação pendente

Em uma revisão anterior, o host local não tinha `nvcc` ou CMake no `PATH`.
Para validar aquele baseline sem alterar o ambiente do cluster, foi instalado
um toolchain temporário e ignorado pelo Git dentro do workspace. A revisão
anterior foi compilada no WSL com:

```text
GPU: NVIDIA GeForce GTX 1650
driver: 595.97
compute capability / CUDA_ARCH: 7.5 / 75
nvcc: CUDA 13.2, V13.2.86
CMake: 4.4.0
host compiler: GNU 13.3.0
Python: 3.12
NumPy: 2.5.1
pytest: 9.1.1
scikit-learn: 1.9.0
```

Aquela revisão compilou tanto pelo comando `nvcc` direto abaixo quanto pelo
caminho CMake usado em `scripts/build_cluster_ufv.sh`:

```bash
nvcc -O3 -std=c++17 -lineinfo --expt-relaxed-constexpr \
  -gencode arch=compute_75,code=sm_75 \
  -gencode arch=compute_75,code=compute_75 \
  -Iinclude src/main.cu src/neighborhood.cu src/neighborhood_tiled.cu \
  src/core_points.cu \
  src/connected_components.cu src/border_assignment.cu src/dbscan_multi.cu \
  src/dbscan_single.cu src/dbscan_multi_eps.cu \
  src/dbscan_multi_minpts.cu src/dbscan_multi_both.cu \
  -o build-local-nvcc-tiled/cuml_based_dbscan
```

Antes da inclusão dos backends cuBLAS/streaming, o binário produzido pelo CMake
passou a suíte então existente:

```text
42 passed, 9 skipped in 28.51s
```

Esses 42 testes aprovados cobriam os quatro modos, uma grade combinada 5×6,
igualdade entre os backends `direct` e `tiled`, seleção `auto`, dimensões
`1`, `3`, `17`, `33` e `257`, lotes menores que o tile, cardinalidades
variáveis, `eps` muito grande, parâmetros
desordenados e repetidos, batching, `E=257`, `M=257`, borda, monotonicidade,
robustez da CLI e, nos casos não ambíguos comparados com scikit-learn,
ARI/AMI igual a 1, máscara de noise idêntica e mesmo número de clusters.
Os nove skips são exclusivamente os casos de `test_against_cuml.py`, porque
cuML não está instalado no host local.

Na checagem final da revisão atual, sem binário CUDA, foram coletados 183
testes. O resultado automatizado foi `90 passed, 93 skipped`: os 93 skips
exigem o executável GPU. No preflight A100/cuML, o critério de aceitação é
`183 passed, 0 skipped`. O alvo CTest executa a suíte CUDA a partir do binário
recém-compilado; os números locais acima validam os modelos CPU, contratos,
CLI/runner e scripts, mas não a compilação nem a execução CUDA desta revisão.
Em uma amostra diagnóstica local densa com `N=1024`, `D=128`, o tempo
`neighborhood_ms` caiu de `39.289726 ms` (`direct`) para `4.416000 ms`
(`tiled`), com labels e core masks idênticos byte a byte. Esse número é apenas
uma observação na GTX 1650 local, não um resultado da A100/UFV nem uma
caracterização completa de desempenho.

Esses resultados históricos provam a compilação e a corretude observada naquela
revisão na GPU local; não validam o código CUDA atual nem substituem a execução
na UFV. Existem também evidências Slurm de uma revisão anterior: smoke 4710
(`COMPLETED`, `0:0`), validação 4714
(`COMPLETED`, 24 testes aprovados contra CuPy 14.1.1/cuML 26.06.00) e piloto
4720 (`COMPLETED`, CSV bruto e agregado). Esses jobs confirmaram A100,
CUDA 12.6 e o ambiente do cluster, mas antecedem o backend tiled e a suíte
reforçada desta revisão. Portanto, o novo smoke/validação na UFV e o benchmark
completo continuam pendentes; nenhum resultado novo do cluster foi fabricado.

## Artefatos esperados no cluster

```text
results/smoke/JOB_ID/
  environment.txt
  build.log
  execution.log
  smoke_report.json
  source_manifest.json
  job_status.txt

results/validation/JOB_ID/
  environment.txt
  build.log
  pytest.xml
  source_manifest.json
  job_status.txt

results/benchmark/RUN_ID/
  resultados_brutos_cuml_justo_shardXX_of_YY.csv
  resultados_agregados_cuml_justo.csv
  environment_shard_XX.txt
  source_manifest.json
  source_manifest_pre_workers.json
  source_manifest_post_workers.json
  source_manifest_shard_XX.json
  preflight/JOB_ID/pytest.xml
  job_status_shard_XX.txt
  job_status.txt
```

Depois de executar a revisão atual, registre neste documento o novo job ID,
estado, ARI/AMI e caminhos dos resultados. Até isso ocorrer, esses campos da
revisão tiled devem permanecer explicitamente “não executado”.
