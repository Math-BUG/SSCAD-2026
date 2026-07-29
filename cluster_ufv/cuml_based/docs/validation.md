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
| `test_against_cuml.py` | cada slice da grade contra uma chamada individual do cuML |
| `test_cli_validation.py` | contagens inválidas, NaN, `minPts=0` e tamanho exato da entrada |
| `test_static_generic.py` | ausência de dispatch/símbolos especializados por cardinalidade no caminho novo |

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
python -m pytest -q tests
```

O job reproduzível é:

```bash
sbatch --cpus-per-task=<CPUS> --mem=<MEMORIA> --time=<HH:MM:SS> \
  scripts/submit_validation.sbatch
```

Ele exige CuPy e cuML, grava `pytest.xml` e falha se o baseline não puder ser
importado.

## Smoke

`scripts/run_smoke_test.sh` gera oito pontos, executa os quatro modos com
cardinalidades recebidas em runtime, valida tamanho/ordem de labels e core
masks e compara `seq` com cuML. O job `submit_smoke.sbatch` define
`SMOKE_REQUIRE_CUML=1`.

## Estado observado nesta sessão

O host local fornecido não tinha `nvcc` ou CMake no `PATH`. Para validar o
código sem alterar o ambiente do cluster, foi instalado um toolchain temporário
e ignorado pelo Git dentro do workspace. O estado final foi compilado no WSL
com:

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

O estado final compilou tanto pelo comando `nvcc` direto abaixo quanto pelo
caminho CMake usado em `scripts/build_cluster_ufv.sh`:

```bash
nvcc -O3 -std=c++17 -lineinfo --expt-relaxed-constexpr \
  -gencode arch=compute_75,code=sm_75 \
  -gencode arch=compute_75,code=compute_75 \
  -Iinclude src/main.cu src/neighborhood.cu src/core_points.cu \
  src/connected_components.cu src/border_assignment.cu src/dbscan_multi.cu \
  src/dbscan_single.cu src/dbscan_multi_eps.cu \
  src/dbscan_multi_minpts.cu src/dbscan_multi_both.cu \
  -o build-local-cuda13/cuml_based_dbscan
```

O binário produzido pelo CMake a partir do estado final passou a suíte
reforçada completa:

```text
23 passed, 1 skipped in 16.25s
```

Os 23 testes cobrem os quatro modos, uma grade combinada 5×6, cardinalidades
variáveis, `eps` muito grande, parâmetros
desordenados e repetidos, batching, `E=257`, `M=257`, borda, monotonicidade,
robustez da CLI e, nos casos não ambíguos comparados com scikit-learn,
ARI/AMI igual a 1, máscara de noise idêntica e mesmo número de clusters. O
único skip foi a grade 3×4 de `test_against_cuml.py`, porque cuML não está
instalado no host local.

Esses resultados provam a compilação e a corretude observada na GPU local; não
são evidência do ambiente da UFV. Comparação direta com cuML, benchmark,
profiling e todos os resultados Slurm permanecem pendentes até os jobs serem
executados no cluster. Nenhum número do cluster foi fabricado.

## Artefatos esperados no cluster

```text
results/smoke/JOB_ID/
  environment.txt
  build.log
  execution.log
  smoke_report.json
  job_status.txt

results/validation/JOB_ID/
  environment.txt
  build.log
  pytest.xml
  job_status.txt

results/benchmark/RUN_ID/
  resultados_brutos_cuml_justo_shardXX_of_YY.csv
  resultados_agregados_cuml_justo.csv
  environment_shard_XX.txt
  job_status_shard_XX.txt
```

Depois de um job real, registre neste documento o job ID, estado, GPU,
driver, CUDA, `CUDA_ARCH`, versões CuPy/cuML, ARI/AMI e caminhos dos
resultados. Até isso ocorrer, esses campos devem permanecer explicitamente
“não executado”.
