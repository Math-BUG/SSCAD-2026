# Mapa do DBSCAN do cuML

## Snapshot auditado

- Repositório: [rapidsai/cuml](https://github.com/rapidsai/cuml)
- Branch resolvida: `main`
- Commit exato: [`6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db`](https://github.com/rapidsai/cuml/commit/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db)
- Data do commit: `2026-07-28T15:34:56-04:00`
- Versão declarada no snapshot: [`26.10.00`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/VERSION)
- Data em que `refs/heads/main` foi resolvida: 2026-07-28

Todos os links do cuML abaixo estão fixados nesse SHA. O repositório do cuML foi
inspecionado de forma somente leitura e não foi modificado nem copiado para o
`SSCAD 2026`.

O `SSCAD 2026` é o projeto atual. O repositório
[`Math-BUG/INF-494`](https://github.com/Math-BUG/INF-494) é apenas seu
repositório-fonte inicial e é distinto do upstream cuML auditado nesta página.

O cuML 26.10 declara dependências `26.10.*` de cuVS, RAFT e RMM, mas seu CMake
usa `${rapids-cmake-checkout-tag}` ou o pacote encontrado no ambiente, e não
registra um SHA transitivo literal nos arquivos auditados. Para conferir o
comportamento das primitivas foram inspecionados também os tags compatíveis
`v26.10.00a`; esses SHAs auxiliares são registrados na seção
[Dependências externas](#dependências-externas), sem alegar que são
necessariamente os mesmos binários usados por qualquer instalação de cuML.

## Fluxo efetivo

1. `python/cuml/cuml/cluster/dbscan.pyx::DBSCAN.fit` valida/converte a entrada
   para row-major na GPU, aloca labels e chama uma sobrecarga C++ de
   `ML::Dbscan::fit`.
2. `cpp/src/dbscan/dbscan.cu::fit` seleciona `float`/`double`,
   `int32`/`int64` e single-GPU/OPG, e encaminha para `dbscanFitImpl`.
3. `dbscanFitImpl` escolhe o algoritmo de vizinhança, estima o batch, consulta o
   tamanho do workspace chamando `Dbscan::run(..., workspace=nullptr, ...)`,
   aloca um `rmm::device_uvector<char>` e chama `run` novamente.
4. `Dbscan::run` faz uma primeira passagem, em ordem reversa dos batches, para
   obter grau, número de arestas e máscara global de core points. A vizinhança
   do batch zero fica residente.
5. Uma segunda passagem, em ordem direta, reconstrói a vizinhança dos batches
   posteriores, converte a matriz booleana `batch_size x N` para CSR, executa
   `raft::sparse::weak_cc_batched` e combina os labels entre batches.
6. O runner torna os IDs monotônicos, converte o sentinela de não rotulado para
   `-1`, desloca os IDs válidos para começar em zero e, opcionalmente, extrai os
   índices dos core samples.

Consequência para o projeto multiparamétrico: o cuML compartilha memória por
batch, mas no caminho brute-force atual recalcula a vizinhança para todo batch
`i > 0` entre as duas passagens. Isso não é um laço por configuração; ainda
assim, a nova implementação não deve multiplicar esse trabalho por `n_eps` ou
`n_minpts`.

## Mapa de código e decisão de adaptação

| Componente | Arquivo original | Função ou kernel | Responsabilidade | Dependências | Possibilidade de reutilização | Estratégia de adaptação no `SSCAD 2026` |
|---|---|---|---|---|---|---|
| API pública C++ | [`cpp/include/cuml/cluster/dbscan.hpp`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/include/cuml/cluster/dbscan.hpp#L20-L111) | `ML::Dbscan::fit` (quatro sobrecargas), `EpsNnMethod` | Expõe tipos `float`/`double`, labels `int32`/`int64`, métrica, pesos, budget por batch, brute force/RBC e OPG. | `raft::handle_t`, tipos/log/export do cuML. | Não reutilizar a API: ela representa um único `(eps,min_pts)` e acopla o chamador ao cuML/RAFT. | Manter API própria com vetores e tamanhos de runtime (`eps_values`, `n_eps`, `minpts_values`, `n_minpts`) e wrappers single/multi. |
| Entrada C++ e dispatch | [`cpp/src/dbscan/dbscan.cu`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/dbscan.cu) | `fit` -> `dbscanFitImpl<T,Index_,opg>` | Materializa as combinações de tipo e seleciona single-GPU ou OPG. | API cuML, RAFT CUDA utilities. | Reutilizar apenas o padrão de dispatch, não o arquivo. | O escopo inicial fixa `float32`/`int32`/uma GPU; rejeitar opções não suportadas explicitamente. |
| Seleção do batch | [`cpp/src/dbscan/dbscan.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/dbscan.cuh#L22-L87) | `compute_batch_size` | Estima bytes por linha, limita pelo budget, linhas locais e risco de overflow de `N*batch_size`. | Logging/asserts do cuML, limites de tipo. | Adaptável como política e checagens; a fórmula não cobre os novos arrays multiparamétricos. | Implementar cálculo independente e com overflow checado, somando `counts`, `edge_level`, `core_limit`, parents e labels; tratar o budget como limite do workspace temporário, não da memória total. |
| Orquestração e alocação | [`cpp/src/dbscan/dbscan.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/dbscan.cuh#L89-L206) | `dbscanFitImpl` | Escolhe `algo_vd/adj/ccl`, estima memória disponível, consulta/aloca workspace e chama o runner. | `cudaMemGetInfo`, NVTX, `rmm::device_uvector`. | Adaptar a separação “consultar tamanho/alocar/executar”, sem importar RMM. | Usar RAII próprio sobre CUDA Runtime; aceitar `batch_rows`/budget configurável e manter dados residentes na GPU. |
| Runner principal | [`cpp/src/dbscan/runner.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/runner.cuh#L99-L437) | `Dbscan::run` | Particiona workspace, executa as duas passagens, CC, merge, relabel e core indices. | Todos os módulos DBSCAN abaixo, RAFT, cuVS RBC, RMM, Thrust, CUDA. | Reutilizar a decomposição em fases e invariantes, não copiar o runner monolítico. | Separar neighborhood, core limits, Union-Find, border e materialização de labels; compartilhar CSR do maior `eps` e processar configurações em blocos. |
| Estrutura de vizinhança/grau | [`cpp/src/dbscan/vertexdeg/pack.h`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/vertexdeg/pack.h), [`runner.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/vertexdeg/runner.cuh) | `VertexDeg::Pack`, `VertexDeg::run` | Agrupa buffers e seleciona caminho normal ou matriz precomputed. | cuVS RBC, RMM e tipos cuML. | O contrato de buffers é útil; os tipos são acoplados. | Usar uma estrutura própria e pequena, com layouts documentados e sem `void*` para tipos de índices de parâmetro. |
| Epsilon-neighborhood brute-force | [`cpp/src/dbscan/vertexdeg/algo.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/vertexdeg/algo.cuh#L151-L256) | `VertexDeg::Algo::launcher` | Para L2, passa `eps*eps` à primitiva cuVS; produz `adj[batch,N]` e `vd[batch+1]`. Para cosine, normaliza e restaura a entrada. | `cuvs::neighbors::epsilon_neighborhood::compute`, mdspan e linalg RAFT, RMM, CUDA. | Dependência pontual possível se versões compatíveis estiverem instaladas, mas traz cuVS+RAFT+RMM e não resolve multi-EPS. | Implementação independente CUDA de L2². Cada par é lido uma vez por passagem; busca binária encontra `first_eps_index`; acumular contagens e gravar `edge_level` no CSR do maior `eps`. |
| Primitiva epsilon-neighborhood | [`cuVS epsilon_neighborhood.hpp`](https://github.com/rapidsai/cuvs/blob/c9adf11994abd573771e1f92c83afcc65bc2f326/cpp/include/cuvs/neighbors/epsilon_neighborhood.hpp), [`detail/epsilon_neighborhood.cuh`](https://github.com/rapidsai/cuvs/blob/c9adf11994abd573771e1f92c83afcc65bc2f326/cpp/src/neighbors/detail/epsilon_neighborhood.cuh#L14-L246) | `epsilon_neighborhood::compute`, `EpsUnexpL2SqNeighborhood`, `epsUnexpL2SqNeighKernel` | Faz contração em tiles, calcula L2², aplica comparação inclusiva `distance_squared <= eps`, grava adjacência booleana e reduz graus/nnz. | cuVS, RAFT contractions/reductions, CUDA. | O comportamento externo e a organização em tiles são referência; o kernel upstream e suas camadas de contractions não foram copiados. | O backend local `tiled` é uma implementação independente CUDA Runtime: 8 warps possuem 8 linhas, percorrem tiles de 32 colunas/features, classificam `first_eps` sem matriz `N×N` e mantêm fallback `direct`. |
| Ball Cover/RBC | [`cpp/src/dbscan/vertexdeg/algo.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/vertexdeg/algo.cuh#L77-L149), [`runner.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/runner.cuh#L130-L232) | `eps_nn<float,int64_t>`, `ball_cover::build`, `ball_cover::eps_nn` | Caminho esparso opcional; produz CSR diretamente. O cuML faz fallback para brute em combinações não suportadas. | cuVS Ball Cover, RAFT views, `float` + `int64`. | Fora do escopo inicial e incompatível com a meta de dependências mínimas. | Rejeitar `RBC` explicitamente; considerar integração opcional futura, nunca como único caminho. |
| Distâncias precomputed | [`cpp/src/dbscan/vertexdeg/precomputed.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/vertexdeg/precomputed.cuh) | `VertexDeg::Precomputed::launcher` | Limiariza `dist <= eps` e reduz a matriz para grau e nnz, com soma ponderada opcional. | RAFT linalg/atomics, CUB, CUDA. | Fora do escopo inicial. | Emitir erro claro para métrica precomputed; não transportar esse caminho. |
| Core points | [`cpp/src/dbscan/corepoints/compute.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/corepoints/compute.cuh) | `CorePoints::compute` | Para cada ponto do batch, grava `mask[global_id] = degree >= min_pts`; usa grau ponderado quando há `sample_weight`. | Thrust e política do handle RAFT. | Regra trivial e segura para reimplementação independente. | Para cada `(eps,ponto)`, calcular `core_limit` como número de valores ordenados de `minPts` satisfeitos; não materializar `bool[E,M,N]`. |
| Troca de core points OPG | [`cpp/src/dbscan/corepoints/exchange.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/corepoints/exchange.cuh) | `CorePoints::exchange` | Faz `allgatherv` da máscara entre ranks. | RAFT comms/NCCL. | Não reutilizar no escopo de uma GPU. | Rejeitar multi-GPU; documentar como extensão futura separada. |
| Adjacência e CSR | [`cpp/src/dbscan/adjgraph/pack.h`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/adjgraph/pack.h), [`runner.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/adjgraph/runner.cuh), [`algo.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/adjgraph/algo.cuh) | `AdjGraph::run`, `AdjGraph::Algo::launcher` | Faz exclusive scan de `vd` e converte `bool[batch,N]` em colunas CSR. | Thrust scan, `raft::sparse::convert::adj_to_csr`, RMM/CUDA. | O formato CSR é reutilizável; a chamada RAFT é opcional, não necessária. | CUB/Thrust para scan e kernel próprio de preenchimento. Construir CSR apenas para `max_eps`, com `edge_level` paralelo às colunas. |
| Conversão RAFT para CSR | [`raft/sparse/convert/csr.cuh`](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/sparse/convert/csr.cuh#L66-L98), [`detail/adj_to_csr.cuh`](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/sparse/convert/detail/adj_to_csr.cuh#L24-L162) | `adj_to_csr`, `adj_to_csr_kernel` | Usa contadores atômicos por linha; as colunas CSR resultantes são deliberadamente não ordenadas. | RAFT resources/atomics/vectorized, CUDA, RMM header. | Adaptar apenas o contrato e as checagens. | O projeto pode preencher CSR deterministicamente ou aceitar colunas não ordenadas; testes não devem depender da ordem das arestas. |
| Componentes conexos | [`cpp/src/dbscan/runner.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/runner.cuh#L302-L377), [`raft/sparse/csr.hpp`](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/sparse/csr.hpp#L18-L97), [`raft/sparse/detail/csr.cuh`](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/sparse/detail/csr.cuh#L33-L158) | `raft::sparse::WeakCCState`, `weak_cc_batched`, `weak_cc_label_device` | Inicializa labels, propaga o menor label até convergência no subgrafo do batch e aceita predicate de core point. | RAFT, RMM `device_scalar/device_uvector`, CUDA; sincronização device-host a cada iteração. | Dependência pontual possível, mas acopla fortemente e exige merge específico entre batches. | Usar Union-Find CUDA independente, parent separado por configuração/bloco; unir arestas somente quando os dois extremos são core para a configuração. |
| Merge de labels entre batches | [`cpp/src/dbscan/mergelabels/runner.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/mergelabels/runner.cuh), [`raft/label/merge_labels.cuh`](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/label/merge_labels.cuh), [`detail/merge_labels.cuh`](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/label/detail/merge_labels.cuh#L21-L144) | `MergeLabels::run`, `raft::label::merge_labels`, `propagate_label_kernel`, `reassign_label_kernel` | Cria equivalências `(labels_a[i],labels_b[i])` somente onde `core_mask[i]` é true; depois reaplica o menor label a todos os pontos. | RAFT label/linalg e CUDA. | Não necessário com um DSU persistente por configuração. | Preservar o invariante: border nunca cria equivalência entre componentes core. Processar arestas em batches contra parents persistentes elimina o merge de labellings. |
| Merge OPG | [`cpp/src/dbscan/mergelabels/tree_reduction.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/mergelabels/tree_reduction.cuh) | `MergeLabels::tree_reduction` | Redução binária de arrays de labels entre ranks via device send/recv. | RAFT comms/NCCL. | Fora do escopo inicial. | Não transportar. |
| Border assignment | Não há arquivo ou kernel separado no cuML. A regra está em [`weak_cc_label_device`](https://github.com/rapidsai/raft/blob/05685494ec6df45732dfc5fa11363b4965f682c8/cpp/include/raft/sparse/detail/csr.cuh#L40-L86) e no merge acima. | `weak_cc_init_all_kernel`, `weak_cc_label_device`, `reassign_label_kernel` | Non-core começa em `MAX_LABEL`; um core pode propagar label a vizinho non-core; non-core pode receber label, mas não o propaga nem conecta dois componentes core. Entre batches, apenas core cria equivalência. | RAFT sparse/label. | Reutilizar a semântica, não a implementação. | Fazer passe separado: primeiro componentes apenas de core; depois cada non-core consulta vizinhos core válidos e recebe um root canônico (por exemplo, o menor) ou `-1`. Isso evita que border una clusters. |
| Relabel final e core indices | [`cpp/src/dbscan/runner.cuh`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/runner.cuh#L43-L73), [linhas 397-432](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/src/dbscan/runner.cuh#L397-L432) | `final_relabel`, `relabelForSkl`, `thrust::copy_if` | Compacta labels, converte `MAX_LABEL` em ruído `-1`, desloca IDs e extrai índices core. | `raft::label::make_monotonic`, Thrust, CUDA. | Reimplementação simples; IDs exatos não fazem parte da equivalência semântica do DBSCAN. | Canonicalizar roots de forma determinística e gerar labels contíguos quando solicitado; validação principal compara partições/ARI, não IDs crus. |
| Binding Python | [`python/cuml/cuml/cluster/dbscan.pyx`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/python/cuml/cuml/cluster/dbscan.pyx) | `DBSCAN.fit`, `DBSCAN.fit_predict`, declarações `cdef extern ... fit` | Converte entradas com `check_inputs`, aloca arrays CuPy, escolhe métrica/algoritmo/dtypes, passa device pointers ao C++ e sincroniza o handle. | Cython, CuPy, pylibraft, internals do cuML. | Não reutilizar: exigiria construir/extender o cuML e violaria a arquitetura independente. | Usar a interface própria do projeto (executável ou biblioteca) e manter `cuml.cluster.DBSCAN` somente no código de validação/baseline. |

## Regras observadas que precisam ser preservadas

### Epsilon-neighborhood e grau

- O brute-force opera sobre `x = batch x D` contra `y = N x D` e produz
  `adj = batch x N` em row-major.
- Para euclidiana, o cuML passa `eps²` a cuVS, que calcula L2 não expandida
  (distância ao quadrado).
- A comparação é inclusiva: `distance_squared <= eps_squared`.
- O próprio ponto entra na vizinhança quando `eps >= 0`, portanto o grau é
  compatível com a definição de `min_samples` que inclui o próprio ponto.
- `vd[0:batch]` contém graus e `vd[batch]` contém o total de arestas/nnz.
- Com pesos, o critério core usa a soma dos pesos dos vizinhos, não o grau
  inteiro. `sample_weight` não pertence ao escopo inicial independente.

Para multi-EPS, calcular a distância uma vez e encontrar o primeiro índice
compatível no vetor ordenado é a extensão direta dessa regra inclusiva. O
`edge_level` deve representar esse índice sem truncamento silencioso.

### Máscara core

`CorePoints::compute` usa exatamente `degree >= min_pts`. Para valores de
`minPts` ordenados, `core_limit[e*N+i]` pode armazenar quantos thresholds são
satisfeitos. Um ponto é core para `(e,m)` quando `m < core_limit[e*N+i]`.

### CSR

No caminho brute-force, `ex_scan` é o exclusive scan dos graus e `adj_graph`
contém apenas índices de colunas. A rotina RAFT não garante ordenação das
colunas; corretude e testes não podem depender dessa ordem. No caminho RBC,
cuVS já produz `ia/ja`, portanto a conversão densa não é executada.

### Componentes e pontos de borda

O filtro de core passado a `weak_cc_batched` controla **propagação**, e não
simplesmente a presença do vértice:

- core inicia com label próprio; non-core inicia com `MAX_LABEL`;
- label de core pode atingir um non-core adjacente;
- non-core não propaga label e, portanto, não cria caminho entre dois cores;
- no merge entre batches, apenas posições core geram equivalências entre
  grupos;
- a reaplicação final pode escolher o menor label observado para um border;
- pontos sem vizinho core permanecem `MAX_LABEL` e viram `-1`.

Assim, a implementação independente deve unir somente core-core e atribuir
border em passe separado. Um border alcançável por mais de um cluster pode
receber qualquer cluster admissível pela definição usual; escolher o menor
root canônico torna o resultado reproduzível e se aproxima da minimização feita
pelos `atomicMin`/merges observados. A equivalência deve ser validada com casos
não ambíguos e métricas de partição, não por igualdade universal de IDs.

## Batching e workspace

`compute_batch_size` usa:

```text
est_mem_per_row =
    N * sizeof(bool)
  + (neigh_per_row + 2) * sizeof(Index)

est_mem_fixed =
    N * (sizeof(Index) + sizeof(bool))

batch_size =
    floor((max_mbytes_per_batch * 1_000_000 - est_mem_fixed)
          / est_mem_per_row)
```

O tamanho é limitado por `n_owned_rows` e, no brute-force, por
`MAX_LABEL / N`. Quando o usuário não fornece budget, `dbscanFitImpl` estima
`0,8 * memória_total_da_GPU - memória_do_dataset`; o código não usa a memória
livre reportada.

O layout efetivamente particionado por `Dbscan::run`, alinhado a 256 bytes, é:

| Buffer | Elementos |
|---|---:|
| `adj` | `N * batch_size` bool |
| `core_pts` | `N` bool |
| `m` | 1 bool |
| `vd` | `batch_size + 1` índices |
| `ex_scan` | `batch_size + 1` índices |
| `row_counters` | `batch_size` índices |
| `labels_temp` | `N` índices |
| `work_buffer` | `N` índices |
| `wght_sum` | `batch_size` valores, somente com pesos |

`adj_graph` é um `rmm::device_uvector<Index>` separado, redimensionado para o
maior nnz entre os batches. O parâmetro Python é documentado corretamente como
um controle da computação pairwise, não como teto da memória total.

Para o projeto multiparamétrico, o cálculo deve adicionar explicitamente os
buffers `counts[E,N]`, CSR de `max_eps`, `edge_level[nnz]`,
`core_limit[E,N]`, parents/labels por bloco de configurações e temporários de
scan. Nenhum layout pode ser `O(E*M*N²)`.

## Dependências externas

| Projeto | Versão/commit conferido | Uso pelo DBSCAN auditado | Decisão para a implementação independente |
|---|---|---|---|
| cuVS | O cuML exige `26.10.*`; API/implementação conferida no tag `v26.10.00a`, commit [`c9adf11994abd573771e1f92c83afcc65bc2f326`](https://github.com/rapidsai/cuvs/commit/c9adf11994abd573771e1f92c83afcc65bc2f326). | `epsilon_neighborhood::compute` no brute-force e Ball Cover no RBC. | Não exigir no caminho inicial. Implementar L2²/threshold em CUDA próprio. Uma integração opcional futura deve checar versão e manter fallback genérico. |
| RAFT | O cuML exige `26.10.*`; primitivas conferidas no tag `v26.10.00a`, commit [`05685494ec6df45732dfc5fa11363b4965f682c8`](https://github.com/rapidsai/raft/commit/05685494ec6df45732dfc5fa11363b4965f682c8). | Handle/stream/views, linalg, scan/conversão CSR, `weak_cc_batched`, merge/relabel, comms. | Não exigir. Usar CUDA Runtime, CUB/Thrust e Union-Find próprio. |
| RMM | O cuML exige `26.10.*`; container conferido no tag `v26.10.00a`, commit [`f91e13da83bb43bacc47b3b469dc2e5f1d384f4f`](https://github.com/rapidsai/rmm/commit/f91e13da83bb43bacc47b3b469dc2e5f1d384f4f). | `rmm::device_uvector` para workspace, adjacência CSR e temporários; armazenamento é não inicializado e associado a stream/recurso de memória. | Não exigir. Usar RAII próprio com `cudaMalloc/cudaFree` (ou variante async somente quando suportada) e inicialização explícita. |
| CUDA Runtime | Versão definida pelo ambiente de build. | Kernels, streams, atomics e consultas de memória. | Dependência obrigatória. Não fixar arquitetura no fonte. |
| CUB/Thrust | Distribuídos com o CUDA Toolkit no ambiente-alvo. | Scan, reduções, iterações e seleção. | CUB é adequado para scan/redução independente; Thrust pode ser usado pontualmente, sem depender de RAFT. |

As restrições `26.10.*` podem ser verificadas em
[`dependencies.yaml`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/dependencies.yaml#L967-L1063).
O encadeamento de CMake está em
[`get_cuvs.cmake`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/cmake/thirdparty/get_cuvs.cmake),
[`get_raft.cmake`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/cmake/thirdparty/get_raft.cmake) e
[`get_rmm.cmake`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/cpp/cmake/thirdparty/get_rmm.cmake).

## Licença e cabeçalhos

O cuML e os arquivos RAFT/cuVS/RMM inspecionados usam
`SPDX-License-Identifier: Apache-2.0`. Os arquivos DBSCAN do cuML preservam
copyright da NVIDIA; o binding Python usa “NVIDIA CORPORATION & AFFILIATES”.
O snapshot do cuML não contém um `NOTICE` de nível raiz, mas contém
[`LICENSE`](https://github.com/rapidsai/cuml/blob/6b1425d13e0510e7e0334b6fffbe33a8fdcbf0db/LICENSE).

Regras para este projeto:

- código independente apenas inspirado pela arquitetura deve declarar autoria
  local e apontar para `THIRD_PARTY_NOTICES.md`;
- qualquer trecho copiado ou tradução substancial deve reter o copyright e
  SPDX originais, declarar de forma proeminente que foi modificado, citar o
  caminho original e o SHA do cuML;
- a cópia da Apache License 2.0 e o inventário de proveniência ficam em
  `cluster_ufv/cuml_based/THIRD_PARTY_NOTICES.md`;
- marcas NVIDIA, RAPIDS, cuML, RAFT, cuVS e RMM são usadas apenas para
  atribuição técnica; o projeto não sugere endosso.

## Limitações da auditoria

- A análise foi estática; não compilou nem executou o cuML.
- RBC, métrica cosine, matriz precomputed, `sample_weight` e OPG foram mapeados,
  mas estão fora do escopo inicial `float32`/`int32`/L2/uma GPU.
- O SHA do cuML é exato. Os SHAs de RAFT/cuVS/RMM são snapshots compatíveis
  usados para ler as primitivas, não uma prova do SHA transitivo de uma
  instalação binária específica.
- `main` é móvel; qualquer atualização futura do mapa deve resolver e registrar
  um novo SHA antes de comparar comportamento.
