# Arquitetura da implementação independente

## Escopo

`cuml_based_dbscan` é uma implementação CUDA independente, no repositório
`SSCAD 2026`. O working tree foi iniciado a partir do repositório-fonte
[`Math-BUG/INF-494`](https://github.com/Math-BUG/INF-494), que não é o nome do
projeto atual. O cuML não é linkado, modificado nem chamado pelo caminho de
execução. Ele aparece somente nos testes e benchmarks como baseline.

O caminho suportado nesta versão é:

- uma GPU;
- entrada `float32` row-major;
- índices e labels `int32`;
- distância euclidiana ao quadrado;
- vizinhança brute force;
- `eps >= 0` e `minPts >= 1`;
- vetores de parâmetros definidos integralmente em tempo de execução.

Métricas diferentes, dados precomputed, `sample_weight`, `float64`, índices
`int64`, RBC/Ball Cover e multi-GPU são rejeitados por não existirem na API
atual. Não há fallback silencioso para outra semântica.

## Fluxo compartilhado

```text
X na GPU + eps ordenados
          |
          v
distâncias por lotes de linhas
          |
          +--> histograma first_eps --> counts[E,N] --> core_limit[E,N]
          |
          `--> CSR(max_eps) + edge_level[nnz]
                         |
                         v
             blocos de configurações (e,m)
                |                     |
                v                     v
       Union-Find core-core     atribuição de border
                |                     |
                `---------> labels[(E*M),N]
```

O mesmo fluxo cobre `seq`, Multi-EPS, Multi-minPts e Multi-Both. Os arquivos
`dbscan_single.cu`, `dbscan_multi_eps.cu`, `dbscan_multi_minpts.cu` e
`dbscan_multi_both.cu` são apenas wrappers de API; todos chamam
`run_dbscan_grid`. Não há dispatch por uma cardinalidade exata de parâmetros.

## Parâmetros, ordenação e layouts

`ParameterGrid::make` valida, ordena estavelmente e mantém os mapas
`sorted_to_original`. Valores repetidos são preservados. Depois da execução,
labels, core masks e contagens são remapeados para a ordem fornecida pelo
usuário.

Os layouts públicos são:

```text
counts[e * N + i]
combo = e * n_minpts + m
labels[combo * N + i]
core_mask[combo * N + i]
```

Para Multi-EPS, `n_minpts=1`; para Multi-minPts, `n_eps=1`; para `seq`, ambos
valem um.

## Vizinhança e CSR

Para cada linha `i`, o kernel calcula `distance_squared(i,j)` uma vez por par
na passagem de graus. Uma busca binária encontra o menor `first_eps_index` tal
que:

```text
distance_squared <= eps_squared[first_eps_index]
```

O kernel incrementa um histograma nesse primeiro nível e faz uma soma
acumulada ao longo de `eps`. Assim, todas as contagens são produzidas sem
recalcular a distância para cada parâmetro e sem atomics em `counts`.

Uma segunda passagem, necessária para construir CSR depois que os graus são
conhecidos, calcula cada distância uma vez nessa passagem e grava somente
arestas válidas em `max(eps)`. A comparação é inclusiva e o próprio ponto
pertence à vizinhança. O grafo dirigido simétrico é:

```text
row_offsets[N+1]
column_indices[nnz]
edge_level[nnz]
```

Uma aresta é ativa para a configuração `e` quando `edge_level <= e`. Não
existe matriz `E * N * N`.

`edge_level` usa `uint8`, `uint16` ou `int32` conforme `n_eps`. Essa
especialização é apenas pela largura segura do índice, nunca por uma contagem
exata. O caminho suporta `n_eps > 255` sem truncamento.

## Core points

Para cada `(e,i)`, uma busca `upper_bound` sobre `minPts` ordenados produz:

```text
core_limit[e * N + i] =
    quantidade de thresholds minPts satisfeitos por counts[e * N + i]
```

Logo, `i` é core em `(e,m)` exatamente quando `m < core_limit[e*N+i]`.
`core_limit` usa uma representação `limit_plus_one`, na qual zero significa
“não core para nenhum threshold”. A largura é escolhida dinamicamente entre
`uint8`, `uint16` e `int32`; nenhuma máscara `bool[E*M*N]` é mantida na GPU.

## Componentes conexos

Foi escolhida uma Union-Find própria em vez de
`raft::sparse::weak_cc_batched` porque:

- remove RAFT, cuVS e RMM das dependências de build;
- opera diretamente no CSR compartilhado e em `edge_level`;
- permite parents independentes por bloco de configurações;
- mantém a regra essencial do DBSCAN: somente arestas core-core unem
  componentes.

Cada união encontra raízes e usa `atomicCAS` para ligar a raiz numericamente
maior à menor. Se outro thread alterar a raiz, a operação relê as raízes e
repete. Um passe posterior achata todos os parents. O grafo é global, portanto
componentes que atravessam limites de `batch_rows` não precisam de um merge de
labels entre batches.

## Border e noise

O passe de borda é separado da Union-Find:

- core recebe sua raiz achatada;
- non-core procura vizinhos core ativos no mesmo `eps`;
- se houver, recebe a menor raiz core adjacente;
- caso contrário, recebe `-1`.

Assim, um border nunca conecta dois componentes core. Quando um border alcança
mais de um cluster, escolher a menor raiz é determinístico, mas pode diferir da
escolha de outro DBSCAN válido. Os testes comparam a partição dos core points e
tratam o caso ambíguo separadamente.

Labels podem ser compactados na CPU após os eventos CUDA. IDs numéricos não
fazem parte do critério de equivalência.

A CLI isolada mantém essa conveniência habilitada por padrão, mas o runner de
benchmark passa `--final-relabel 0`: as roots já são labels DBSCAN válidas e
isso evita colocar trabalho host não medido dentro de uma comparação centrada
em GPU.

## Batching

Há dois eixos independentes:

1. `batch_rows`: linhas de `X` processadas por lançamento nos dois passes de
   distância. Nenhuma adjacência densa `batch_rows * N` é persistida; as linhas
   alimentam diretamente contagens ou o CSR global.
2. `configuration_batch_size`: quantidade de combinações `(eps,minPts)` cujos
   parents, labels temporários e core masks residem simultaneamente na GPU.
   Quando zero, é calculada a partir de `cudaMemGetInfo` e
   `memory_fraction`.

Os labels de cada bloco são copiados para host depois que seus eventos
terminam, e os buffers GPU são reutilizados. Distâncias, contagens, CSR e
`core_limit` não são recalculados ao trocar o bloco de configurações.

## Workspace e limites

Além da entrada `4*N*D`, que pertence ao chamador, o pico reportado é:

```text
fixed =
    4*E                         eps²
  + 4*M                         minPts
  + 4*E*N                       counts
  + 4*N                         degree
  + 8                           acumulador de nnz
  + scan_temp
  + width(core_limit)*E*N

graph =
    4*(N+1)
  + 4*nnz
  + width(edge_level)*nnz

configuration_batch =
    B*N*(4 parent + 4 label + 1 core_mask)

peak =
    max(fixed + graph,
        graph + width(core_limit)*E*N + configuration_batch)
```

`B` é `configuration_batch_size`. Depois que a entrada já reside na GPU, o
código captura uma vez `memory_fraction * cudaMemGetInfo(free)` como orçamento
único. Os defaults da CLI são `memory_fraction=0.80` e
`max_graph_mib=1024 MiB`; um valor de cap `<= 0` o desativa. Antes de alocar o
grafo, verifica esse orçamento e `max_graph_mib`.
Buffers de contagem e scan são liberados antes do batching de configurações; o
tamanho de `B` é calculado sobre o saldo do mesmo orçamento, sem aplicar a
fração novamente. Como o escopo usa CSR `int32`, `nnz > INT_MAX` gera erro
explícito. Um `eps` que torne o grafo quase denso ainda pode exigir `O(N²)`
arestas; `batch_rows` divide lançamentos, mas não reduz o CSR persistente.

## Timings

Eventos CUDA medem:

- `neighborhood_ms`: contagens, soma de graus, scan e construção do CSR;
- `core_marking_ms`: cálculo de `core_limit`;
- `graph_or_union_ms`: inicialização, união e flatten por blocos;
- `border_assignment_ms`: labels e core masks por blocos.

`total_ms` é a soma dessas fases e o stdout declara
`timing_scope=gpu_stages_only`. Ficam fora do tempo principal:

- inicialização do contexto;
- alocações host/device;
- H2D da entrada;
- D2H de labels, core masks e contagens;
- leitura/escrita de arquivos;
- compactação CPU dos IDs.

O executável faz um warm-up completo por padrão e o descarta. Ele pode ser
desativado apenas para diagnóstico com `--no-warmup`.

## Diferenças para a implementação experimental

| Tema | Experimental | `cuml_based` |
|---|---|---|
| Caminho para `E=3` | Kernels especializados | Mesmo caminho genérico para todo `E` |
| Parâmetros desordenados | Não validados/remapeados | Ordenação estável e ordem pública original |
| `edge_level` | `unsigned char` no CSR | Largura dinâmica |
| Core | `int[E*M*N]` em Multi-Both | `core_limit[E*N]` |
| Configurações | Parents/labels de toda a grade | Blocos dimensionados por memória |
| Grafo | Tiled default ou CSR limitado | Um CSR de `max(eps)` |
| Border | Varia entre backends | Passe separado determinístico |
| Dependências | CUDA/Thrust | CUDA Runtime + CUB do Toolkit |

O arquivo experimental original não foi substituído nem modificado.
