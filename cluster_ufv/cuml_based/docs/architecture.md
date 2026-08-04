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
- vizinhança brute force com backends `direct`, `tiled` e `cublas`;
- `eps >= 0` e `minPts >= 1`;
- vetores de parâmetros definidos integralmente em tempo de execução.

Métricas diferentes, dados precomputed, `sample_weight`, `float64`, índices
`int64`, RBC/Ball Cover e multi-GPU são rejeitados por não existirem na API
atual. Não há fallback silencioso para outra semântica.

## Fluxo compartilhado

```text
X na GPU + eps ordenados + backends resolvidos
          |
          v
tiles de pares não ordenados (i < j)
          |
          +--> histograma first_eps --> counts[E,N] --> core_limit[E,N]
          |
          +--> packed: first_eps[N*(N-1)/2] + Union-Find/border sem L2 extra
          |
          +--> streaming: Union-Find + border por tiles, sem CSR global
          |
          `--> csr: CSR(max_eps) sem diagonal + edge_level opcional
                               |
                               v
                   labels[(E*M),N]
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

## Vizinhança e backends de grafo

Os três backends de distância compartilham a mesma classificação por
`first_eps_index`:

```text
distance_squared <= eps_squared[first_eps_index]
```

O kernel incrementa um histograma nesse primeiro nível e faz uma soma
acumulada ao longo de `eps`. Assim, todas as contagens são produzidas sem
recalcular a distância para cada parâmetro e sem atomics em `counts`.

O backend `direct` atribui uma linha a cada thread e percorre colunas e
dimensões sequencialmente. Ele é mantido como referência e evita o custo de
barreiras para problemas pequenos ou de baixa dimensão.

O backend `tiled` usa blocos fixos de 256 threads:

```text
8 warps / 8 linhas proprietárias
32 lanes / 32 colunas por tile
32 features por tile
```

Cada bloco percorre todas as colunas em ordem. As linhas usam
`shared[8][32]`; as colunas são carregadas transpostas em `shared[32][33]`,
com padding para evitar conflitos de bancos. Cada feature da linha é
reutilizada por 32 pares e cada feature da coluna por oito pares. Não se
materializa uma matriz de distâncias ou adjacência densa.

Um warp é o único proprietário do histograma e da linha CSR correspondente.
Ballots agrupam lanes com o mesmo `first_eps_index` na primeira passagem e
compactam arestas na segunda. Isso dispensa atomics, preserva colunas CSR em
ordem crescente e mantém determinismo. Tails de `N`, `D` e `batch_rows` são
predicados; todas as threads continuam participando das barreiras.

`RunOptions::distance_backend` aceita `direct`, `tiled`, `cublas` ou `auto`.
No caminho CSR, `auto` usa `cublas` para
`N >= 128 && D >= 128`, `tiled` para
`N >= 64 && D >= 32 && batch_rows >= 8` e `direct` nos demais casos. No
caminho packed ou streaming, `auto` mede tiles reais com eventos CUDA em até
três regiões representativas. Cada candidato usa cinco amostras intercaladas;
a decisão usa a mediana, histerese de 5% e desempate estável
`direct -> tiled -> cublas`. O cache por dispositivo, entrada, forma e
parâmetros preserva também as medianas e a quantidade de amostras.
A CLI e o runner registram solicitação e decisão resolvida; uma escolha
explícita nunca sofre fallback silencioso.

O backend `cublas` calcula `||x||² + ||y||² - 2 x·y` com
`cublasGemmEx`, FP32 pedante e atomics desabilitados. Para preservar a
semântica inclusiva de `distance <= eps` apesar do arredondamento de GEMM,
comparações próximas da fronteira são refinadas com o cálculo L2 direto.

No backend de grafo `csr`, as contagens continuam incluindo o próprio ponto,
mas a diagonal não é armazenada. O scan consome diretamente a última linha de
`counts`, aplicando `count-1`; não existe buffer `degree` duplicado nem redução
de `nnz` no regime int32 seguro. Para `n_eps=1` e distância `direct`, cada par
`i<j` atualiza os dois endpoints. Se couber no orçamento, um bitset triangular
de um bit por par permite construir o CSR sem recalcular L2; caso contrário, a
segunda passagem continua triangular. Para múltiplos eps, a construção genérica
mantém duas passagens e grava somente arestas válidas em `max(eps)`.

Como contrato de observabilidade, `WorkspaceInfo::nnz` significa sempre o
número de arestas dirigidas fora da diagonal em `max(eps)`, inclusive nos
backends packed e streaming. `estimated_nnz` usa `ceil` antes da saturação para
que a estimativa de capacidade nunca seja arredondada para baixo.

O grafo dirigido simétrico é:

```text
row_offsets[N+1]
column_indices[nnz]
edge_level[nnz]              # ausente quando n_eps=1
```

Uma aresta é ativa para a configuração `e` quando `edge_level <= e`. Não
existe matriz `E * N * N`.

O backend `packed` persiste um único nível `first_eps` por par não ordenado:

```text
pair_level[N*(N-1)/2]
```

A largura é `uint8`, `uint16` ou `int32`; ao contrário de `edge_level`, ela
também precisa representar o sentinela `n_eps`. O histograma de vizinhos é
reduzido por linha em memória compartilhada, evitando dois atomics globais por
par no caso comum. Componentes de `eps` consecutivos reutilizam o forest
anterior e processam somente arestas/endpoints recém-ativados. Assim, o
cálculo L2 ocorre uma vez, sem duplicação dirigida, enquanto Union-Find e
border leem apenas os níveis compactos.

O backend de grafo `streaming` percorre cada par não ordenado somente uma vez
por passe e aplica a contribuição simetricamente:

1. conta vizinhos e constrói `core_limit`;
2. mantém os parents globais e aplica uniões core-core enquanto percorre tiles;
3. depois do flatten, percorre tiles para atribuir borders pela menor raiz core.

O buffer transitório do streaming é proporcional ao tile, não a `nnz`; não há CSR global,
duplicação `(i,j)/(j,i)` nem limite global de `INT_MAX` arestas. O caminho
`csr` continua selecionável por `--graph-backend csr` para baseline e
regressão. Em `auto`, uma amostra estratificada de até 512 pontos estima
densidade/`nnz`; o planner usa CSR no regime realmente esparso, packed quando
o triângulo compacto cabe e streaming como fallback limitado por memória.
`graph_backend_requested`, `graph_backend_resolved`,
`estimated_graph_density`, `estimated_nnz`, estimativas de bytes/custo e o
motivo da seleção tornam o dispatch auditável. Casos grandes de multi-minPts
com densidade de até 2%, pelo menos quatro configurações e `D <= 64` priorizam
CSR quando sua estimativa de avaliações de distância não é pior que a de
packed. Packed mantém prioridade quando tem vantagem estrita de cálculo e
cabe com ampla folga; tiny e ultra-esparsos continuam protegidos pelo CSR, e
streaming permanece o fallback de memória.

No CSR, `edge_level` usa `uint8`, `uint16` ou `int32` conforme `n_eps`. Essa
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
- opera no CSR/`edge_level`, no triângulo packed e nos tiles do caminho
  streaming;
- permite parents independentes por bloco de configurações;
- mantém a regra essencial do DBSCAN: somente arestas core-core unem
  componentes.

Cada união encontra raízes, aplica path splitting concorrente e usa `atomicCAS`
para ligar a raiz numericamente maior à menor. Se outro thread alterar a raiz,
a operação relê as raízes e repete. Um passe posterior achata todos os parents.
No CSR, um warp processa cada linha e todas as variantes de `minPts` de um
segmento juntas. CSR e packed reaproveitam o forest entre configurações
monotônicas e processam apenas arestas ou endpoints core recém-ativados. No
streaming, os parents permanecem globais durante todos os tiles. Nos três
caminhos, componentes que atravessam limites de lote não exigem merge posterior
de labels.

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

1. `batch_rows`: dimensão espacial do trabalho. No caminho CSR, limita linhas
   por lançamento; em packed e streaming, participa do tamanho dos tiles
   transitórios. Nenhuma adjacência densa `batch_rows * N` é persistida.
2. `configuration_batch_size`: quantidade de combinações `(eps,minPts)` cujos
   parents/labels in-place e core masks residem simultaneamente na GPU.
   Quando zero, é calculada a partir de `cudaMemGetInfo` e
   `memory_fraction`. No streaming, os passes de Union-Find e border percorrem
   novamente os tiles para cada lote de configurações, trocando recomputação
   controlada por memória `O(B*N)`; packed relê os níveis já armazenados, sem
   recalcular L2.

Os labels de cada bloco são copiados para host depois que seus eventos
terminam, e os buffers GPU são reutilizados. Contagens e `core_limit` não são
recalculados ao trocar o bloco de configurações.

## Workspace e limites

Além da entrada `4*N*D`, que pertence ao chamador, o caminho CSR reporta:

```text
fixed =
    4*E                         eps²
  + 4*M                         minPts
  + 4*E*N                       counts
  + status                      apenas overflow/build que exigem verificação
  + scan_temp
  + width(core_limit)*E*N
  + bitset[N*(N-1)/2 bits]      opcional, eps fixo/direct

graph =
    4*(N+1)
  + 4*nnz
  + width(edge_level)*nnz       zero quando E=1

configuration_batch =
    B*N*(4 parent/label + 1 core_mask)

peak =
    max(fixed + graph,
        graph + width(core_limit)*E*N + configuration_batch)
```

No packed:

```text
graph = width(pair_level)*N*(N-1)/2
```

Os picos de CSR e packed também incluem, conforme o backend de distância,
normas `N*sizeof(float)`, posições transitórias e um tile de produtos FP32 mais
a reserva da biblioteca cuBLAS. O planner considera fases com vidas úteis
disjuntas pelo máximo, e não pela soma, e reduz o tile depois que o `nnz` exato
do CSR é conhecido.

No streaming, `graph=0` nos metadados: o armazenamento dependente de densidade
é substituído por `first_eps[tile_rows*tile_columns]` e, no produtor cuBLAS,
um tile FP32 de produtos escalares. Contagens/core limits e o estado
Union-Find/labels continuam proporcionais a `E*N` e `B*N`.

`B` é `configuration_batch_size`. Depois que a entrada já reside na GPU, o
código captura uma vez `memory_fraction * cudaMemGetInfo(free)` como orçamento
único. Os defaults da CLI são `memory_fraction=0.80` e
`max_graph_mib=1024 MiB`; um valor de cap `<= 0` o desativa. Antes de alocar o
grafo, verifica esse orçamento e `max_graph_mib`.
Buffers de contagem e scan são liberados antes do batching de configurações; o
tamanho de `B` é calculado sobre o saldo do mesmo orçamento, sem aplicar a
fração novamente. Apenas o backend CSR usa índices `int32`, rejeita
`nnz > INT_MAX` e pode exigir `O(N²)` armazenamento quando o grafo é denso.

## Timings

Eventos CUDA medem:

- `neighborhood_ms`: classificação de distâncias e contagens; no CSR inclui
  soma de graus, scan e construção do grafo;
- `core_marking_ms`: cálculo de `core_limit`;
- `graph_or_union_ms`: inicialização, união e flatten por blocos;
- `border_assignment_ms`: labels e core masks por blocos.

No CSR, `csr_count_and_sum_ms`, `csr_scan_ms` e
`csr_adjacency_build_ms` decompõem `neighborhood_ms`. Packed/streaming também
reportam as medianas e o estado do cache do autotuner de distância.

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
| Grafo | Tiled default ou CSR limitado | Seleção automática entre CSR, packed e streaming; escolha explícita para baseline |
| Distância L2 | Caminho próprio da implementação | `direct`, tile compartilhado 8×32 ou cuBLAS FP32 pedante |
| Border | Varia entre backends | Passe separado determinístico |
| Dependências | CUDA/Thrust | CUDA Runtime + CUB + cuBLAS do Toolkit |

O arquivo experimental original não foi substituído nem modificado.
