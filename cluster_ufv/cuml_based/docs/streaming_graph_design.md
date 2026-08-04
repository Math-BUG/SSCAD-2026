# Grafo DBSCAN por tiles, sem CSR global

## Estado e objetivo

Este documento descreve o backend `streaming` implementado em
`src/streaming_graph.cu` e registra seus invariantes. Ele substitui, no caminho
default, o CSR persistente de `max(eps)` por um fluxo de pares limitado pela
memória. O backend `csr` permanece disponível explicitamente para baseline e
regressão.

O objetivo é preservar exatamente:

- contagens inclusivas (`i` pertence à própria vizinhança);
- todos os `eps` e `minPts` definidos em runtime, inclusive repetidos;
- componentes formadas somente por arestas core-core;
- bordas sem poder conectar duas componentes;
- escolha determinística da menor raiz core adjacente;
- ordem pública original dos parâmetros.

Ao mesmo tempo, o fluxo:

- nunca manter `O(N^2)` arestas;
- avaliar cada par não ordenado `(i,j)`, `i < j`, uma vez por passagem;
- manter componentes que atravessam limites de tiles;
- remover o limite global de `INT_MAX` arestas.

## Por que um CSR por lote não basta

Construir e descartar um CSR para cada lote de linhas reduz o pico de
adjacência, mas perde duas propriedades se os resultados do lote forem
finalizados imediatamente:

1. uma componente pode conter arestas de muitos lotes;
2. a menor raiz adjacente a uma borda só é conhecida depois que todas as
   uniões core-core terminarem.

Os lotes devem ser lotes de **arestas temporárias**, não lotes independentes
de DBSCAN. Os vetores `parent[(eps,minPts), point]` permanecem vivos durante
toda a passagem de conectividade. De modo semelhante, os candidatos de borda
permanecem vivos durante toda a passagem de bordas.

## Enumeração triangular

Particione os pontos em intervalos contíguos. Enumere somente tiles
`tile_row <= tile_column`.

```text
for tile_row in [0, T):
    for tile_column in [tile_row, T):
        if tile_row < tile_column:
            processar todos os pares do produto cartesiano
        else:
            processar somente i < j dentro do tile diagonal
```

Isso cobre cada par não ordenado exatamente uma vez. A diagonal `i == j` não
precisa de cálculo de distância: como `eps >= 0`, cada ponto é inicializado
como vizinho de si mesmo desde o primeiro nível de `eps`.

Um produtor de tiles entrega `first_eps(i,j)`, ou o sentinela `n_eps` quando o
par está fora de `max(eps)`. A implementação materializa níveis `int32`
somente para o tile atual e reutiliza o buffer no tile seguinte. Esse formato
é compartilhado pelos produtores `direct`, `tiled` e `cublas`; o último usa
também um tile FP32 de produtos escalares e reserva 32 MiB para o estado
interno da biblioteca. O tamanho é escolhido pelo orçamento de memória, nunca
por `nnz` global.

## Passagem A: contagens simétricas

Mantenha um histograma `hist[E,N]`, inicialmente zero, e faça:

```text
hist[0,i] = 1                                      para todo i

para cada i < j:
    level = first_eps(distance_squared(i,j))
    se level < E:
        hist[level,i] += 1
        hist[level,j] += 1

counts[e,i] = soma(hist[0:e+1,i])
```

As duas atualizações devem ser atômicas, ou reduzidas primeiro no tile e
publicadas atomicamente ao final. Uma otimização recomendada é manter
histogramas compartilhados para os pontos dos dois lados do tile. Assim, o
número de atomics globais se aproxima de `O(E * pontos_por_tile)` em vez de
duas operações por aresta.

Invariantes depois da passagem A:

```text
counts[e,i] = |{j : distance(i,j) <= eps[e]}|
counts[e,i] <= counts[e+1,i]
core_limit[e,i] = upper_bound(minPts, counts[e,i])
```

`counts` pode continuar `int32`: como `N` já é `int32`, nenhuma contagem
individual excede `INT_MAX`. O número total de pares e os índices de grid
devem usar 64 bits.

## Passagem B: componentes core-core

Inicialize um Union-Find independente para cada configuração residente:

```text
parent[g,i] = i
g = e * M + m
```

Para um par com nível `level`, em cada `e >= level` defina:

```text
active_minpts =
    min(core_limit[e,i], core_limit[e,j])
```

O par deve executar `union(i,j)` exatamente para
`m in [0, active_minpts)`. Isso equivale a exigir que ambos os endpoints
sejam core. O consumidor pode usar uma grade `par_do_tile x configuração`:
ela faz mais testes simples, mas expõe paralelismo e evita um laço serial
grande dentro de uma thread.

Os mesmos `parents` recebem uniões de todos os tiles. Não existe
reconciliação de labels entre lotes: uma aresta entre dois intervalos opera
diretamente no estado global. Kernels no mesmo stream dão a ordenação entre
tiles; `atomicCAS` e leituras atômicas dão a segurança dentro de um kernel.

Depois do último tile, achate todos os parents. Se a união sempre liga a raiz
maior à menor, a raiz final é o menor índice da componente, independente da
ordem de processamento.

Invariante depois da passagem B, para cada configuração `g`:

```text
find_g(i) == find_g(j)
    sse i e j são core e estão conectados por um caminho apenas de core points
```

## Passagem C: bordas

É necessária uma nova passagem triangular depois do `flatten`. Inicialize:

```text
label[g,i] = parent[g,i]  se i é core
label[g,i] = INT_MAX      caso contrário
```

Para cada par vizinho e configuração:

```text
se i é core e j não é: atomicMin(label[g,j], parent[g,i])
se j é core e i não é: atomicMin(label[g,i], parent[g,j])
```

Ao final, converta `INT_MAX` em `-1`.

Não é correto guardar somente o menor índice de core vizinho durante a
passagem B. O menor vizinho direto pode pertencer a uma componente cuja raiz
é maior do que a raiz de outro vizinho. Também não é correto unir a borda ao
core, pois uma borda alcançável por dois clusters passaria a conectá-los.

Os limites `core_limit` permitem reduzir o trabalho por par. Para um `eps`,
sejam `li=core_limit[e,i]` e `lj=core_limit[e,j]`:

```text
m < min(li,lj)       ambos core; nenhuma atualização de borda
lj <= m < li         i core, j border
li <= m < lj         j core, i border
m >= max(li,lj)      ambos non-core
```

Invariante final:

```text
label[g,i] =
    raiz da componente,                         se i é core
    menor raiz entre os core vizinhos ativos,  se i é border
    -1,                                         se i é noise
```

## Batching de configurações

O caminho rápido mantém estado para todas as `G=E*M` configurações:

```text
parents/labels in-place: G*N*4 bytes
core mask temporária: G*N bytes
```

Isso costuma ser pequeno diante de um CSR denso. Por exemplo,
`G=12, N=16000` requer cerca de 0,92 MiB para os dois vetores.

Se `G*N` não couber no orçamento, processe faixas de configurações. As
contagens e `core_limit` são calculadas uma única vez; para cada faixa, repita
as passagens B e C e copie os resultados antes de reutilizar o estado:

```text
Passagem A uma vez
para cada faixa de configurações:
    Passagem B completa
    flatten
    Passagem C completa
    D2H dos resultados
```

Essa queda controlada preserva memória `O(B*N)`, mas recalcula distâncias.
Ela deve ser registrada em metadata, pois muda materialmente o custo. Não se
deve trocar parents inteiros entre host e device a cada tile: isso custa
`O(numero_de_tiles * G * N)` em tráfego e tende a ser pior.

Com `configuration_batch_size=0`, o planejador reserva primeiro o tile
desejado (`min(N,1024)` ou o `batch_rows` explícito) e escolhe o maior lote de
configurações que cabe no saldo. Assim, o caso normal mantém todas as
configurações residentes e executa somente três meias matrizes, sem cair em
um `tile=1` apenas para aumentar `B`. O tile automático só é reduzido quando
nem uma configuração cabe ao lado do tamanho desejado; um `batch_rows`
explícito que não caiba falha de forma controlada. Um lote menor ocorre apenas
quando a memória exige ou quando o usuário o força; nesse caso, a passagem A
continua única, enquanto B e C são repetidas para cada lote.

## Memória e complexidade

Sem contar a entrada:

```text
fixo =
    4*E + 4*M
  + 4*E*N                         counts/hist
  + width(core_limit)*E*N

estado =
    B*N*(4 parent/label + 1 core_mask)

tile =
    workspace do produtor
  + capacidade_temporária * bytes_por_par

pico = O(E*N + B*N + tile), sem termo O(N^2)
```

Com todas as configurações residentes, as distâncias são avaliadas em três
meias matrizes:

```text
3 * N*(N-1)/2 pares. O CSR genérico multi-eps continua próximo de 2*N*N;
o CSR eps-fixo/direct usa N*(N-1) sem bitset ou N*(N-1)/2 com bitset
```

No pior caso há até `G` testes/uniões por par, mas cada aresta core-core não é
mais visitada nos dois sentidos. Com `K` faixas de configurações, o número de
meias matrizes passa a `1 + 2*K`.

`WorkspaceInfo::graph_bytes` é zero no modo streaming. `nnz` é derivado das
contagens apenas para telemetria, exclui os self-neighbors e usa a mesma
definição de arestas dirigidas fora da diagonal do CSR; não participa da
alocação.
Os metadados existentes registram:

```text
graph_backend_requested
graph_backend_resolved
estimated_graph_density
estimated_nnz
distance_tile_rows
distance_tile_columns
distance_workspace_bytes
configuration_batch_size
```

## Estado da implementação

- `GraphBackend` expõe `auto`, `csr`, `packed` e `streaming` na API, CLI,
  runner e scripts Slurm;
- `auto` usa uma amostra estratificada de até 512 pontos e o orçamento de
  memória para escolher CSR esparso, triângulo packed ou streaming; uma
  escolha explícita é sempre respeitada;
- `direct`, `tiled` e `cublas` produzem tiles retangulares com a mesma
  semântica inclusiva;
- as passagens A/B/C, batching por configuração, remapeamento da ordem pública,
  compactação opcional e timings estão integrados;
- o autotuner mede os três produtores em regiões representativas, usa cinco
  amostras por candidato, mediana, histerese de 5% e cache auditável;
- os modelos CPU cobrem CSR, packed e streaming; a suíte GPU inclui comparação
  forçada dos três backends nos quatro modos.

Ainda falta executar a revisão atual no A100 da UFV para compilar com
CUDA 12.6, rodar toda a suíte sem skips e calibrar desempenho por densidade,
dimensão, `N`, `E*M` e tamanho de tile. Essa calibração pode mudar tamanhos de
tile, a política do produtor de distância e os thresholds do seletor
`graph_backend=auto` entre CSR, packed e streaming.

## Cobertura exigida

- `N=1`, `eps=0`, pontos duplicados e thresholds repetidos;
- tails de `N`, dimensão e tile;
- cadeia core que cruza vários tiles;
- cluster conectado somente por aresta entre dois tiles;
- borda alcançável por duas componentes sem uni-las;
- menor raiz adjacente diferente do menor índice de vizinho direto;
- todas as vizinhanças densas, sem erro por `INT_MAX nnz`;
- `E > 255` e `M > 255`;
- invariância em relação ao tamanho e à ordem dos tiles;
- comparação com CSR, scikit-learn e cuML;
- execução forçada com várias faixas de configurações.

O oráculo CPU cobre enumeração triangular, componentes entre tiles e escolha da
menor raiz final para borders. Os testes GPU cobrem CSR/packed/streaming nos
quatro modos, tails e produtores de distância; a execução A100/cuML da revisão
atual continua sendo o critério de aceitação pendente.

## Limitações e pontos de calibração

- colisões residuais de atomics no histograma streaming podem reduzir o ganho
  de simetria; incrementos iguais dentro do warp já são agregados, e packed
  usa histograma por linha em memória compartilhada no caso comum;
- os thresholds de densidade e memória de `graph_backend=auto` ainda precisam
  ser calibrados na A100;
- uma grade triangular de GEMMs muito pequenos pode subutilizar cuBLAS;
  tiles devem ser calibrados separadamente por backend;
- no streaming, processar configurações em várias faixas aumenta o número de
  cálculos de distância; packed evita essa recomputação ao persistir os níveis;
- `atomicMin` de borda só pode usar parents já achatados e imutáveis;
- sobrepor produtor e consumidor em streams diferentes exige eventos antes
  de reutilizar buffers; a primeira versão deve usar um único stream;
- diferenças de arredondamento próximas de `eps` entre `direct`, `tiled` e
  cuBLAS são tratadas pelo refinamento direto do produtor cuBLAS, mas ainda
  precisam ser exercitadas no toolkit/driver do cluster.
