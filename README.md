# SSCAD 2026

Implementação CUDA independente de DBSCAN multiparâmetro, com reutilização do
grafo de vizinhança entre vários valores de `eps` e `minPts`, backends de
distância `direct`/`tiled` e validação contra cuML.

O projeto executável, os testes e a documentação do cluster estão em
[`cluster_ufv/cuml_based`](cluster_ufv/cuml_based/README.md).

No cluster GPU da UFV, depois de sincronizar o diretório e preparar a `.venv`,
todo o fluxo é submetido com um único script:

```bash
cd ~/cluster_ufv/cuml_based
sbatch scripts/submit_full_benchmark.sbatch
```

Esse job faz build, smoke, pytest contra cuML, distribui os shards pelas quatro
GPUs alocadas, retoma checkpoints compatíveis e agrega os CSVs.
