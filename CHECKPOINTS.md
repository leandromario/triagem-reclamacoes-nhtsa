# Checkpoints

| Checkpoint | Evidência |
| --- | --- |
| C01 · Coleta e auditoria | Commit `b5d100a`. [Fonte](data/fonte.json) e [auditoria](data/auditoria.json). |
| C02 · Avaliação temporal | Commit `15c26e5`. [Protocolo](docs/protocolo.md) e [métricas de validação](resultados/classicos.json). |
| C03 · Piloto e teste final | Commit `5251c16`. [Piloto](resultados/piloto.json), [manifesto](resultados/teste.json) e [avaliação](resultados/metricas.json). |
| C04 · Automação e publicação | [Commit `61be9cd`](https://github.com/leandromario/triagem-reclamacoes-nhtsa/commit/61be9cd8ed60427591839e6e67d8e5efa0ed8e13), [execução bem-sucedida](https://github.com/leandromario/triagem-reclamacoes-nhtsa/actions/runs/52594673246), [workflow](https://github.com/leandromario/triagem-reclamacoes-nhtsa/actions/workflows/relatorio.yml) e [página pública](https://leandromario.github.io/triagem-reclamacoes-nhtsa/). |

## Aceite em 29 de dezembro de 2026

- O repositório é público. O GitHub Actions concluiu os jobs de build e publicação no commit registrado acima.
- O HTML, o PNG e o JSON de métricas responderam publicamente. O JSON corresponde ao pacote versionado.
- Em um clone limpo com Python 3.11.11, `uv sync --locked` instalou o ambiente, as sete verificações passaram e o gráfico foi regenerado. A execução completa com o ZIP identificado e a chave local reproduziu os 300 IDs, as 900 previsões e os três valores de F1 macro. Os tempos de inferência variaram entre as execuções.
