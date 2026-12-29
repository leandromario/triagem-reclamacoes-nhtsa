# Triagem de reclamações automotivas da NHTSA

Projeto integrador que compara classe majoritária, TF-IDF com regressão logística e um modelo de linguagem local para classificar reclamações automotivas. A avaliação usa uma divisão temporal e previsões verificáveis sobre os mesmos relatos.

## Pergunta e resultados

**Qual abordagem identifica melhor o componente registrado a partir da descrição da reclamação?** Em 6.676 relatos de 2024, o TF-IDF com regressão logística obteve o maior F1 macro (0,9221), seguido pelo `qwen3:4b-instruct` (0,8932) e pela classe majoritária (0,1004). A diferença entre os classificadores de texto foi de 2,90 pontos percentuais, com intervalo de 95% de 2,20 a 3,58. O TF-IDF aprendeu com 75.945 relatos rotulados, e o LLM recebeu cinco exemplos no prompt. O LLM retornou uma categoria válida em todos os casos.

![F1 macro de 0,1004 para a classe majoritária, 0,9221 para TF-IDF e 0,8932 para Qwen3](docs/f1-macro.png)

A maior diferença de F1 ocorreu em `POWER TRAIN` (0,891 para a regressão e 0,839 para o LLM). O LLM atribuiu a essa categoria 246 relatos registrados como `ENGINE`, frente a 99 da regressão. Em `ELECTRICAL SYSTEM`, a regressão teve revocação de 0,863, e o LLM, de 0,776. Em `AIR BAGS`, os dois ficaram próximos, com F1 de 0,945 e 0,950, e o intervalo da diferença inclui zero. [Métricas por classe](resultados/metricas.json) · [Intervalos](resultados/comparacao.json)

Uma primeira avaliação, com 300 relatos, havia dado vantagem de 0,34 ponto percentual ao LLM. A ordem se inverteu na amostra ampliada. [Protocolo](docs/protocolo.md#seleção-dos-relatos)

## Relatório publicado

[Relatório no GitHub Pages](https://leandromario.github.io/triagem-reclamacoes-nhtsa/)

[![Relatório e GitHub Pages](https://github.com/leandromario/triagem-reclamacoes-nhtsa/actions/workflows/relatorio.yml/badge.svg)](https://github.com/leandromario/triagem-reclamacoes-nhtsa/actions/workflows/relatorio.yml)

## Dados

O estudo usa o arquivo oficial de reclamações recebidas de 2020 a 2024 do Office of Defects Investigation (ODI) da NHTSA. A cópia de **29 de dezembro de 2026 (UTC)** contém 418.890 linhas. Após o agrupamento por reclamação e os filtros de qualidade, 181.940 reclamações ficaram elegíveis para a etapa temporal. O acesso é público segundo o catálogo federal, cuja ficha não especifica uma licença própria para o conjunto. A licença MIT abrange o código autoral. [Downloads oficiais](https://www.nhtsa.gov/nhtsa-datasets-and-apis#complaints) · [Catálogo federal](https://catalog.data.gov/dataset/nhtsas-office-of-defects-investigation-odi-complaints) · [Manifesto da fonte](data/fonte.json) · [Auditoria](data/auditoria.json) · [Licença do código](LICENSE)

| Variável | Uso |
| --- | --- |
| `CMPLID` | Sequência interna da linha no leiaute da fonte. |
| `ODINO` | Referência da reclamação usada para agrupar linhas do mesmo caso. |
| `PROD_TYPE` | Tipo de produto usado para reter veículos (`V`). |
| `LDATE` | Data de recebimento usada para definir o período. |
| `COMPDESC` | Componente registrado, usado como rótulo de referência. |
| `CDESCR` | Descrição da reclamação, usada como entrada de texto. |

O dicionário detalha as posições e os filtros. O pacote público contém IDs opacos, categorias, previsões e medidas operacionais. As descrições, a chave dos IDs e sua correspondência com `ODINO` ficam no diretório local. [Dicionário e coleta](data/README.md)

## Metodologia

- O agrupamento considera todos os componentes registrados na reclamação antes da seleção de categorias. O protocolo removeu 711 ocorrências posteriores de descrições repetidas entre períodos após normalização e mascaramento.
- O treino inicial usa 2020–2022. Na validação de 2023, a regressão sem pesos por classe obteve F1 macro de 0,9174 e superou a configuração com pesos balanceados (0,9173). O baseline e a regressão foram reajustados com 2020–2023. [Protocolo](docs/protocolo.md) · [Validação clássica](resultados/classicos.json)
- O piloto usou 50 casos comuns de 2023, um exemplo de treino por categoria e esquema JSON restrito. O `qwen3:4b-instruct` marcou 0,9086 de F1 macro contra 0,7569 do `qwen2.5:3b`. O p90 de 0,216 s e o orçamento de 30 minutos com 20% de margem definiram o teste de 6.676 relatos. [Piloto](resultados/piloto.json)
- O sorteio estratificado de 2024 usou semente 42. O manifesto foi congelado antes das previsões. A avaliação inclui precisão, revocação, F1 e suporte por categoria, além de cobertura e uma coluna para previsões inválidas na matriz de confusão. [Manifesto de teste](resultados/teste.json) · [Previsões](resultados/previsoes.json)
- O intervalo da diferença vem de um bootstrap pareado com 10.000 reamostras, sorteadas dentro de cada categoria com semente 42. Cada reamostra usa os mesmos relatos para os dois métodos. [Protocolo](docs/protocolo.md#incerteza-da-comparação)
- No teste, o TF-IDF levou 16,39 s para ajuste e 0,47 s para prever em lote. O LLM somou 1.202,59 s (cerca de 20 minutos) em requisições sequenciais, com 4.801.874 tokens de entrada e 55.274 de saída segundo o Ollama. A medição foi feita em Linux x86_64 com uma NVIDIA GeForce RTX 4050 Laptop de 6 GB e Ollama 0.33.3. As chamadas locais não têm tarifa por requisição. O projeto não mediu consumo energético.

## Reprodução

O ambiente usa Python 3.11.11, `uv` 0.13.8 e dependências em `uv.lock`.

```bash
git clone https://github.com/leandromario/triagem-reclamacoes-nhtsa.git
cd triagem-reclamacoes-nhtsa
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked triagem validar-pacote
uv run --locked triagem gerar-relatorio
```

Abra `_site/index.html`. Esses comandos recalculam as métricas e geram HTML e PNG a partir das previsões publicadas. O Actions executa as mesmas verificações em `pull_request` e `push` para `main` e publica o relatório após o build de `main`. [Workflow](.github/workflows/relatorio.yml) · [Checkpoints](CHECKPOINTS.md)

Para refazer a coleta e a inferência, inicie o Ollama local e disponibilize as duas versões descritas no piloto. Os comandos abaixo usam a configuração padrão de `.env.example` e um diretório de saída local para preservar a avaliação versionada.

```bash
ollama pull qwen3:4b-instruct
ollama pull qwen2.5:3b
uv run --locked triagem obter-dados
uv run --locked triagem auditar-dados
uv run --locked triagem validar-classicos
uv run --locked triagem pilotar-llm
uv run --locked triagem avaliar --saida local/reproducao
uv run --locked triagem gerar-relatorio --pacote local/reproducao --saida local/site-reproducao
```

Se a NHTSA atualizar o ZIP, use `triagem obter-dados --arquivo /caminho/arquivo.zip` com uma cópia preservada cujo SHA-256 corresponda ao manifesto. `--nova-versao` abre outro recorte local. A publicação de uma nova cópia requer refazer a auditoria, o piloto, o sorteio e a avaliação e atualizar o manifesto público. Para gerar os mesmos IDs opacos, preserve o arquivo privado `local/<sha256>/chave-ids`. Sem essa chave, os IDs mudam, mas a seleção tem a mesma ordem e os mesmos relatos quando a fonte e o tamanho da amostra coincidem. Versão do modelo, hardware e latência podem alterar o piloto e o tamanho que cabe no orçamento. [API do Ollama](https://docs.ollama.com/api/chat)

## Limitações e próximos passos

Os relatos são espontâneos e os rótulos podem conter ambiguidades. A análise mede concordância com a categoria registrada e não estima taxas de defeito nem confirma diagnósticos. O resultado se restringe a reclamações com um componente e às cinco categorias frequentes. O mascaramento por padrões não garante a remoção de todos os identificadores. A cobertura dos dados de pré-treino dos modelos é desconhecida.

O intervalo da diferença descreve a variação da amostra de teste e não cobre mudanças de prompt, de exemplos ou de modelo. O tamanho do teste foi ampliado depois de conhecido o resultado da primeira avaliação. Os próximos passos são medir a sensibilidade do LLM à escolha dos exemplos e revisar manualmente discordâncias entre componentes próximos, como `ENGINE` e `POWER TRAIN`, usando os relatos mantidos localmente.

## Autoria e contato

Leandro Mario. [Perfil no GitHub](https://github.com/leandromario)

**Uso de IA.** Assistentes de IA apoiaram a implementação, os testes, a análise, a redação e a automação da publicação. Os resultados foram calculados a partir da base oficial e das respostas dos dois modelos locais. A comparação clássica e as métricas usam scikit-learn. As figuras usam Matplotlib. [scikit-learn](https://scikit-learn.org/stable/) · [Matplotlib](https://matplotlib.org/) · [Ollama](https://ollama.com/)
