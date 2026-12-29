# Protocolo de avaliação

## Divisão e texto

A data de recebimento (`LDATE`) separa treino (2020–2022), validação (2023) e teste (2024). O agrupamento da auditoria garante um caso por `ODINO`. A descrição preparada combina normalização Unicode e de espaços com regras para mascarar URLs, e-mails, VINs detectáveis, telefones e números explicitamente identificados como referências de reclamação. A mesma descrição preparada alimenta os dois classificadores de texto. Os IDs públicos derivam de uma chave aleatória privada e ficam estáveis enquanto essa chave for preservada.

A comparação de texto ignora diferenças de caixa. Para uma descrição presente em mais de um período, o procedimento conserva o período da ocorrência mais antiga e remove todas as ocorrências posteriores nos outros períodos. Repetições dentro do mesmo período permanecem. A verificação confirma separação por `ODINO` e descrição depois do tratamento.

A auditoria propõe as cinco categorias específicas mais frequentes no treino e verifica o suporte na validação. A seleção repete a regra depois de remover duplicatas entre períodos. Cada candidata precisa de 100 casos de treino e 10 de validação. As contagens de 2024 descrevem o recorte e alimentam somente a amostragem final.

## Métodos clássicos

O baseline aprende a classe majoritária do conjunto usado no ajuste. A regressão usa unigramas e bigramas de palavras, frequência sublinear, frequência documental mínima de 2, máximo de 80 mil atributos e otimizador L-BFGS com 500 iterações. O `Pipeline` ajusta o TF-IDF junto com o classificador. A única comparação de configuração usa pesos uniformes ou `balanced` e maximiza o F1 macro de 2023. O desempate favorece pesos uniformes. Os dois métodos clássicos são reajustados com 2020–2023 antes da avaliação final.

## Seleção dos relatos

O tamanho do teste é a quantidade de relatos que cabe em 30 minutos de inferência sequencial, com margem de 20%, pela latência p90 do modelo escolhido no piloto. O p90 de 0,216 s resulta em 6.676 relatos.

A primeira avaliação aplicava também um teto fixo de 300 relatos. O teto foi removido depois que esse resultado já era conhecido, para reduzir a incerteza da comparação. Modelo, prompt, exemplos, categorias, semente e configuração da regressão permaneceram os mesmos. A nova amostra contém 125 dos 300 relatos anteriores. O pacote da primeira avaliação está no commit `5251c16`.

As amostras usam semente 42. O algoritmo atribui o mínimo por categoria até o limite de casos disponíveis. A cada vaga restante, escolhe a categoria com o maior déficit em relação à sua cota proporcional, com desempate pelo nome. Sorteia sem reposição dentro de cada categoria e embaralha a ordem final. A seleção usa uma ordem inicial por `ODINO` para ser independente da chave usada nos IDs opacos.

## Incerteza da comparação

O intervalo de 95% da diferença de F1 macro entre TF-IDF e LLM usa bootstrap percentil com 10.000 reamostras e semente 42. O sorteio é pareado, com os mesmos relatos para os dois métodos, e ocorre com reposição dentro de cada categoria registrada, o que mantém o suporte do teste. Previsões inválidas contam como erro. Os intervalos por categoria são descritivos e não têm correção para comparações múltiplas.

O cálculo trata como fixos o ajuste da regressão, o prompt, os exemplos e o modelo. Ele foi acrescentado depois da ampliação do teste. O comando `triagem validar-pacote` refaz o cálculo e falha se o arquivo versionado divergir.
