# Fonte e dicionário

O Office of Defects Investigation (ODI) da National Highway Traffic Safety Administration (NHTSA) disponibiliza o recorte por data de recebimento. O comando `triagem obter-dados` baixa o ZIP oficial por HTTPS. O [manifesto](fonte.json) registra URL, data UTC, tamanho, SHA-256 e nome do arquivo interno. O catálogo federal marca o acesso como público e não informa uma licença específica para o conjunto. A licença MIT do projeto cobre o código autoral. Os dados originais e relatos tratados permanecem locais. [Portal da NHTSA](https://www.nhtsa.gov/nhtsa-datasets-and-apis#complaints) · [Catálogo federal](https://catalog.data.gov/dataset/nhtsas-office-of-defects-investigation-odi-complaints)

| Campo | Posição | Significado e uso |
| --- | ---: | --- |
| `CMPLID` | 1 | Sequência interna da linha, sujeita a atualização. Identifica a estrutura de origem. |
| `ODINO` | 2 | Referência da reclamação, repetível entre componentes. Chave de agrupamento local. |
| `COMPDESC` | 12 | Descrição do componente registrado. Forma o rótulo após normalização. |
| `LDATE` | 17 | Data de recebimento no formato AAAAMMDD. Define o período. |
| `CDESCR` | 20 | Descrição da reclamação. Fornece o texto de entrada. |
| `PROD_TYPE` | 46 | Tipo de produto. O estudo mantém `V` para veículos. |

As posições começam em 1. A cópia auditada tem 51 campos separados por tabulações, em UTF-8 e sem cabeçalho. O esquema aceita também a versão documentada de 49 campos, com as mesmas posições para as variáveis usadas. [Dicionário oficial](https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt)

## Auditoria

O relatório atribui um resultado a cada linha e a cada reclamação. O primeiro motivo aplicável determina a exclusão da reclamação, na ordem data inválida, datas conflitantes, data fora do período, múltiplos componentes, componente ausente, componente genérico, descrição ausente e descrições conflitantes. Uma tabela adicional conta todos os motivos aplicáveis. Quando as datas válidas do grupo indicam anos diferentes ou não permitem atribuir um ano, o grupo fica em `indeterminado`.

A auditoria agrupa as linhas de veículos antes de escolher categorias. Cada grupo pode conter repetições. O agrupamento compara componentes em maiúsculas com espaços normalizados e descrições com normalização Unicode, espaços e caixa. Uma descrição utilizável pode preencher linhas sem descrição no mesmo grupo. `UNKNOWN OR OTHER` e variantes genéricas são inelegíveis. Dois componentes preenchidos e distintos tornam o grupo inelegível, mesmo quando apenas um deles é candidato. O arquivo local de linhas malformadas traz somente números de linhas, motivos e contagens de campos.
