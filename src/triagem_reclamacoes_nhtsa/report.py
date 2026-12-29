"""Gera o relatório estático e a figura de comparação a partir do pacote validado."""

from html import escape
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

from .classical import BASELINE, LLM, METHODS, TFIDF
from .metrics import INVALID
from .storage import write_json

NAMES = {BASELINE: "Classe majoritária", TFIDF: "TF-IDF + regressão logística", LLM: "LLM local"}
COLORS = {BASELINE: "#8192a6", TFIDF: "#3b6088", LLM: "#00695c"}

STYLE = """
:root { font: 16px/1.6 system-ui, sans-serif; color: #182b3c; background: #f4f7fa;
        --muted: #456075; --line: #dbe5ed; --accent: #00695c; }
* { box-sizing: border-box; }
body { max-width: 72rem; margin: auto; padding: 0 clamp(1rem, 4vw, 3.5rem) 2.5rem; }
header { padding: clamp(2.5rem, 7vw, 6rem) 0 2rem; max-width: 58rem; }
h1, h2, h3 { line-height: 1.17; letter-spacing: -.025em; }
h1 { font-size: clamp(2.2rem, 6vw, 4.2rem); margin: .3rem 0 1rem; }
h2 { font-size: clamp(1.45rem, 3vw, 2rem); margin: 0 0 1rem; }
h3 { font-size: 1.16rem; margin: 1.5rem 0 .7rem; }
p { margin: .6rem 0 1rem; }
header p, figcaption, footer { color: var(--muted); }
small { color: var(--accent); font-weight: 700; }
nav { display: flex; flex-wrap: wrap; gap: .5rem 1.4rem; padding: .65rem 0 1rem; }
a { color: #005f68; text-underline-offset: .2em; }
a:focus-visible { outline: 2px solid #005f68; outline-offset: 3px; }
section { background: white; border: 1px solid var(--line); border-radius: .75rem;
          margin: 0 0 1rem; padding: clamp(1rem, 4vw, 2.25rem); }
figure { margin: 1rem 0; }
img { display: block; width: 100%; max-width: 49rem; height: auto; }
figcaption { font-size: .9rem; }
.table-scroll { overflow-x: auto; margin: .5rem 0 1rem; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: .48rem .68rem; border-bottom: 1px solid var(--line); text-align: right; }
th:first-child { text-align: left; }
thead th { background: #edf3f7; }
.diagonal { background: #def0eb; font-weight: 700; }
footer { margin: 2rem .1rem 0; font-size: .92rem; }
"""


def decimal(value: float, places: int = 3) -> str:
    return f"{value:.{places}f}".replace(".", ",")


def integer(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def plot_f1(path: Path, report: dict) -> None:
    matplotlib.use("Agg")
    chart = Figure(figsize=(8.4, 3.12), dpi=165, layout="constrained")
    axes = chart.subplots()
    for index, method in enumerate(METHODS):
        score = report[method]["f1_macro"]
        axes.barh(index, score, color=COLORS[method], height=0.48)
        axes.text(score + .018, index, decimal(score, 4), va="center", color="#182b3c", weight="bold")
    axes.set_yticks(list(range(len(METHODS))), [NAMES[method] for method in METHODS])
    axes.tick_params(axis="y", length=0, pad=9, labelsize=9)
    axes.tick_params(axis="x", colors="#456075")
    axes.set_xlim(0, 1.06)
    axes.set_ylim(2.64, -.64)
    axes.xaxis.set_major_locator(MultipleLocator(.2))
    axes.xaxis.set_major_formatter(lambda value, _: decimal(value, 1))
    axes.set_xlabel("F1 macro", color="#456075")
    axes.grid(axis="x", alpha=.3)
    axes.set_axisbelow(True)
    for spine in axes.spines.values():
        spine.set_visible(False)
    chart.savefig(path, facecolor="white")


def points(value: float) -> str:
    return decimal(100 * value, 2).replace("-", "−")


def table(headers: list[str], rows: list[list], *, highlight_diagonal: bool = False) -> str:
    cells = []
    for index, (label, *values) in enumerate(rows):
        body = [f'<th scope="row">{escape(str(label))}</th>']
        for column, value in enumerate(values):
            attribute = ' class="diagonal"' if highlight_diagonal and index == column else ""
            body.append(f"<td{attribute}>{escape(str(value))}</td>")
        cells.append("<tr>" + "".join(body) + "</tr>")
    heading = "".join(f'<th scope="col">{escape(text)}</th>' for text in headers)
    return (
        '<div class="table-scroll" tabindex="0" role="region" aria-label="Tabela de resultados">'
        f"<table><thead><tr>{heading}</tr></thead><tbody>{''.join(cells)}</tbody></table></div>"
    )


def most_common_error(report: dict) -> str:
    errors = [
        (count, label, predicted)
        for label, row in report["confusao"].items()
        for predicted, count in row.items()
        if predicted != label and count
    ]
    if not errors:
        return "Não houve erros na amostra."
    maximum = max(count for count, _, _ in errors)
    pairs = [f"{label} → {predicted}" for count, label, predicted in sorted(errors) if count == maximum]
    return f"Erros mais frequentes ({maximum} em cada par). " + ", ".join(pairs) + "."


def build(output: Path, source: dict, classical: dict, pilot: dict, manifest: dict, report: dict,
          comparison: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    plot_f1(output / "f1-macro.png", report)
    write_json(output / "metricas.json", report)
    write_json(output / "comparacao.json", comparison)

    labels = manifest["categorias"]
    sample_size = len(manifest["casos"])
    total_test = sum(manifest["suporte_elegivel"].values())
    ordered = sorted(METHODS, key=lambda name: -report[name]["f1_macro"])
    winner, runner_up = ordered[:2]
    difference = 100 * (report[winner]["f1_macro"] - report[runner_up]["f1_macro"])
    unit = "pontos percentuais" if difference >= 2 else "ponto percentual"
    result_table = table(
        ["Método", "F1 macro", "Cobertura", "Ajuste (s)", "Inferência (s)"],
        [[NAMES[method], decimal(report[method]["f1_macro"], 4),
          f'{decimal(100 * report[method]["cobertura"], 1)}%',
          decimal(report[method]["operacao"]["ajuste_s"]) if method != LLM else "—",
          decimal(report[method]["operacao"]["inferencia_s"], 6 if method == BASELINE else 3)]
         for method in METHODS],
    )
    macro = comparison["f1_macro"]["diferenca"]
    low, high = macro["intervalo"]
    if low > 0:
        reading = "O intervalo fica acima de zero e indica vantagem do TF-IDF neste recorte."
    elif high < 0:
        reading = "O intervalo fica abaixo de zero e indica vantagem do LLM neste recorte."
    else:
        reading = "O intervalo inclui zero e não permite separar os dois métodos."
    gap_table = table(
        ["F1", "TF-IDF − LLM (p.p.)", "Intervalo de 95% (p.p.)"],
        [[name, points(value), f"{points(limits[0])} a {points(limits[1])}"]
         for name, value, limits in [
             ("Macro", macro["valor"], macro["intervalo"]),
             *((label, item["diferenca"], item["intervalo"])
               for label, item in comparison["f1_por_categoria"].items()),
         ]],
    )
    hits = comparison["acertos"]
    details = []
    for method in METHODS:
        values = report[method]
        class_rows = [
            [label, *(decimal(row[key]) for key in ("precisao", "revocacao", "f1")), row["suporte"]]
            for label, row in values["por_categoria"].items()
        ]
        confusion_rows = [[label, *values["confusao"][label].values()] for label in labels]
        unsupported = values["sem_suporte"]
        support_note = (
            "<p>Categorias sem suporte, excluídas do F1 macro: "
            + escape(", ".join(unsupported)) + ".</p>" if unsupported else ""
        )
        details.append(
            f"<h3>{NAMES[method]}</h3>{support_note}"
            f"<p>{escape(most_common_error(values))}</p>"
            + table(["Categoria", "Precisão", "Revocação", "F1", "Suporte"], class_rows)
            + table(["Registrada ↓ / prevista →", *labels, INVALID], confusion_rows, highlight_diagonal=True)
        )
    pilot_rows = [
        [model, decimal(item["metricas"]["f1_macro"], 4),
         f'{decimal(100 * item["metricas"]["cobertura"], 1)}%',
         decimal(item["operacao"]["mediana_s"]), decimal(item["operacao"]["p90_s"])]
        for model, item in pilot["modelos"].items()
    ]
    pilot_table = table(["Modelo", "F1 macro", "Cobertura", "Mediana (s)", "p90 (s)"], pilot_rows)
    model = escape(manifest["modelo"])
    operational = report[LLM]["operacao"]
    failure_summary = ", ".join(f"{name} ({count})" for name, count in operational["falhas"].items()) or "nenhuma"
    budget = manifest["orcamento"]
    weight = "balanceada" if classical["peso_escolhido"] else "sem pesos por classe"
    winner_name = f"LLM {model}" if winner == LLM else NAMES[winner]
    max_gap_label = max(
        labels,
        key=lambda label: abs(report[LLM]["por_categoria"][label]["f1"] - report[TFIDF]["por_categoria"][label]["f1"]),
    )
    max_gap_llm = report[LLM]["por_categoria"][max_gap_label]["f1"]
    max_gap_tfidf = report[TFIDF]["por_categoria"][max_gap_label]["f1"]
    html = f"""<!doctype html>
<html lang="pt-BR"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Triagem de reclamações automotivas da NHTSA</title>
<style>{STYLE}</style></head><body>
<header>
<small>NHTSA · Teste temporal de 2024</small>
<h1>Triagem de reclamações automotivas</h1>
<p>Qual abordagem identifica melhor o componente registrado a partir da descrição da reclamação?</p>
<nav aria-label="Seções do relatório">
<a href="#comparacao">Comparação</a><a href="#categorias">Desempenho por categoria</a>
<a href="#piloto">Piloto e custos</a><a href="#metodo">Método e limites</a>
</nav>
</header>
<main>
<section id="comparacao">
<h2>Comparação em {integer(sample_size)} relatos</h2>
<p><strong>{winner_name}</strong> obteve o maior F1 macro para concordância com o componente registrado.
A diferença para {NAMES[runner_up]} foi de {decimal(difference, 2)} {unit} nesta amostra.</p>
<figure><img src="f1-macro.png" alt="Gráfico de barras. Os valores de F1 macro estão na tabela a seguir.">
<figcaption>F1 macro sobre as categorias com suporte, usando os mesmos relatos nos três métodos.</figcaption></figure>
{result_table}
<h3>Incerteza da diferença</h3>
<p>{reading} O cálculo usa {integer(comparison["reamostras"])} reamostras pareadas dos relatos,
sorteadas dentro de cada categoria.</p>
{gap_table}
<p>Os dois métodos acertaram {integer(hits["ambos"])} relatos em comum. Só o TF-IDF acertou
{integer(hits["somente_tfidf"])}, só o LLM acertou {integer(hits["somente_llm"])} e nenhum acertou
{integer(hits["nenhum"])}. O intervalo descreve a variação da amostra de teste. Ele não cobre mudanças
de prompt, de exemplos ou de modelo. Os intervalos por categoria não têm correção para comparações múltiplas.</p>
</section>
<section id="categorias">
<h2>Desempenho por categoria</h2>
<p>A maior diferença de F1 entre os dois classificadores de texto ocorreu em
<strong>{escape(max_gap_label)}</strong>. O LLM obteve {decimal(max_gap_llm)} e o TF-IDF obteve
{decimal(max_gap_tfidf)}. As matrizes mostram contagens por categoria registrada e prevista.</p>
{''.join(details)}
</section>
<section id="piloto">
<h2>Piloto e custos</h2>
<p>Os modelos do Ollama receberam os mesmos {len(pilot["casos"])} relatos de 2023 e um exemplo
de treino por categoria. O maior F1 macro selecionou <strong>{model}</strong>.
A latência p90 de {decimal(budget["p90_piloto_s"])} s, com orçamento de 30 minutos e margem de 20%,
definiu o teste de {integer(budget["tamanho"])} relatos.</p>
{pilot_table}
<p>No teste, o LLM levou {decimal(operational["inferencia_s"], 2)} s em chamadas sequenciais,
com mediana de {decimal(operational["mediana_s"])} s e p90 de {decimal(operational["p90_s"])} s.
O Ollama reportou {integer(operational["tokens_entrada"])} tokens de entrada e
{integer(operational["tokens_saida"])} tokens de saída. Falhas registradas: {escape(failure_summary)}.</p>
<p>Os tempos clássicos medem previsão em lote, separada do ajuste. O tempo do LLM inclui requisição,
processamento e eventuais carregamentos. Os tokens de entrada incluem exemplos e instruções.
A execução foi local, sem cobrança por requisição. O consumo de energia ficou sem medição.</p>
</section>
<section id="metodo">
<h2>Método e limites</h2>
<p>Treino inicial de 2020 a 2022, validação em 2023 e teste em 2024, pela data de recebimento.
A regressão {weight} foi escolhida em 2023. Os dois métodos clássicos foram reajustados
com 2020–2023. A seleção estratificada tem semente 42 e cobre {integer(sample_size)} dos
{integer(total_test)} relatos elegíveis de 2024 nas categorias avaliadas.</p>
<p>Os relatos são espontâneos, e o rótulo mede o componente registrado na base.
A escolha de cinco categorias frequentes e de reclamações com um único componente limita a
generalização. A presença de termos diagnósticos nas descrições pode favorecer o reconhecimento
lexical. O pré-treino público dos LLMs tem cobertura desconhecida para esta base.
O recorte exclui relatos duplicados em períodos posteriores após o mascaramento,
mas ainda pode conter quase duplicatas.</p>
<p>Cópia da NHTSA obtida em {escape(source["obtido_em_utc"][:10])}.
<a href="https://www.nhtsa.gov/nhtsa-datasets-and-apis#complaints">Dados da NHTSA</a> ·
<a href="https://github.com/leandromario/triagem-reclamacoes-nhtsa">Código e previsões</a></p>
</section>
</main>
<footer>Leandro Mario · Projeto integrador · <a href="metricas.json">Métricas em JSON</a></footer>
</body></html>
"""
    (output / "index.html").write_text(html, encoding="utf-8")
