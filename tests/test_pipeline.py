import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

from triagem_reclamacoes_nhtsa.audit import POSITIONS, audit
from triagem_reclamacoes_nhtsa.comparison import paired_comparison
from triagem_reclamacoes_nhtsa.evaluation import evaluation_budget
from triagem_reclamacoes_nhtsa.llm import classify_case, schema
from triagem_reclamacoes_nhtsa.metrics import INVALID, classification
from triagem_reclamacoes_nhtsa.protocol import mask, remove_cross_period_duplicates, stratified
from triagem_reclamacoes_nhtsa.source import ARCHIVE
from triagem_reclamacoes_nhtsa.storage import digest, read_json


class AuditTests(unittest.TestCase):
    def test_separate_group_exclusions_and_malformed_rows(self):
        def record(odi, component="ENGINE", receipt="20220202", text="Engine stopped."):
            values = [""] * 51
            fields = {
                "CMPLID": odi, "ODINO": odi, "LDATE": receipt, "PROD_TYPE": "V",
                "COMPDESC": component, "CDESCR": text,
            }
            for name, value in fields.items():
                values[POSITIONS[name]] = value
            return "\t".join(values)

        rows = [
            record("1"), record("1", " engine "), record("2"), record("2", "STEERING"),
            record("3"), record("3", receipt="20230202"), record("4", receipt="20220230"),
            record("5", text=""), record("6", component=""), record("7"),
            record("7", text="Engine misfires."), "broken\tprivate report",
        ]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / ARCHIVE
            with ZipFile(path, "w") as archive:
                archive.writestr("records.txt", "\n".join(rows))
            summary = audit(folder, {"sha256": digest(path), "arquivo_interno": "records.txt"})
            grouped = summary["reclamacoes_por_ano_e_resultado"]
            self.assertEqual(summary["totais"]["reclamacoes_elegiveis"], 1)
            self.assertEqual(summary["categorias_propostas"][0]["categoria"], "ENGINE")
            self.assertEqual(grouped["2022"], {
                "elegivel": 1, "componentes_multiplos": 1, "descricao_ausente": 1,
                "componente_ausente": 1, "descricoes_conflitantes": 1,
            })
            self.assertEqual(grouped["indeterminado"], {"datas_conflitantes": 1, "data_invalida": 1})
            self.assertEqual(summary["totais"]["linhas_recebidas"], len(rows))
            self.assertEqual(read_json(folder / "linhas-malformadas.json"), [
                {"linha": 12, "motivo": "numero_de_campos", "campos": 2},
            ])

    def test_missing_field_aborts(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder / ARCHIVE
            with ZipFile(path, "w") as archive:
                archive.writestr("records.txt", "CMPLID\tODINO\tCDESCR\n")
            with self.assertRaisesRegex(ValueError, "Campos obrigatórios ausentes"):
                audit(folder, {"sha256": digest(path), "arquivo_interno": "records.txt"})


class ProtocolTests(unittest.TestCase):
    def test_masked_duplicate_keeps_earliest_period(self):
        eligible = [
            {"odino": "5", "data": "2024-01-02", "categoria": "ENGINE",
             "descricao": "Stopped. Email second@example.org"},
            {"odino": "3", "data": "2021-01-02", "categoria": "ENGINE",
             "descricao": "Stopped. Email first@example.org"},
            {"odino": "4", "data": "2022-01-02", "categoria": "ENGINE",
             "descricao": "Stopped. Email third@example.org"},
        ]
        kept, excluded = remove_cross_period_duplicates(eligible)
        self.assertEqual([row["odino"] for row in kept], ["3", "4"])
        self.assertEqual(excluded["2024", "ENGINE"], 1)
        self.assertEqual(mask("VIN 1HGCM82633A004352, call (123) 456-7890."),
                         "VIN [vin], call [telefone].")

    def test_strata_are_stable_and_preserve_small_class(self):
        rows = [{"odino": str(index), "categoria": "A" if index < 27 else "B"} for index in range(30)]
        sample = stratified(rows, 15, minimum=10)
        self.assertEqual(sample, stratified(list(reversed(rows)), 15, minimum=10))
        self.assertEqual(sum(row["categoria"] == "B" for row in sample), 3)
        self.assertEqual(len({row["odino"] for row in sample}), 15)
        with self.assertRaisesRegex(ValueError, "mínimo"):
            stratified(rows, 12, minimum=10)

    def test_budget_follows_capacity_and_preserves_minimum_rule(self):
        budget = evaluation_budget(0.21, {"A": 2000, "B": 5})
        self.assertEqual(budget["tamanho"], 2005)
        self.assertEqual(evaluation_budget(0.21, {"A": 9000, "B": 5})["tamanho"], 6857)
        self.assertEqual(budget["minimo_total"], 15)
        self.assertEqual(budget["tempo_util_s"], 1440)
        self.assertLess(evaluation_budget(110, {"A": 2000, "B": 5})["tamanho"], 15)


class LlmAndMetricsTests(unittest.TestCase):
    def test_failures_and_valid_prediction(self):
        cases = [
            (TimeoutError(), None, "timeout"),
            ({"message": {"content": "not JSON"}}, None, "json_invalido"),
            ({"message": {"content": '{"category": "B"}'}}, None, "categoria_desconhecida"),
            ({"message": {"content": '{"category": "A"}'}, "eval_count": 7}, "A", None),
        ]
        for payload, label, failure in cases:
            with self.subTest(failure=failure):
                client = Mock()
                if isinstance(payload, Exception):
                    client.request.side_effect = payload
                else:
                    client.request.return_value = payload
                result = classify_case(client, "test", [], schema(["A"]), {"id": "a", "descricao": "sample"})
                self.assertEqual(result["previsao"], label)
                self.assertEqual(result["falha"], failure)
                sent = client.request.call_args.args[1]
                self.assertEqual(json.loads(sent["messages"][-1]["content"]), {"complaint": "sample"})

    def test_same_ids_and_invalid_predictions_count_as_errors(self):
        expected = [{"id": "a", "categoria": "A"}, {"id": "b", "categoria": "B"}]
        predictions = [{"id": "b", "previsao": None}, {"id": "a", "previsao": "A"}]
        report = classification(expected, predictions, ["A", "B", "C"])
        self.assertEqual(report["f1_macro"], 0.5)
        self.assertEqual(report["cobertura"], 0.5)
        self.assertEqual(report["confusao"]["B"][INVALID], 1)
        self.assertEqual(report["sem_suporte"], ["C"])
        with self.assertRaisesRegex(ValueError, "divergem"):
            classification(expected, predictions[:1], ["A", "B"])
        with self.assertRaisesRegex(ValueError, "repetidos"):
            classification(expected, [predictions[0], predictions[0]], ["A", "B"])

    def test_paired_interval_matches_metrics_and_separates_methods(self):
        labels = ["A", "B", "C"]
        cases = [{"id": str(index), "categoria": "AB"[index % 2]} for index in range(80)]
        right = [{"id": case["id"], "previsao": case["categoria"]} for case in cases]
        worse = [{**row, "previsao": None if index < 20 else row["previsao"]} for index, row in enumerate(right)]

        same = paired_comparison(cases, {"tfidf": {"previsoes": worse}, "llm": {"previsoes": worse[::-1]}}, labels, 200)
        self.assertEqual(same["f1_macro"]["diferenca"], {"valor": 0.0, "intervalo": [0.0, 0.0]})

        methods = {"tfidf": {"previsoes": right}, "llm": {"previsoes": worse}}
        result = paired_comparison(cases, methods, labels, 200)
        self.assertEqual(result, paired_comparison(cases, methods, labels, 200))
        self.assertAlmostEqual(result["f1_macro"]["llm"]["valor"], classification(cases, worse, labels)["f1_macro"])
        self.assertGreater(result["f1_macro"]["diferenca"]["intervalo"][0], 0)
        self.assertEqual(set(result["f1_por_categoria"]), {"A", "B"})
        self.assertEqual(result["acertos"], {"ambos": 60, "somente_tfidf": 20, "somente_llm": 0, "nenhum": 0})
