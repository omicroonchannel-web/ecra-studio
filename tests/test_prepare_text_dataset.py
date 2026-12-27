import json
import unittest
import uuid
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from tools.prepare_text_dataset import extract_text, main

WORK = Path(__file__).resolve().parent.parent / ".test-tmp" / "prepare_text_dataset"
WORK.mkdir(parents=True, exist_ok=True)


def _workdir() -> Path:
    path = WORK / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    return path


class PrepareTextDatasetTests(unittest.TestCase):
    def test_jsonl_text_column_dedupe_and_stats(self):
        root = _workdir()
        source = root / "records.jsonl"
        rows = [
            {"id": "1", "text": "First English paragraph."},
            {"id": "2", "text": "Second English paragraph."},
            {"id": "3", "text": "First English paragraph."},
        ]
        source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        output = root / "corpus.txt"
        stats_path = root / "stats.json"
        with redirect_stdout(StringIO()):
            code = main([
                "--input", str(source), "--out", str(output), "--text-column", "text",
                "--dedupe", "--shuffle", "--seed", "7", "--stats-json", str(stats_path),
            ])
        self.assertEqual(code, 0)
        self.assertEqual(len(output.read_text(encoding="utf-8").strip().split("\n\n")), 2)
        stats = json.loads(stats_path.read_text(encoding="utf-8"))["stats"]
        self.assertEqual(stats["records_in"], 3)
        self.assertEqual(stats["records_out"], 2)
        self.assertEqual(stats["skipped_duplicate"], 1)

    def test_csv_text_columns(self):
        root = _workdir()
        source = root / "table.csv"
        source.write_text("id,title,body\n1,Harbor,The boats returned at noon.\n2,Garden,The mint is growing.\n", encoding="utf-8")
        output = root / "corpus.txt"
        with redirect_stdout(StringIO()):
            code = main([
                "--input", str(source), "--out", str(output),
                "--text-columns", "title", "body", "--field-separator", " | ",
            ])
        self.assertEqual(code, 0)
        self.assertEqual(
            output.read_text(encoding="utf-8").strip().split("\n\n"),
            ["Harbor | The boats returned at noon.", "Garden | The mint is growing."],
        )

    def test_json_columnar_and_nested_dotted_column(self):
        root = _workdir()
        source = root / "data.json"
        source.write_text(json.dumps({"data": [{"meta": {"text": "Nested text A."}}, {"meta": {"text": "Nested text B."}}]}), encoding="utf-8")
        output = root / "corpus.txt"
        with redirect_stdout(StringIO()):
            code = main(["--input", str(source), "--out", str(output), "--text-column", "meta.text"])
        self.assertEqual(code, 0)
        self.assertIn("Nested text A.", output.read_text(encoding="utf-8"))
        self.assertIn("Nested text B.", output.read_text(encoding="utf-8"))

    def test_chat_messages_and_qa_extraction(self):
        chat = {"messages": [{"role": "human", "content": "Hello"}, {"role": "gpt", "content": "Hi there"}]}
        self.assertEqual(extract_text(chat, messages_column="messages"), "user: Hello\n\nassistant: Hi there")
        qa = {"question": "What is the capital?", "answer": "Paris."}
        self.assertEqual(extract_text(qa, field_separator="\n"), "Question: What is the capital?\nAnswer: Paris.")


if __name__ == "__main__":
    unittest.main()
