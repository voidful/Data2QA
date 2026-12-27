import json
import tempfile
from pathlib import Path
import unittest

import torch

from data2qa import Data2QA
from qa_data import demo_manifest, encode_rows, load_manifest, tiny_models
from train import check_manifest, collate


class QuestionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = demo_manifest(self.root)

    def test_manifest(self):
        rows = load_manifest(self.path)
        self.assertEqual([len(rows[key]) for key in ("train", "validation")], [2, 1])
        self.assertEqual(rows["train"][0]["answer"], "a low tone")
        self.assertTrue(rows["train"][0]["audio"].exists())

    def test_audio_errors_identify_the_row(self):
        row = json.loads(self.path.read_text().splitlines()[0])
        row.update(id="example-7", audio="bad.wav")
        self.path.write_text("\n\n" + json.dumps(row))
        with self.assertRaisesRegex(ValueError, r"Line 3: .*example-7.*bad.wav") as missing:
            load_manifest(self.path)
        self.assertEqual(str(missing.exception).count("bad.wav"), 1)
        self.assertNotIn(str(self.root), str(missing.exception))
        (self.root / "bad.wav").write_bytes(b"not an audio file")
        with self.assertRaisesRegex(ValueError, r"Line 3: .*example-7.*bad.wav") as corrupt:
            check_manifest(self.path)
        self.assertEqual(str(corrupt.exception).count("bad.wav"), 1)
        self.assertNotIn(str(self.root), str(corrupt.exception))

    def test_malformed_json_has_physical_line_number(self):
        self.path.write_text("\n\n{")
        with self.assertRaisesRegex(ValueError, "Line 3: invalid JSON at column 2"):
            load_manifest(self.path)

    def test_leakage(self):
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        rows[-1]["audio"] = "copy.wav"
        (self.root / "copy.wav").write_bytes((self.root / rows[0]["audio"]).read_bytes())
        self.path.write_text("\n".join(map(json.dumps, rows)))
        with self.assertRaisesRegex(ValueError, "same recording"):
            load_manifest(self.path)

    def test_required_question(self):
        row = json.loads(self.path.read_text().splitlines()[0])
        row["question"] = " "
        self.path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "question"):
            load_manifest(self.path)

    def test_question_answer_and_mask(self):
        torch.manual_seed(3)
        speech, text = tiny_models(self.root)
        model = Data2QA(str(speech), str(text), cv_model_config=None, share_layer_ratio=0).eval()
        rows = load_manifest(self.path)["train"]
        rows[0]["question"] = "tone"
        examples = encode_rows(model, rows)
        self.assertEqual([p["type"] for p in examples[0]["input_batch"]], ["audio", "text"])
        self.assertEqual(model.tokenizer.decode(examples[0]["labels"], skip_special_tokens=True), "a low tone")
        examples[0]["input_batch"][0]["array"] = examples[0]["input_batch"][0]["array"][:1]
        examples[1]["input_batch"][0]["array"] = examples[1]["input_batch"][0]["array"].repeat(3, 1)
        batch = collate(examples)
        self.assertEqual(batch["labels"][1, -1].item(), -100)
        mixed = model(**batch, return_model_detail=True)
        single = model(**collate(examples[:1]), return_model_detail=True)
        torch.testing.assert_close(mixed.logits[0], single.logits[0])
        self.assertTrue(torch.isfinite(mixed.loss))
        with torch.no_grad():
            prediction = model(**batch, generate_tokens=5)["logits"]
            different_labels = torch.full_like(batch["labels"], 4)
            second = model(batch["input_batch"], labels=different_labels, generate_tokens=5)["logits"]
        self.assertTrue(torch.equal(prediction, second))
        mixed.loss.backward()
        for layer in (model.enc_to_dec_proj_speech, model.enc_to_dec_proj_nlp):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
