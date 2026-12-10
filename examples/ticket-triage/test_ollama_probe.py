import unittest

from ollama_probe import PIN, probe


class OllamaSmokeTest(unittest.TestCase):
    def test_model_mismatch_never_generates(self):
        paths = []
        def request(path, *args):
            paths.append(path)
            return {"models": [{"name": PIN["name"], "digest": "0" * 64}]}
        with self.assertRaises(ValueError):
            probe(request)
        self.assertEqual(paths, ["/api/tags"])

    def test_reports_counts_from_the_pinned_model(self):
        def request(path, payload=None):
            if path == "/api/tags":
                return {"models": [{"name": PIN["name"], "digest": PIN["digest"]}]}
            self.assertEqual(path, "/api/generate")
            self.assertEqual(payload["model"], PIN["name"])
            self.assertFalse(payload["think"])
            return {"done": True, "response": "例", "prompt_eval_count": 3, "eval_count": 2}
        self.assertEqual(probe(request), {"model": PIN["name"], "text": "例",
                                         "input_tokens": 3, "output_tokens": 2})

    def test_missing_counts_are_not_a_success(self):
        def request(path, *args):
            if path == "/api/tags":
                return {"models": [{"name": PIN["name"], "digest": PIN["digest"]}]}
            return {"done": True, "response": "例"}
        with self.assertRaises(ValueError):
            probe(request)
