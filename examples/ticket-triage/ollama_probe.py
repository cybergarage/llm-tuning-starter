"""Show input/output token counts for one inference on a pinned local Ollama model."""
import argparse
import json
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

PIN = json.loads(Path(__file__).with_name("ollama-model.json").read_text(encoding="utf-8"))
PROMPT = "自然な日本語で、領収書の再発行をお願いする文を一文だけ書いてください。"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def probe(request):
    matches = [m for m in request("/api/tags").get("models", [])
               if m.get("name") == PIN["name"]]
    if len(matches) != 1 or matches[0].get("digest") != PIN["digest"]:
        raise ValueError(f"教材モデルの識別値が一致しません。モデルを確認してください: {PIN['name']}")
    result = request("/api/generate", {
        "model": PIN["name"], "prompt": PROMPT, "stream": False, "think": False,
        "options": {"temperature": 0, "num_predict": 96},
    })
    text, n_in, n_out = (result.get(k) for k in ("response", "prompt_eval_count", "eval_count"))
    if (result.get("done") is not True or not isinstance(text, str) or not text.strip()
            or type(n_in) is not int or n_in <= 0 or type(n_out) is not int or n_out <= 0):
        raise ValueError("応答本文またはトークン数がありません。")
    return {"model": PIN["name"], "text": text.strip(),
            "input_tokens": n_in, "output_tokens": n_out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=11434, help="IPv4 loopback only")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be within 1–65535")
    opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = Request(f"http://127.0.0.1:{args.port}{path}", data=data,
                      headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=120) as response:
            return json.load(response)

    try:
        print(json.dumps(probe(request), ensure_ascii=False, indent=2))
    except (URLError, ValueError, TimeoutError) as exc:
        print(f"Ollama確認失敗: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
