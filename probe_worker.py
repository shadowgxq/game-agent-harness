import argparse
import base64
import json
import math
import random
import time
from pathlib import Path

import httpx


def read_image(path):
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    else:
        raise ValueError("请使用 JPEG 或 PNG 图片")
    return "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")


def payload(url):
    schema = {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": ["L", "R", "U"]}},
        "required": ["choice"],
        "additionalProperties": False,
    }
    parts = [
        {"type": "text", "text": "图中可操作的白色精灵主角位于画面左半边(L)、右半边(R)还是无法确认(U)？只返回 choice。"},
        {"type": "image_url", "image_url": {"url": url}},
    ]
    return {
        "model": "game-worker",
        "messages": [{"role": "user", "content": parts}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "screen_side", "strict": True, "schema": schema}},
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0,
        "max_tokens": 32,
        "stream": False,
    }


def classify(client, url):
    started = time.perf_counter()
    r = client.post("/v1/chat/completions", json=payload(url))
    r.raise_for_status()
    item = r.json()["choices"][0]
    msg = item["message"]
    if item.get("finish_reason") != "stop":
        raise ValueError("返回被截断或缺少正常结束标志")
    if msg.get("reasoning_content") or msg.get("reasoning"):
        raise ValueError("请检查非思考模式")
    obj = json.loads(msg["content"])
    if not isinstance(obj, dict) or set(obj) != {"choice"} or obj["choice"] not in ("L", "R", "U"):
        raise ValueError("返回不符合候选协议")
    return obj["choice"], (time.perf_counter() - started) * 1000


def percentile(samples, fraction):
    if not samples:
        return None
    return round(sorted(samples)[math.ceil(len(samples) * fraction) - 1], 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--rounds", type=int, default=15)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds 必须大于 0")
    urls = {"L": read_image(args.left), "R": read_image(args.right)}
    if urls["L"] == urls["R"]:
        parser.error("两张截图内容相同")
    jobs = ["L", "R"] * args.rounds
    random.Random(37).shuffle(jobs)
    samples, correct = [], 0
    with httpx.Client(base_url="http://127.0.0.1:8080", timeout=15.0, trust_env=False) as client:
        client.get("/health").raise_for_status()
        props = client.get("/props").raise_for_status().json()
        if props.get("modalities", {}).get("vision") is not True:
            raise RuntimeError("未检测到视觉支持，请检查 mmproj 与服务版本")
        for label in "LRLRL":
            classify(client, urls[label])
        for i, label in enumerate(jobs, 1):
            try:
                answer, ms = classify(client, urls[label])
                samples.append(ms)
                correct += int(answer == label)
                print(i, label, answer, round(ms, 1), "ms")
            except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError) as error:
                print(i, label, "ERROR", type(error).__name__, str(error)[:120])
    print(json.dumps({
        "requests": len(jobs), "valid": len(samples), "correct": correct,
        "errors": len(jobs) - len(samples),
        "p50_valid_ms": percentile(samples, 0.50),
        "p95_valid_ms": percentile(samples, 0.95),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
