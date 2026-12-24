"""Client of the llama.cpp server: chat, embeddings, and what the server reports about its settings."""
import re
import time

import requests

EMBEDDING = "embedding"   # the name of the embedding model in the server's preset


def request(cfg, method, route, **kwargs):
    """One HTTP call. A connection error is retried once."""
    url, timeout = cfg["server"]["host"] + route, cfg["decoding"]["timeout_s"]
    try:
        return requests.request(method, url, timeout=timeout, **kwargs)
    except requests.ConnectionError:
        time.sleep(2)
        return requests.request(method, url, timeout=timeout, **kwargs)


def checked(reply):
    if not reply.ok:
        raise RuntimeError(f"{reply.request.path_url}: {reply.status_code} {reply.text[:500]}")
    return reply.json()


def props(cfg, model):
    """What the server reports for a model. The first call loads the model."""
    return checked(request(cfg, "GET", "/props", params={"model": model}))


def last_settings(cfg, model):
    """The settings the server applied to its last call."""
    return checked(request(cfg, "GET", "/slots", params={"model": model}))[0]["params"]


def models(cfg):
    """Every model of the server with its state and its start flags."""
    return {entry["id"]: entry["status"] for entry in checked(request(cfg, "GET", "/models"))["data"]}


def unload(cfg):
    """Free the memory of the model that is loaded, and wait until it is gone."""
    for name, status in models(cfg).items():
        if status["value"] != "unloaded":
            checked(request(cfg, "POST", "/models/unload", json={"model": name}))
    while any(status["value"] != "unloaded" for status in models(cfg).values()):
        time.sleep(0.2)


def settings(cfg, path=None):
    """The decoding settings of config.yaml. `path` (frame or clip) adds the output cap of a call."""
    sent = {name: value for name, value in cfg["decoding"].items() if name not in ("max_tokens", "timeout_s")}
    return sent | ({"max_tokens": cfg["decoding"]["max_tokens"][path]} if path else {})


def expected_tokens(cfg, model, messages, n_images):
    """The size of a prompt whose images are all read: the pieces of text around the images, plus the images."""
    prompt = checked(request(cfg, "POST", "/apply-template", json={"model": model, "messages": messages}))["prompt"]
    total = n_images * cfg["models"]["vlms"][model]["image_tokens"]
    for i, piece in enumerate(re.split(r"<__media_\w+__>", prompt)):
        if piece:
            body = {"model": model, "content": piece, "add_special": i == 0, "parse_special": True}
            total += len(checked(request(cfg, "POST", "/tokenize", json=body))["tokens"])
    return total


def chat(cfg, model, prompt, images, path, schema=None):
    """Send the images (base64 JPEG), then the text. Returns the answer with its token and timing fields."""
    content = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}} for image in images]
    messages = [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]
    body = {"model": model, "messages": messages, **settings(cfg, path)}
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"schema": schema}}
    expected = expected_tokens(cfg, model, messages, len(images))
    started = time.monotonic()
    reply = request(cfg, "POST", "/v1/chat/completions", json=body)
    total_s = time.monotonic() - started
    answer = {"response": "", "finish_reason": None, "prompt_tokens": 0, "output_tokens": 0, "prompt_s": 0,
              "output_s": 0}
    if "exceed_context_size_error" not in reply.text:   # else the server refused a prompt that does not fit
        data = checked(reply)
        choice, timings = data["choices"][0], data["timings"]
        answer = {"response": choice["message"]["content"] or "", "finish_reason": choice["finish_reason"],
                  "prompt_tokens": timings["prompt_n"], "output_tokens": timings["predicted_n"],
                  "prompt_s": timings["prompt_ms"] / 1000, "output_s": timings["predicted_ms"] / 1000}
    truncated = answer["prompt_tokens"] < cfg["server"]["min_prompt_ratio"] * expected
    return answer | {"total_s": total_s, "expected_prompt_tokens": expected, "truncated": truncated}


def embed(cfg, texts):
    """One vector per text."""
    reply = checked(request(cfg, "POST", "/v1/embeddings", json={"model": EMBEDDING, "input": texts}))
    return [row["embedding"] for row in sorted(reply["data"], key=lambda row: row["index"])]
