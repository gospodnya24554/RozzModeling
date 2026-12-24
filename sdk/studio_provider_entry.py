"""One explicit Studio text request. The desktop embeds this source with the
trusted SDK adapter, launches isolated Python and communicates only on stdin/stdout.
No project, file, image, history or tool descriptions are inputs to this interface."""
import sys as _sys


def studio_reply(request, transport=None):
    if "OpenAICompatibleAdapter" in globals():
        adapter_type, budget_type = OpenAICompatibleAdapter, ProviderBudget
    else:
        from sdk.openai_adapter import OpenAICompatibleAdapter as adapter_type, ProviderBudget as budget_type
    if not isinstance(request, dict) or set(request) != {"endpoint", "model", "max_tokens", "prompt"}:
        raise ValueError("invalid input")
    prompt, cap = request["prompt"], request["max_tokens"]
    if (not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode("utf-8")) > 256
            or type(cap) is not int or not (1 <= cap <= 512)):
        raise ValueError("invalid text or output token cap")
    endpoint, model = request["endpoint"], request["model"]
    if not isinstance(endpoint, str) or len(endpoint) > 300 or not isinstance(model, str) or not model.isascii() or not (1 <= len(model) <= 64):
        raise ValueError("invalid provider configuration")
    adapter = adapter_type(model=model, base_url=endpoint, api_key_env="ROZZ_STUDIO_API_KEY",
                           budget=budget_type(max_requests=1, max_total_tokens=cap+1024, timeout_s=8),
                           transport=transport)
    result = adapter.chat([{"role":"system","content":"Reply briefly in plain text. You cannot see or change the scene."},
                           {"role":"user","content":prompt}], max_tokens=cap)
    # No tools or instructions can be acted upon; even a structured tool call
    # without text does not enter the editor. Never echo a reflected Bearer.
    msg = result.get("content")
    if result.get("tool_calls") or not isinstance(msg, str):
        raise ValueError("expected an inert text reply")
    text = " ".join(adapter._scrub(msg, adapter._resolve_api_key()).split())
    return "".join(c for c in text if c.isprintable())[:512]


def _studio_main():
    import json
    try:
        body = _sys.stdin.buffer.read(4097)
        if len(body) > 4096:
            raise ValueError
        reply = studio_reply(json.loads(body))
        print(json.dumps({"reply":reply}, ensure_ascii=False))
    except Exception:
        # Never log headers, config, provider errors or model output on rejection.
        print('{"error":"Provider request failed or response rejected."}')
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_studio_main())
