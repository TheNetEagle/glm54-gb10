import json, time, urllib.request, re, sys
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "glm-5.4"
def post(body, timeout=1200):
    r = urllib.request.Request(URL + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer dummy"})
    t = time.time(); d = json.load(urllib.request.urlopen(r, timeout=timeout)); return d, time.time() - t
ok = True
# 1. long decode, low effort
d, dt = post({"model": MODEL, "messages": [{"role": "user", "content": "Write a detailed 900-word essay on the history of lighthouses, in plain prose."}],
              "max_tokens": 3000, "temperature": 0.6, "chat_template_kwargs": {"reasoning_effort": "low"}})
m = d["choices"][0]["message"]; c = m.get("content") or ""; u = d["usage"]
words = re.findall(r"[A-Za-z']+", c); top = max((words.count(w) for w in set(words)), default=0) / max(len(words), 1)
nonascii = sum(ord(ch) > 127 for ch in c) / max(len(c), 1)
good = len(words) > 500 and top < 0.08 and nonascii < 0.02
ok &= good
print(f"long decode: {'PASS' if good else 'FAIL'} {u['completion_tokens']} tok ({u.get('completion_tokens_details',{}).get('reasoning_tokens')} reasoning) in {dt:.1f}s = {u['completion_tokens']/dt:.1f} tok/s incl. prefill; words={len(words)} top_share={top:.3f} nonascii={nonascii:.3f} fr={d['choices'][0]['finish_reason']}")
print("  excerpt:", c[:300].replace("\n", " "))
# 2. tool call (single + parallel)
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
d, dt = post({"model": MODEL, "messages": [{"role": "user", "content": "What's the weather in Paris and in Tokyo right now? Use the tool for both cities."}],
              "tools": tools, "max_tokens": 2000, "temperature": 0.2, "chat_template_kwargs": {"reasoning_effort": "low"}})
tc = d["choices"][0]["message"].get("tool_calls") or []
cities = sorted(json.loads(t["function"]["arguments"]).get("city", "") for t in tc)
good = len(tc) >= 2 and all(t["function"]["name"] == "get_weather" for t in tc)
ok &= good
print(f"tool calls: {'PASS' if good else 'FAIL'} n={len(tc)} cities={cities} fr={d['choices'][0]['finish_reason']} ({dt:.1f}s)")
print("GATE54:", "PASS" if ok else "FAIL")
