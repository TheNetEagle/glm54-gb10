"""Exact-recall probe for KV-cache precision A/B (same prompts every run: fixed seeds, temperature 0).

For each context size: a long document of filler records with N embedded "key: CODE" facts (12-char random
codes scattered through the text), then ask for the codes of 20 keys spread across the document. Score =
exact-match codes. Also a digit-copy task: reproduce a 64-digit number placed at 1/4 depth.
usage: recall54.py <base_url> <model> <out.json> [sizes=16000,64000,128000]
"""
import json, random, re, sys, time, urllib.request

BASE, MODEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SIZES = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "16000,64000,128000").split(",")]
WORDS = ("river stone market winter copper lantern harbor signal meadow engine garden bridge silver orchard "
         "ledger canyon violet thunder marble falcon cedar pocket ember quartz willow anchor saddle timber").split()
ALPH = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def post(prompt, max_tokens=2500):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "low"}}
    r = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json", "Authorization": "Bearer dummy"})
    t = time.time(); d = json.load(urllib.request.urlopen(r, timeout=3600))
    return d["choices"][0]["message"].get("content") or "", d["usage"], time.time() - t


def doc(n_words, seed):
    rng = random.Random(seed)
    n_keys = max(40, n_words // 400)
    keys = [f"item-{rng.randrange(10**5):05d}-{w}" for w in rng.sample(WORDS * 50, n_keys)]
    keys = list(dict.fromkeys(keys))
    codes = {k: "".join(rng.choice(ALPH) for _ in range(12)) for k in keys}
    digits = "".join(rng.choice("0123456789") for _ in range(64))
    sents = []
    for i in range(n_words // 12):
        sents.append(" ".join(rng.choice(WORDS) for _ in range(11)).capitalize() + ".")
    slots = sorted(rng.sample(range(len(sents)), len(keys)))
    for k, s in zip(keys, slots):
        sents[s] = f"Registry entry {k} has access code {codes[k]}."
    sents.insert(len(sents) // 4, f"The reference serial number is {digits}.")
    asked = rng.sample(keys, 20)
    return " ".join(sents), codes, asked, digits


results = []
for size in SIZES:
    text, codes, asked, digits = doc(int(size / 1.35), seed=size)
    q = ("Answer from the document only.\n1) Give the access code for each of these registry entries, one per line "
         "as 'entry: CODE':\n" + "\n".join(asked) + "\n2) Then give the reference serial number exactly, on a line "
         "starting with 'SERIAL:'.")
    content, usage, dt = post(text + "\n\n" + q)
    got = sum(1 for k in asked if re.search(re.escape(k) + r"\W+" + codes[k] + r"\b", content))
    serial = re.search(r"SERIAL:\s*([0-9]{20,})", content)
    serial_ok = bool(serial and serial.group(1) == digits)
    row = {"target": size, "prompt_tokens": usage["prompt_tokens"], "codes_correct": got, "of": 20,
           "serial_exact": serial_ok, "seconds": round(dt, 1)}
    print(json.dumps(row), flush=True)
    results.append(row)
json.dump(results, open(OUT, "w"), indent=1)
print("TOTAL codes", sum(r["codes_correct"] for r in results), "/", 20 * len(results),
      "serials", sum(r["serial_exact"] for r in results), "/", len(results))
