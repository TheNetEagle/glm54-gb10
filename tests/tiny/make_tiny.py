"""Build a tiny GLM-5.4-shaped model dir (config + tokenizer only) for dummy-weight smoke tests.

    python3 make_tiny.py bf16  ~/glm54-tiny        # from zai-org/GLM-5.4 (unquantized)
    python3 make_tiny.py nvfp4 ~/glm54-tiny-nvfp4  # from RadixArk/GLM-5.4-NVFP4 (keeps modelopt_mixed config)

6 layers (2 prelude / 2 loop / 2 coda) with the real attention shapes (MLA 576/512, top-2048 indexer,
SWA 128), a 16K vocab and a 2-block vision tower, so vLLM runs with --load-format dummy in a few GiB.
"""
import json, os, sys
from huggingface_hub import hf_hub_download

kind, out = sys.argv[1], os.path.expanduser(sys.argv[2])
repo = {"bf16": "zai-org/GLM-5.4", "nvfp4": "RadixArk/GLM-5.4-NVFP4"}[kind]
ov = json.load(open(os.path.join(os.path.dirname(__file__), f"overrides-{kind}.json")))
os.makedirs(out, exist_ok=True)
for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
          "generation_config.json", "processor_config.json"):
    p = hf_hub_download(repo, f)
    if f == "config.json":
        c = json.load(open(p))
        for sec in ("text_config", "vision_config"):
            c[sec].update(ov.get(sec, {}))
        if ov.get("drop_quantization_config"):
            c.pop("quantization_config", None)
        json.dump(c, open(os.path.join(out, f), "w"), indent=1)
    else:
        with open(p, "rb") as s, open(os.path.join(out, f), "wb") as d:
            d.write(s.read())
print("wrote", out)
