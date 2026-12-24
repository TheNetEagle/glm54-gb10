import json, sys, types, re
from vllm.models.glm_loop.common.layout import expand_glm_loop_config
c = json.load(open(sys.argv[1]))["text_config"]
q = json.load(open(sys.argv[1]))["quantization_config"]
cfg = types.SimpleNamespace(**c); cfg.quantization_config = q
lay = expand_glm_loop_config(cfg)
ql = cfg.quantization_config["quantized_layers"]
lay_ids = sorted({int(m.group(1)) for k in ql for m in [re.search(r"layers\.(\d+)\.", k)] if m})
print("effective layers", cfg.num_hidden_layers, "coda_shift", lay.coda_shift)
print("quantized slots", len(lay_ids), "min", lay_ids[0], "max", lay_ids[-1], "has 82..105:", all(i in lay_ids for i in range(82, 106)))
print("entries", len(ql)); print("ignore tail", cfg.quantization_config["ignore"][-3:]); print("layer78 kept:", any(".layers.78." in k or k.endswith("layers.78.*") for k in cfg.quantization_config["ignore"]))
