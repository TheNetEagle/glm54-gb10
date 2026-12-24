FROM vllm/vllm-openai:glm54-arm64-cu132
COPY sm12x_sparse_mla.py apply_patch.py /port/
RUN python3 /port/apply_patch.py
