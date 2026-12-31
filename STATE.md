# Anansi state — Dec 31, 2026
- Graph: 6,919,752 nodes / 83,289,943 edges (icybawss/wikipedia-graph-data CSR + titles.bin)
- Demo slice: 2,353 nodes / 24,754 edges, demo.html widget-121b37fda648
- Spider: spider.py, Qwen3-4B-Q4_K_M GGUF, /no_think, cited walks proven (aphantasia->Husserl, sound symbolism->metacognition)
- Bench HotpotQA Recall@5: naive 0.260, keyword+graph 0.289 (n=500); dense 0.873, dense+graph 0.898 (n=200, context-doc corpus caveat)
- Embedder: nomic-embed Q4_K_M (Q8 kernel illegal-instruction after VM CPU migration Dec 31)
- Slice embedding: embed_slice.py -> slice_emb.npy (checkpointed, resumable)
- Next: semantic SEARCH in spider, walk demo, package for MacBook Cale 5.9B MLX, MuSiQue/2Wiki bench, QA EM/F1
