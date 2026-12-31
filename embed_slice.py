import json, os, numpy as np
from llama_cpp import Llama
llm = Llama(model_path='nomic-embed.Q4_K_M.gguf', embedding=True, n_ctx=2048, n_threads=4, verbose=False)
d = json.load(open('demo_slice.json'))
texts = ['search_document: '+n['title']+': '+n['extract'][:300] for n in d['nodes']]
CKPT = 'slice_emb_ckpt.npy'
out = list(np.load(CKPT)) if os.path.exists(CKPT) else []
print(f'resuming at {len(out)}/{len(texts)}', flush=True)
for i in range(len(out), len(texts), 32):
    r = llm.create_embedding(texts[i:i+32])
    out += [x['embedding'] for x in r['data']]
    np.save(CKPT, np.array(out, dtype=np.float32))  # checkpoint every batch
    if i % 320 == 0: print(i, '/', len(texts), flush=True)
v = np.array(out, dtype=np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True)
np.save('slice_emb.npy', v)
json.dump([n['title'] for n in d['nodes']], open('slice_titles.json','w'))
print('done', v.shape)
