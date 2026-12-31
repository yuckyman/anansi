#!/usr/bin/env python3
"""Dense retrieval benchmark: nomic-embed over HotpotQA context corpus.
Corpus = unique (title, paragraph) docs from first N validation questions.
Methods: dense top5; dense+graph (seed top10 dense, expand 1 hop in link graph, rerank).
"""
import argparse, json
import numpy as np
import pyarrow.parquet as pq
from llama_cpp import Llama
from anansi import Anansi

ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=500)
args = ap.parse_args()
rows = pq.read_table('hotpot_val.parquet').to_pylist()[:args.n]
docs = {}
for r in rows:
    for title, sents in zip(r['context']['title'], r['context']['sentences']):
        docs.setdefault(title, ' '.join(sents)[:600])
titles = list(docs)
print(len(titles), 'unique docs')

llm = Llama(model_path='nomic-embed.Q8_0.gguf', embedding=True, n_ctx=2048, n_threads=4, verbose=False)
def embed(texts, prefix):
    out = []
    for i in range(0, len(texts), 32):
        batch = [prefix + t for t in texts[i:i+32]]
        r = llm.create_embedding(batch)
        out += [d['embedding'] for d in r['data']]
        if i % 640 == 0: print(i, '/', len(texts))
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)

D = embed([f'{t}: {docs[t]}' for t in titles], 'search_document: ')
np.save('hotpot_doc_emb.npy', D); json.dump(titles, open('hotpot_doc_titles.json','w'))
Q = embed([r['question'] for r in rows], 'search_query: ')
sims = Q @ D.T

a = Anansi(); a.find('Aphantasia')
dense_r, graph_r = [], []
for qi, r in enumerate(rows):
    gold = set(r['supporting_facts']['title'])
    top = np.argsort(-sims[qi])[:10]
    dense_r.append(len(gold & {titles[i] for i in top[:5]}) / len(gold))
    # graph rerank: score = sim + 0.05 per dense-seed neighbor link
    cand = {titles[i]: float(sims[qi][i]) for i in top}
    for i in top:
        nid = a._title_idx.get(titles[i].lower())
        if nid is None: continue
        for v in a.out_col[a.out_off[nid]:a.out_off[nid+1]]:
            t = a.title(int(v))
            if t in docs: cand[t] = cand.get(t, 0) + 0.05
    got = [t for t,_ in sorted(cand.items(), key=lambda x:-x[1])[:5]]
    graph_r.append(len(gold & set(got)) / len(gold))
print(f'dense:       Recall@5 = {sum(dense_r)/len(dense_r):.3f}')
print(f'dense+graph: Recall@5 = {sum(graph_r)/len(graph_r):.3f}')
json.dump({'dense': sum(dense_r)/len(dense_r), 'dense_graph': sum(graph_r)/len(graph_r)},
          open('bench_embed.json','w'))
