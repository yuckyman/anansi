#!/usr/bin/env python3
"""Anansi benchmark harness.
Stage A (retrieval, no LLM): HotpotQA validation, Recall@5 of gold supporting titles.
  - naive: title keyword match from question entities
  - anansi: entity nodes + 1-hop neighbor expansion, ranked by in-degree within candidate set
Stage B (QA): spider loop EM/F1 on a subset (slow on CPU; --qa N).
"""
import argparse, json, re, string
from collections import Counter, defaultdict
import pyarrow.parquet as pq
from anansi import Anansi

def norm(s):
    s = s.lower(); s = ''.join(c for c in s if c not in string.punctuation)
    return ' '.join(s.split())

def em_f1(pred, gold):
    p, g = norm(pred), norm(gold)
    em = float(p == g)
    pt, gt = Counter(p.split()), Counter(g.split())
    common = sum((pt & gt).values())
    if not common: return em, 0.0
    prec, rec = common/len(p.split()), common/len(g.split())
    return em, 2*prec*rec/(prec+rec)

STOP = set('the a an of in on at to for and or is are was were what who whom whose which when where why how did do does'.split())
def entities(question):
    # capitalized spans + quoted spans
    spans = re.findall(r'"([^"]+)"', question)
    spans += re.findall(r'\b(?:[A-Z][a-z]+(?:\s+(?:of|the|de|van|von)\s+|\s+)?){1,4}', question)
    words = [w for w in re.findall(r'[A-Za-z]{4,}', question) if w.lower() not in STOP]
    return spans, words

class Retriever:
    def __init__(self):
        self.a = Anansi()
        self.a.find('Aphantasia')  # build title index
        self.titles_lower = list(self.a._title_idx.keys())
    def naive(self, question, k=5):
        spans, words = entities(question)
        scored = {}
        for s in spans:
            i = self.a._title_idx.get(s.strip().lower())
            if i is not None: scored[i] = scored.get(i,0)+3
        for w in words:
            i = self.a._title_idx.get(w.lower())
            if i is not None: scored[i] = scored.get(i,0)+1
        return [self.a.title(i) for i,_ in sorted(scored.items(), key=lambda x:-x[1])[:k]]
    def anansi(self, question, k=5):
        spans, words = entities(question)
        seeds = {}
        for s in spans:
            i = self.a._title_idx.get(s.strip().lower())
            if i is not None: seeds[i] = seeds.get(i,0)+3
        for w in words:
            i = self.a._title_idx.get(w.lower())
            if i is not None: seeds[i] = seeds.get(i,0)+1
        cand = dict(seeds)
        for u, w in seeds.items():
            for v in self.a.out_col[self.a.out_off[u]:self.a.out_off[u+1]]:
                cand[int(v)] = cand.get(int(v),0) + w*0.5
            for v in self.a.in_col[self.a.in_off[u]:self.a.in_off[u+1]]:
                cand[int(v)] = cand.get(int(v),0) + w*0.25
        return [self.a.title(i) for i,_ in sorted(cand.items(), key=lambda x:-x[1])[:k]]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=500)
    ap.add_argument('--qa', type=int, default=0)
    args = ap.parse_args()
    t = pq.read_table('hotpot_val.parquet').to_pylist()[:args.n]
    r = Retriever()
    res = defaultdict(list)
    for row in t:
        gold = set(row['supporting_facts']['title'])
        for name, fn in [('naive', r.naive), ('anansi', r.anansi)]:
            got = fn(row['question'])
            res[name].append(len(gold & set(got)) / len(gold))
    for name, vals in res.items():
        print(f'{name}: Recall@5 = {sum(vals)/len(vals):.3f}  (n={len(vals)})')
    json.dump({k: sum(v)/len(v) for k,v in res.items()}, open('bench_retrieval.json','w'))

if __name__ == '__main__':
    main()
