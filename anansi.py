#!/usr/bin/env python3
"""Anansi v1: Wikipedia link-graph traversal. Named for Anansi, Akan spider/storyteller."""
import gzip, sys, os
import numpy as np
from collections import deque

BASE = os.path.dirname(os.path.abspath(__file__))

def load_csr(name):
    with gzip.open(os.path.join(BASE, name), 'rb') as f:
        N, E = np.frombuffer(f.read(8), dtype=np.uint32)
        offsets = np.frombuffer(f.read((N+1)*4), dtype=np.uint32).copy()
        cols = np.frombuffer(f.read(E*4), dtype=np.uint32).copy()
    return int(N), int(E), offsets, cols

class Anansi:
    def __init__(self):
        self.N, self.E, self.out_off, self.out_col = load_csr('adjacency_csr.bin.gz')
        _, _, self.in_off, self.in_col = load_csr('adjacency_csr_rev.bin.gz')
        raw = open(os.path.join(BASE,'titles.bin'),'rb').read()
        n_titles = np.frombuffer(raw[:4], dtype=np.uint32)[0]
        self.t_off = np.frombuffer(raw[4:4+(n_titles+1)*4], dtype=np.uint32)
        self.t_blob = raw[4+(n_titles+1)*4:]
        self.n_titles = int(n_titles)
        self._title_idx = None
    def title(self, i):
        return self.t_blob[self.t_off[i]:self.t_off[i+1]].decode('utf-8', 'replace')
    def find(self, name):
        if self._title_idx is None:
            self._title_idx = {self.title(i).lower(): i for i in range(min(self.n_titles, self.N))}
        return self._title_idx.get(name.lower())
    def neighbors(self, i, direction='out', limit=30):
        off, col = (self.out_off, self.out_col) if direction=='out' else (self.in_off, self.in_col)
        ids = col[off[i]:off[i+1]]
        return ids[:limit], len(ids)
    def path(self, a, b, max_depth=6):
        if a == b: return [a]
        prev = {a: None}; q = deque([a])
        for depth in range(max_depth):
            for _ in range(len(q)):
                u = q.popleft()
                for v in self.out_col[self.out_off[u]:self.out_off[u+1]]:
                    v = int(v)
                    if v not in prev:
                        prev[v] = u
                        if v == b:
                            p = [b]
                            while prev[p[-1]] is not None: p.append(prev[p[-1]])
                            return p[::-1]
                        q.append(v)
        return None

if __name__ == '__main__':
    a = Anansi()
    print(f"nodes={a.N:,} edges={a.E:,} titles={a.n_titles:,}")
    seeds = ['Aphantasia','Mental imagery','Philosophy of mind','Consciousness','Edmund Husserl',
             'Global workspace theory','Extended mind','Sound symbolism','Inner speech','Metacognition']
    for s in seeds:
        i = a.find(s)
        if i is None: print(f"  {s}: NOT FOUND"); continue
        _, nout = a.neighbors(i,'out'); _, nin = a.neighbors(i,'in')
        print(f"  {s}: id={i} out={nout} in={nin}")
    src, dst = a.find('Aphantasia'), a.find('Edmund Husserl')
    p = a.path(src, dst)
    print("path aphantasia -> husserl:", ' -> '.join(a.title(x) for x in p) if p else None)
    src2, dst2 = a.find('Sound symbolism'), a.find('Metacognition')
    p2 = a.path(src2, dst2)
    print("path sound symbolism -> metacognition:", ' -> '.join(a.title(x) for x in p2) if p2 else None)
