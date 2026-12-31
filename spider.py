#!/usr/bin/env python3
"""Anansi spider: reasoning core + graph tools.
Backends: --backend mlx (Ian's MacBook, Cale 5.9B MLX core)
          --backend endpoint (any OpenAI-compatible local server, e.g. llama.cpp)
          --backend dry (tool protocol test, no model)
"""
import argparse, json, re, sys
from anansi import Anansi

SYSTEM = """You are Anansi, a spider reasoning over Wikipedia's link graph.
You cannot rely on memorized facts. Walk the web instead.
Tools (reply with exactly one per turn):
  SEARCH <query>          find entry nodes
  NEIGHBORS <title>       out-links of a node
  READ <title>            lead paragraph of a node
  PATH <title A> | <title B>
  ANSWER <text with node citations like [Aphantasia]>
Think briefly, then emit one tool line. Max 12 steps. If the web does not contain the answer, ANSWER: I don't know."""

class Web:
    def __init__(self):
        self.a = Anansi()
        try:
            d = json.load(open('demo_slice.json'))
            self.extracts = {n['title']: n['extract'] for n in d['nodes']}
        except FileNotFoundError:
            self.extracts = {}
    def search(self, q):
        # semantic entry via slice embeddings if available
        try:
            import numpy as np
            from llama_cpp import Llama
            if not hasattr(self, '_emb'):
                self._emb = np.load('slice_emb.npy')
                self._titles = json.load(open('slice_titles.json'))
                self._llm = Llama(model_path='nomic-embed.Q4_K_M.gguf', embedding=True, n_ctx=2048, n_threads=4, verbose=False)
            r = self._llm.create_embedding(['search_query: ' + q])
            e = np.array(r['data'][0]['embedding']); e /= np.linalg.norm(e)
            top = np.argsort(-(self._emb @ e))[:8]
            return [f'{self._titles[i]} ({float(self._emb[i]@e):.2f})' for i in top]
        except Exception:
            pass
        q = q.lower()
        hits = []
        for i in range(self.a.N):
            t = self.a.title(i)
            if q in t.lower(): hits.append(t)
            if len(hits) >= 10: break
        return hits or ['(no title hits)']
    def neighbors(self, title):
        i = self.a.find(title)
        if i is None: return f'node not found: {title}'
        ids, n = self.a.neighbors(i, 'out', 25)
        return f'{title} -> ' + ', '.join(self.a.title(int(x)) for x in ids) + f' ({n} total)'
    def read(self, title):
        return self.extracts.get(title, '(no extract in slice; use NEIGHBORS)')
    def path(self, a, b):
        ia, ib = self.a.find(a.strip()), self.a.find(b.strip())
        if ia is None or ib is None: return 'endpoint not found'
        p = self.a.path(ia, ib)
        return ' -> '.join(self.a.title(x) for x in p) if p else 'no path within 6 hops'
    def dispatch(self, line):
        line = line.strip()
        for cmd in ('SEARCH','NEIGHBORS','READ','PATH','ANSWER'):
            if line.upper().startswith(cmd):
                arg = line[len(cmd):].strip()
                if cmd == 'SEARCH': return '\n'.join(self.search(arg))
                if cmd == 'NEIGHBORS': return self.neighbors(arg)
                if cmd == 'READ': return self.read(arg)
                if cmd == 'PATH':
                    a, _, b = arg.partition('|'); return self.path(a, b)
                if cmd == 'ANSWER': return None
        return '(unparsed tool line; emit SEARCH/NEIGHBORS/READ/PATH/ANSWER)'

def run(generate, question, max_steps=12):
    web = Web()
    transcript = [{'role':'system','content':SYSTEM},{'role':'user','content':question+' /no_think'}]
    for step in range(max_steps):
        reply = re.sub(r'<think>.*?</think>', '', generate(transcript), flags=re.S).strip()
        print(f'\n[spider {step}] {reply.strip()[:400]}')
        tool_line = next((l for l in reply.splitlines() if re.match(r'\s*(SEARCH|NEIGHBORS|READ|PATH|ANSWER)\b', l, re.I)), reply)
        result = web.dispatch(tool_line)
        if result is None: return tool_line
        print(f'[web] {result[:400]}')
        transcript.append({'role':'assistant','content':reply})
        transcript.append({'role':'user','content':f'TOOL RESULT:\n{result}'})
    return 'ANSWER: step limit reached'

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', default='dry', choices=['dry','mlx','endpoint','gguf'])
    ap.add_argument('--model', default='parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX')
    ap.add_argument('--endpoint', default='http://127.0.0.1:8080/v1/chat/completions')
    ap.add_argument('question')
    args = ap.parse_args()
    if args.backend == 'dry':
        script = iter(['SEARCH aphantasia','NEIGHBORS Aphantasia','PATH Aphantasia | Edmund Husserl',
                       'ANSWER Aphantasia connects to Husserl via [Epistemology]: Aphantasia -> Epistemology -> Edmund Husserl.'])
        gen = lambda t: next(script)
    elif args.backend == 'mlx':
        from mlx_lm import load, generate as mlx_generate
        model, tok = load(args.model)
        def gen(t):
            prompt = tok.apply_chat_template(t, tokenize=False, add_generation_prompt=True)
            return mlx_generate(model, tok, prompt=prompt, max_tokens=300)
    elif args.backend == 'gguf':
        from llama_cpp import Llama
        llm = Llama(model_path=args.model, n_ctx=8192, n_threads=4, verbose=False)
        def gen(t):
            r = llm.create_chat_completion(t, temperature=0.2, max_tokens=300)
            return r['choices'][0]['message']['content']
    else:
        import urllib.request
        def gen(t):
            req = urllib.request.Request(args.endpoint, data=json.dumps(
                {'messages':t,'temperature':0.2,'max_tokens':300}).encode(),
                headers={'Content-Type':'application/json'})
            return json.load(urllib.request.urlopen(req))['choices'][0]['message']['content']
    print(run(gen, args.question))
