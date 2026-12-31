import csv, sys
sys.path.append('src')
from sentence_transformers import SentenceTransformer
from rag import evaluate as ev, retriever as rt

class Embedder:
    model = SentenceTransformer('BAAI/bge-small-en-v1.5')
    def fit(self, texts): return self
    def encode(self, texts): return self.model.encode(list(texts), normalize_embeddings=True)

rt.TfidfEmbedder = Embedder
r = rt.Retriever(ev.ROOT / 'data' / 'raw')
for f in ('qa_pairs', 'unseen_qa_pairs'):
    rows = list(csv.DictReader(open(ev.ROOT / 'data' / f'{f}.csv')))
    s = ev.run(r, rows, True, False)[0]
    print(f, s['recall_at_1'], s['recall_at_3'])
