import csv, json, os, re, time, urllib.request, urllib.error
exec(open('try_embeddings.py').read().split("for f in")[0])

URL = 'https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent'
RULES = ('Answer only from the context, in one sentence, copying values exactly as written. '
         'If the context does not contain the answer, reply NOT_FOUND.')

def ask(prompt):
    body = json.dumps({'systemInstruction': {'parts': [{'text': RULES}]},
                       'contents': [{'parts': [{'text': prompt}]}]}).encode()
    for attempt in range(6):
        req = urllib.request.Request(URL, body, {'Content-Type': 'application/json',
                                                 'x-goog-api-key': os.environ['GEMINI_KEY']})
        try:
            d = json.load(urllib.request.urlopen(req, timeout=60))
            return ''.join(p.get('text', '') for p in d['candidates'][0]['content']['parts']).strip()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 503) or attempt == 5:
                raise
            time.sleep(30)

nums = lambda s: set(re.findall(r'\d[\d,]*(?:\.\d+)?', s))
out = []
for q in csv.DictReader(open('data/unseen_qa_pairs.csv')):
    hits, _ = r.search(q['question'], 3, True, False)
    context = '\n'.join(h['text'] for h in hits)
    a = ask(f"Context:\n{context}\n\nQuestion: {q['question']}")
    out.append({'qid': q['qid'], 'question': q['question'], 'answer': a, 'gold': q['gold_value'],
                'correct': q['gold_value'].lower() in a.lower(),
                'abstained': 'NOT_FOUND' in a,
                'unsupported_number': bool(nums(a) - nums(context + q['question']))})
    time.sleep(5)

n = len(out)
summary = {k: sum(x[k] for x in out) for k in ('correct', 'abstained', 'unsupported_number')} | {'n': n}
json.dump({'summary': summary, 'answers': out}, open('output/llm_answers.json', 'w'), indent=2)
print(summary)
for x in out:
    if not x['correct']:
        print(x['question'], '->', x['answer'], '| expected', x['gold'])
