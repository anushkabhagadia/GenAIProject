"""Reproducible, blinded reviewer allocation for HSO Eval 3 (standard library only)."""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

SYSTEMS = {'full': (17,16,7), 'plain_rag': (16,17,7), 'plain_llm': (17,17,6)}
LABEL = 'supported(y/n/partial)'

def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows, fields):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def allocate(n, targets):
    raw = [n*t/40 for t in targets]
    counts = [int(v) for v in raw]
    for i in sorted(range(3), key=lambda i: (-(raw[i]-counts[i]), i))[:n-sum(counts)]:
        counts[i] += 1
    return counts

def sample(rows, seed=42):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for i, row in enumerate(rows, 1):
        if not {'question_id','system','sentence'} <= row.keys():
            raise ValueError('Expected question_id, system, sentence columns')
        if row['system'] not in SYSTEMS:
            raise ValueError('Unexpected system: '+row['system'])
        if row['sentence'].strip():
            buckets[row['system']].append(dict(row, row_id=f's{i:06d}'))
    selected = []; stats = {}
    for system, targets in SYSTEMS.items():
        pool = buckets[system]; n = min(40,len(pool))
        groups = defaultdict(list)
        for row in pool: groups[row['question_id']].append(row)
        questions = sorted(groups); rng.shuffle(questions)
        chosen = [rng.choice(groups[q]) for q in questions[:n]]
        ids = {r['row_id'] for r in chosen}
        chosen += rng.sample([r for r in pool if r['row_id'] not in ids], n-len(chosen))
        rng.shuffle(chosen)
        a,b,c = allocate(n,targets)
        for group, subset in [('afeefah',chosen[:a]),('anushka',chosen[a:a+b]),('both',chosen[a+b:])]:
            selected.extend(dict(r, assignment=group) for r in subset)
        stats[system] = dict(available=len(pool), sampled=n, afeefah_only=a, anushka_only=b, both=c, questions=len({r['question_id'] for r in chosen}))
    return selected, stats

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sheet',type=Path); p.add_argument('questions',type=Path,help='Frozen test_questions.jsonl'); p.add_argument('output',type=Path); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); rows=read_csv(a.sheet)
    if not rows: p.error('Input sheet is empty')
    questions={}
    for line in a.questions.read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        q=json.loads(line)
        if q['id'] in questions: p.error('Duplicate question ID: '+q['id'])
        questions[q['id']]=q
    selected,stats=sample(rows,a.seed)
    for r in selected:
        q=questions.get(r['question_id'])
        if q is None: p.error('Unknown question ID: '+r['question_id'])
        r.update(question=q['question'], product_id=q['product_id'])
    a.output.mkdir(parents=True,exist_ok=False)
    fields=list(dict.fromkeys(['row_id','assignment','product_id','question']+list(rows[0])))
    write_csv(a.output/'sample_key.csv',selected,fields)
    # Preserve reference evidence; system identity and assignment stay in the key.
    blind=['row_id','question_id','product_id','question','sentence','cited_review_text',LABEL,'notes']
    rng=random.Random(a.seed)
    for who in ('afeefah','anushka'):
        subset=[dict(r, **{LABEL:'','notes':''}) for r in selected if r['assignment'] in (who,'both')]
        rng.shuffle(subset); write_csv(a.output/f'{who}_labels.csv',subset,blind)
    report={'seed':a.seed,'systems':stats,'unique_rows':len(selected),'reviewer_rows':{w:sum(r['assignment'] in (w,'both') for r in selected) for w in ('afeefah','anushka')}}
    (a.output/'sampling_summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
