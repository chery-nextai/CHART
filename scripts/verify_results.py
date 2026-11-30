#!/usr/bin/env python3
"""Recompute the submitted checkpoint statistics without external services."""
from __future__ import annotations
import argparse,csv,json,math,statistics
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
METHODS=['CHART','Coordinate descent','TPE','LLM controller','Random']
BUDGETS=[10,15,20,25,30]
DATASETS=['pharmaceuticals','finance_en','techslides']

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--out',type=Path,default=ROOT/'results/recomputed')
 args=p.parse_args()
 records=ROOT/'results'
 provenance=json.loads((records/'PROVENANCE.json').read_text())
 seeds=set(provenance['paired_seed_order']);assert len(seeds)==20
 rows=list(csv.DictReader((records/'recorded_checkpoints.csv').open(newline='')))
 assert len(rows)==1500,'Unexpected record count'
 values={}
 for row in rows:
  ds,method,budget,seed=row['dataset'],row['method'],int(row['evaluations']),int(row['seed'])
  assert ds in DATASETS and method in METHODS and budget in BUDGETS and seed in seeds
  key=(ds,method,budget,seed)
  assert key not in values,'Duplicate record'
  v=float(row['best_so_far_rds']);assert math.isfinite(v) and 0<=v<=1
  values[key]=v
 for ds in DATASETS:
  for method in METHODS:
   for seed in seeds:
    curve=[values[(ds,method,b,seed)] for b in BUDGETS]
    assert all(x<=y+1e-12 for x,y in zip(curve,curve[1:])),'Best-so-far decreases'
 reference=json.loads((records/'reference_summary.json').read_text())
 def summary(xs):
  sd=statistics.stdev(xs)
  return {'n':len(xs),'mean':statistics.mean(xs),'sd':sd,'se':sd/math.sqrt(len(xs))}
 table=[];macro=[]
 for ds in DATASETS:
  for method in METHODS:
   for budget in BUDGETS:
    stats=summary([values[(ds,method,budget,s)] for s in sorted(seeds)])
    ref=reference['dataset'][ds][method][str(budget)]
    assert abs(stats['mean']-ref['mean'])<1e-12 and abs(stats['sd']-ref['sd'])<1e-12,(ds,method,budget)
    table.append(dict(dataset=ds,method=method,evaluations=budget,**stats))
 for method in METHODS:
  for budget in BUDGETS:
   paired=[statistics.mean(values[(ds,method,budget,s)] for ds in DATASETS) for s in sorted(seeds)]
   stats=summary(paired);ref=reference['macro'][method][str(budget)]
   assert abs(stats['mean']-ref['mean'])<1e-12 and abs(stats['sd']-ref['sd'])<1e-12,(method,budget)
   macro.append(dict(method=method,evaluations=budget,**stats))
 args.out.mkdir(parents=True,exist_ok=True)
 for filename,data in [('dataset_summary.csv',table),('macro_summary.csv',macro)]:
  with (args.out/filename).open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
 lines=['CHART: recorded 20-seed macro-average best-so-far RDS','Means +/- sample standard deviations (n=20); equal domain weight within seed.','']
 lines.append('Method'.ljust(22)+' '.join(f'@{b:<18}' for b in BUDGETS))
 for method in METHODS:
  row=[next(x for x in macro if x['method']==method and x['evaluations']==b) for b in BUDGETS]
  lines.append(method.ljust(22)+' '.join(f"{x['mean']:.6f} +/- {x['sd']:.6f}" for x in row))
 lines+=['','Verification passed: 1,500 recorded checkpoints, 75 dataset-level summaries,','25 paired macro-average summaries, and best-so-far monotonicity.','This checks recorded statistics; it does not rerun online search or judge calls.']
 (args.out/'main_table.txt').write_text('\n'.join(lines)+'\n')
 (args.out/'verification.json').write_text(json.dumps({'status':'PASS','checkpoint_rows':1500,'paired_seeds':20,'dataset_summaries':75,'macro_summaries':25,'tolerance':1e-12,'external_calls':0},indent=2)+'\n')
 print('\n'.join(lines))
if __name__=='__main__':main()
