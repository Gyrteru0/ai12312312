from pathlib import Path
import json,collections,statistics
p=Path('results/gate1.jsonl'); rows=[json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
groups=collections.defaultdict(list)
for r in rows: groups[(r['task'],r['kernel'],r['parameterization'])].append(r['test_rmse'])
for k,v in sorted(groups.items()): print(k, 'mean',statistics.mean(v),'std',statistics.stdev(v) if len(v)>1 else 0,'n',len(v))
