from pathlib import Path
import csv
import json
import runpy
import sys

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root), str(root/'01_baseline'), str(root/'02_improvements/04_loop_removal')]
for entry in ['04_evaluation/end_to_end/run.py','04_evaluation/repair/run.py','02_improvements/01_prompt_engineering/run.py']:
    runpy.run_path(str(root/entry), run_name='__main__')

def metrics(file):
    return json.loads((root/'outputs'/file).read_text())

end = {r['arm']: r for r in metrics('metrics.json')}
repair = {r['arm']: r for r in metrics('separate/metrics.json')}
wall = metrics('wall_only/metrics.json')
with (root/'04_evaluation/results.csv').open() as stream:
    rows = list(csv.reader(stream))
output = [rows[0]]
for expected, arm in zip(rows[1:], ['plain','wall','soft','gate','loop','wall_both'], strict=True):
    base = 'plain' if arm == 'loop' else arm
    e = wall if arm == 'wall' else end[base]
    r = wall if arm == 'wall' else repair[base]
    opt = 'erased_optimal' if arm in ('loop','wall_both') else 'optimal'
    counts = [r['single'],r['double'],e['end'],e[opt]]
    values = [f'{100*n/d:g}%' for n,d in zip(counts,[200,200,400,400])]
    if arm == 'loop':
        values[:2] = ['N/A','N/A']
    output.append([expected[0], *values])
with (root/'outputs/results.csv').open('w',newline='') as stream:
    csv.writer(stream).writerows(output)
if output != rows:
    raise SystemExit('Metrics differ. Compare outputs/results.csv with 04_evaluation/results.csv.')
print('Verified all six result rows.')
