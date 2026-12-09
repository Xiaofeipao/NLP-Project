import hashlib,subprocess,json,torch
from engine import policy
from engine.protocol import ROOT,templates,digest,put

from engine.model import Network
from ppnl.core import Grid,execute,shortest_path,ACTIONS
out=ROOT/'outputs'
cases=[]
for s in ['single_error','double_error']:
 b=(ROOT/'04_evaluation/data'/(s+'_200.jsonl')).read_bytes()
 assert hashlib.sha256(b).hexdigest()==json.loads((ROOT/'04_evaluation/data/hashes.json').read_bytes())[s]
 cases.extend({k:r[k] for k in ['id','grid','candidate']} for r in map(json.loads,b.splitlines()))
grids=[Grid.from_dict(c['grid']) for c in cases]
assert len(cases)==400 and all(not execute(g,c['candidate']).valid for g,c in zip(grids,cases))
from loop_removal import erase
wall=(ROOT/'02_improvements/01_prompt_engineering/V.txt').read_text(encoding='utf8').rstrip('\r\n')
torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
print(torch.cuda.get_device_name(),flush=True)
path=ROOT/'01_baseline/checkpoint'
assert digest(path/'model.safetensors')=='e862b3087a58d8e26be594a016571e51b3712589f54ed454ba72f57592e9c473'
assert digest(ROOT/'02_improvements/01_prompt_engineering/V.txt')=='ec4b2daf97f69886c1ee19637495a602382b1e8f13b3b99389d467f8ce5f23bd'
net=Network(path,'cuda');net.model.eval()
ps=templates();assert ps['V']!=wall;ps['V']=wall
draft=list(map(json.loads,(out/'baseline/draft.jsonl').read_bytes().splitlines()))
assert [r['id'] for r in draft]==[c['id'] for c in cases]
gen=[dict(id=c['id'],grid=c['grid'],candidate=r['plan']) for c,r in zip(cases,draft)]
m={}
for key,batch in [('single',cases[:200]),('double',cases[200:]),('end',gen)]:
 results=policy.run([policy.episode(c,ps,soft_revisit=False,endpoint=False) for c in batch],net.predict,{})
 for r,c in zip(results,batch,strict=True):
  assert r['id']==c['id']
  g=Grid.from_dict(c['grid']);p=r['repaired_path']
  r['success']=r['repair_status'] in policy.DELIVERED and execute(g,p).valid
  r['optimal']=r['success'] and len(p.split())==len(shortest_path(g))
 m[key]=sum(r['success'] for r in results)
 if key=='end':m['optimal']=sum(r['optimal'] for r in results)
 put(out/'wall_only'/(key+'.jsonl'),results,True);print(m,flush=True)
put(out/'wall_only/metrics.json',m)
