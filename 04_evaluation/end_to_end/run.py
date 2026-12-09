from importlib import import_module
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
metrics=[]
model='baseline'
path=ROOT/'01_baseline/checkpoint'
assert digest(path/'model.safetensors')=='e862b3087a58d8e26be594a016571e51b3712589f54ed454ba72f57592e9c473'
net=Network(path,'cuda');net.model.eval();pred=net.predict; prompts=templates()
cache={}
envs=[dict(id=c['id'],grid=c['grid']) for c in cases]
direct=policy.run([policy.direct(c,prompts) for c in envs],pred,cache)
gen=[dict(c,candidate=r['plan']) for c,r in zip(envs,direct)]
put(out/model/'draft.jsonl',direct,True)
for arm,soft,gate in import_module('03_combined_improvements.config').ARMS:
 ps=dict(prompts,V=wall) if arm=='wall_both' else prompts
 results=policy.run([policy.episode(c,ps,soft_revisit=soft,endpoint=gate) for c in cases+gen],pred,cache)
 ok=[];opt=after=cut=0
 for i,(r,g) in enumerate(zip(results,grids*2,strict=True)):
  p=r['repaired_path'];assert r['id']==cases[i%400]['id']
  r['success']=r['repair_status'] in policy.DELIVERED and execute(g,p).valid
  ok.append(r['success'])
  if i>=400 and ok[-1]:
   q=erase(g,p);assert execute(g,q).valid
   r['erased']=q;L=len(shortest_path(g));opt+=len(p.split())==L;after+=len(q.split())==L;cut+=p!=q
 put(out/model/(arm+'.jsonl'),results,True)
 m=dict(model=model,arm=arm,single=sum(ok[:200]),double=sum(ok[200:400]),end=sum(ok[400:]),optimal=opt,erased_optimal=after,shortened=cut)
 metrics.append(m);put(out/'metrics.json',metrics);print(m,flush=True)
if model=='baseline':del net,pred;torch.cuda.empty_cache()
