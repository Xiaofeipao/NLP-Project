from pathlib import Path
import json
import shutil
import sys
import torch

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root),str(root/'01_baseline')]
from engine.study import assess, development, winner
from engine.protocol import digest
folder = Path(__file__).resolve().parent
expected = json.loads((folder/'selection.json').read_bytes())
work = root/'outputs/model_selection'
shutil.copytree(folder/'data',work/'data',dirs_exist_ok=True)
scores = {}
torch.set_num_threads(2)
torch.set_float32_matmul_precision('high')
for family, checkpoint in [('flan_t5_base',root/'01_baseline/checkpoint'),('bart_base',folder/'bart_base')]:
    sha = digest(checkpoint/'model.safetensors')
    assert sha == expected['scores'][family]['weights']
    scores[family] = development(assess(work,checkpoint,sha,family,[('dev',False)])['dev'])
print(scores, winner(scores))
assert winner(scores) == expected['primary_model']
