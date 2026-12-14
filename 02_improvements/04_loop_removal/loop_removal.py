# 从 ppnl.core 导入 ACTIONS，供当前模块使用。
from ppnl.core import ACTIONS

# 定义 erase 函数：封装当前模块的一个处理步骤。
def erase(g,p):
 # 将 cells 设为 [g.start];a=[]。
 cells=[g.start];a=[]
 # 按 t in p.split() 遍历，逐项执行下面的代码。
 for t in p.split():
  # 将 d 设为 ACTIONS[t];q=tuple(x+y for x,y in zip(cells[-1],d))。
  d=ACTIONS[t];q=tuple(x+y for x,y in zip(cells[-1],d))
  # 检查条件 q in cells，成立时进入下面的分支。
  if q in cells:
   # 将 i 设为 cells.index(q);del cells[i+1:];del a[i:]。
   i=cells.index(q);del cells[i+1:];del a[i:]
  # 执行前面条件均不成立时的分支。
  else:cells.append(q);a.append(t)
 # 把 ' '.join(a) 作为当前函数的结果返回。
 return ' '.join(a)
