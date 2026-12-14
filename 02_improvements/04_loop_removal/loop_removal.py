from ppnl.core import ACTIONS

# Remove loops from a finished route without changing its endpoint.
def erase(g,p):
 cells=[g.start];a=[]
 for t in p.split():
  d=ACTIONS[t];q=tuple(x+y for x,y in zip(cells[-1],d))
  if q in cells:
   i=cells.index(q);del cells[i+1:];del a[i:]
  else:cells.append(q);a.append(t)
 return ' '.join(a)
