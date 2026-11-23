"""usage : export_convdet.py <state_dict ou 'init'> <sortie.pt2>"""
import sys, collections, torch
from convdet import ConvDet, fuse
m = ConvDet()
if sys.argv[1] != 'init': m.load_state_dict(torch.load(sys.argv[1]))
m = fuse(m.eval())
for p in m.parameters(): p.requires_grad_(False)
x = torch.rand(1, 1, 120, 160)
ep = torch.export.export(m, (x,))
torch.export.save(ep, sys.argv[2])
ops = collections.Counter(str(n.target) for n in ep.graph.nodes if n.op == 'call_function')
print(dict(ops))
y = torch.export.load(sys.argv[2]).module()(x); print('sortie', tuple(y.shape), 'écart', (y - m(x)).abs().max().item(),
      'params', sum(p.numel() for p in m.parameters()))
