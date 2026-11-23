"""Export ConvDetV2 : fusion des branches (reparam) puis torch.export. usage : export_v2.py <best.pt|init> <sortie.pt2>"""
import sys, collections, torch
from convdet_v2 import ConvDetV2
m = ConvDetV2()
if sys.argv[1] != 'init': m.load_state_dict(torch.load(sys.argv[1]))
m.eval(); x = torch.rand(1, 1, 120, 160)
with torch.no_grad(): y0 = m(x)
m.reparam()
for p in m.parameters(): p.requires_grad_(False)
ep = torch.export.export(m, (x,)); torch.export.save(ep, sys.argv[2])
print(dict(collections.Counter(str(n.target) for n in ep.graph.nodes if n.op == 'call_function')))
y = torch.export.load(sys.argv[2]).module()(x)
print('sortie', tuple(y.shape), 'écart / modèle entraîné', (y - y0).abs().max().item(), 'params', sum(p.numel() for p in m.parameters()))
