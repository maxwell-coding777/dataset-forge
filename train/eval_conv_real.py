import sys, torch, numpy as np
from PIL import Image, ImageDraw
W = sys.argv[1] if len(sys.argv) > 1 else 'models/convdet_v1.pt'; OUTPNG = sys.argv[2] if len(sys.argv) > 2 else 'eval_convdet.png'
sys.argv = [sys.argv[0], '1', '_tmp']
import train_convdet as T
from convdet import ConvDet, decode
import convdet_v2
from torchvision.ops import box_iou
V2 = 'v2' in W
m = convdet_v2.ConvDetV2() if V2 else ConvDet(); m.load_state_dict(torch.load(W)); m.eval()
if V2: decode = convdet_v2.decode
x, gts = T.load_real()
with torch.no_grad(): preds = decode(m(x), conf=0.01, iou=0.7)
print('AP50 %.3f' % T.ap_at(preds, gts, 0.5)); found = 0; tiles = []
for k, ((b, s), g) in enumerate(zip(preds, gts)):
    i = int(s.argmax()); iou = float(box_iou(b[i:i+1], g).max()); found += s[i] >= 0.25 and iou >= 0.5
    print(f'   image {k+1} : meilleure conf {s[i]:.2f}, IoU {iou:.2f}')
    im = Image.fromarray((x[k, 0].numpy() * 255).astype('uint8')).convert('RGB').resize((320, 240), Image.NEAREST); d = ImageDraw.Draw(im)
    for gg in g: d.rectangle([v*2 for v in gg.tolist()], outline=(0, 255, 0), width=2)
    for bb, ss in zip(b, s):
        if ss >= 0.25: d.rectangle([v*2 for v in bb.tolist()], outline=(255, 50, 50), width=2); d.text((bb[0]*2+2, bb[1]*2+2), f'{ss:.2f}', fill=(255, 255, 0))
    d.text((3, 3), str(k+1), fill=(255, 255, 0)); tiles.append(im)
print('trouvés', found, '/8')
sh = Image.new('RGB', (1280, 480))
for k, t in enumerate(tiles): sh.paste(t, ((k % 4) * 320, (k // 4) * 240))
sh.save(OUTPNG)
