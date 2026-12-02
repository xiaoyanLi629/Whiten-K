# -*- coding: utf-8 -*-
"""things_features.py (2026-11-29)

Image features for the THINGS experiment (q7), exactly as pre-registered:
  clipL   : CLIP ViT-L/14 image embedding (get_image_features, 768-d, not normalised)
  dinov2L : DINOv2 ViT-L/14, last hidden state after the final layer norm: [CLS (1024) | mean of patch tokens (1024)] = 2048-d
Images are read straight from the password-protected THINGS archive into memory (licence: research and education only,
no reproduction, distribution or modification; the password text is read from the archive's own password_images.txt
statement that the user agreed to on 2026-11-29); no image is written to disk.  Only the feature matrices leave.

usage: python3 -I things_features.py ZIP PARC_DIR OUT_DIR
"""
import io
import os
import sys
import time
import zipfile

import numpy as np
import torch
from PIL import Image
from transformers import BitImageProcessor, CLIPImageProcessor, CLIPModel, Dinov2Model   # explicit classes: the Auto* classes import a timm wrapper that needs a newer timm

ZIP, PARC, OUT = sys.argv[1:4]
PWD = b'things4all'
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(8)
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'


def log(m):
    print(time.strftime('%H:%M:%S') + ' ' + m, flush=True)


names = set()
for s in ('01', '02', '03', '06'):
    names |= set(np.load('%s/sub-%s_things_schaefer1000.npz' % (PARC, s))['names'].tolist())
names = sorted(names)
zf = zipfile.ZipFile(ZIP)
where = {i.filename.rsplit('/', 1)[-1].rsplit('.', 1)[0]: i.filename for i in zf.infolist() if i.filename.lower().endswith(('.jpg', '.jpeg'))}
assert all(n in where for n in names), 'some images are missing from the archive'
log('%d images to encode; device %s' % (len(names), dev))

cp = CLIPImageProcessor.from_pretrained('openai/clip-vit-large-patch14')
cm = CLIPModel.from_pretrained('openai/clip-vit-large-patch14').eval().to(dev)
dp = BitImageProcessor.from_pretrained('facebook/dinov2-large')
dm = Dinov2Model.from_pretrained('facebook/dinov2-large').eval().to(dev)
log('models loaded')

FC, FD = [], []
t0 = time.time()
B = 32
for i in range(0, len(names), B):
    imgs = []
    for n in names[i:i + B]:
        im = Image.open(io.BytesIO(zf.read(where[n], pwd=PWD)))
        imgs.append(im.convert('RGB'))
    with torch.no_grad():
        px = cp(images=imgs, return_tensors='pt')['pixel_values'].to(dev)
        FC.append(cm.get_image_features(pixel_values=px).float().cpu().numpy())
        px = dp(images=imgs, return_tensors='pt')['pixel_values'].to(dev)
        h = dm(pixel_values=px).last_hidden_state
        FD.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy())
    del imgs
    if (i // B) % 10 == 0:
        log('  %d/%d  %.0fs' % (i + B, len(names), time.time() - t0))
FC, FD = np.concatenate(FC), np.concatenate(FD)
assert FC.shape == (len(names), 768) and FD.shape == (len(names), 2048)
assert np.isfinite(FC).all() and np.isfinite(FD).all()
np.savez(OUT + '/clipL.npz', names=np.array(names), X=FC.astype(np.float32))
np.savez(OUT + '/dinov2L.npz', names=np.array(names), X=FD.astype(np.float32))
log('saved clipL %s dinov2L %s; feature std (mean over dims): %.3f / %.3f' % (FC.shape, FD.shape, FC.std(0).mean(), FD.std(0).mean()))
log('FEATURES_DONE')
