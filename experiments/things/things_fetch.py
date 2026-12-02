# -*- coding: utf-8 -*-
"""things_fetch.py (2026-11-29)

Download the CNeuroMod-THINGS image-level beta files (MNI152NLin2009cAsym, z-scored) and the small side files from the
public CONP mirror, with resumable 16 MiB range requests (6 connections), and verify each file against the MD5 that is
part of its git-annex key.  The server region cannot reach this mirror at a usable speed, so the files are staged in a
session-temporary directory on this machine, parcellated to Schaefer-1000 there (things_parcellate.py) and then deleted;
only the parcellated arrays are copied to the server.

usage: python3 -I things_fetch.py STAGE_DIR KEYS_TSV SUBJECT [SUBJECT ...]
"""
import hashlib
import json
import os
import re
import sys
import threading
import time
import concurrent.futures as cf

import requests

BASE = "https://sftp.conp.ca/users/cneuromod/ria-conp/48d/b661d-fcef-44ba-a2bc-4bb04f8fd3d5/annex/objects/"
CH = 16 * 1024 * 1024
CONC = 6
_tl = threading.local()


def log(msg):
    print(time.strftime('%m-%d %H:%M:%S') + ' ' + msg, flush=True)


def sess():
    if not hasattr(_tl, 's'):
        _tl.s = requests.Session()
    return _tl.s


def md5_of_key(key):
    m = re.search(r'--([0-9a-f]{32})', key)
    return m.group(1) if m else None


def file_md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(url, size, dest, md5):
    ok_mark = dest + '.ok'
    if os.path.exists(ok_mark) and os.path.exists(dest) and os.path.getsize(dest) == size:
        log('already verified: %s' % os.path.basename(dest))
        return
    state_path = dest + '.state.json'
    done = set()
    if os.path.exists(state_path) and os.path.exists(dest) and os.path.getsize(dest) == size:
        done = set(json.load(open(state_path)))
    else:
        with open(dest, 'wb') as f:
            f.truncate(size)
    n = (size + CH - 1) // CH
    todo = [i for i in range(n) if i not in done]
    log('%s: %d chunks, %d to do (%.2f GB)' % (os.path.basename(dest), n, len(todo), size / 1e9))
    fd = os.open(dest, os.O_RDWR)
    t0 = time.time()
    got = [0]
    lock = threading.Lock()

    def work(i):
        s = i * CH
        e = min(size, s + CH) - 1
        last = ''
        for attempt in range(10):
            try:
                r = sess().get(url, headers={'Range': 'bytes=%d-%d' % (s, e)}, timeout=(20, 90))
                if r.status_code == 206 and len(r.content) == e - s + 1:
                    os.pwrite(fd, r.content, s)
                    return i, e - s + 1
                last = 'http %s len %d' % (r.status_code, len(r.content))
                ra = r.headers.get('Retry-After')
                if ra and ra.isdigit():
                    time.sleep(min(120, int(ra)))
            except Exception as ex:
                last = repr(ex)[:120]
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError('chunk %d failed: %s' % (i, last))

    last_log = time.time()
    with cf.ThreadPoolExecutor(CONC) as ex:
        futs = [ex.submit(work, i) for i in todo]
        for k, fu in enumerate(cf.as_completed(futs)):
            i, nb = fu.result()
            with lock:
                done.add(i)
                got[0] += nb
            if time.time() - last_log > 30:
                last_log = time.time()
                json.dump(sorted(done), open(state_path, 'w'))
                el = time.time() - t0
                log('  %s %5.1f%%  %.1f MB/s  eta %.0f min' % (os.path.basename(dest)[:40], 100 * len(done) / n,
                                                               got[0] / 1e6 / el, (len(todo) - k - 1) * CH / (got[0] / el + 1) / 60))
    os.close(fd)
    json.dump(sorted(done), open(state_path, 'w'))
    h = file_md5(dest)
    if md5 and h != md5:
        raise RuntimeError('MD5 mismatch for %s: %s != %s' % (dest, h, md5))
    open(ok_mark, 'w').write(h + '\n')
    log('verified %s md5 %s in %.0f s total' % (os.path.basename(dest), h[:8], time.time() - t0))


def main():
    stage, keys_tsv = sys.argv[1], sys.argv[2]
    subs = sys.argv[3:]
    os.makedirs(stage, exist_ok=True)
    rows = [l.rstrip('\n').split('\t') for l in open(keys_tsv) if l.strip()]
    for sub in subs:
        want = [r for r in rows if r[0].startswith('sub-%s/' % sub) and len(r) == 4 and (
            'imageBetas' in r[0] or 'noiseCeilings' in r[0] or 'sparse_design' in r[0] or r[0].endswith('desc-union_mask.nii')
            or r[0].endswith('desc-unionNonNaN_mask.nii'))]
        # small files first, the big beta file last
        want.sort(key=lambda r: int(r[1]))
        for r in want:
            dest = os.path.join(stage, os.path.basename(r[0]))
            download(BASE + r[3], int(r[1]), dest, md5_of_key(r[2]))
        log('SUBJECT_%s_DOWNLOADED' % sub)
    log('FETCH_DONE %s' % ' '.join(subs))


if __name__ == '__main__':
    main()
