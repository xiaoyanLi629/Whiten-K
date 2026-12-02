# jobq.py JOBFILE NPAR : runs each line of JOBFILE as a shell command, at most NPAR at a time; a lock file per command stops duplicates
import hashlib, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
LOCKS = '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim/logs/locks'
os.makedirs(LOCKS, exist_ok=True)
lines = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
npar = int(sys.argv[2])
def run(cmd):
    lk = os.path.join(LOCKS, hashlib.md5(cmd.encode()).hexdigest())
    try:
        fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError:
        print('[%s] skip (lock exists) :: %s' % (time.strftime('%H:%M:%S'), cmd[100:200]), flush=True)
        return 0
    t0 = time.time()
    rc = subprocess.call(cmd, shell=True)
    print('[%s] rc=%d %.0fs :: %s' % (time.strftime('%H:%M:%S'), rc, time.time() - t0, cmd[100:230]), flush=True)
    if rc != 0:
        try: os.remove(lk)
        except OSError: pass
    return rc
with ThreadPoolExecutor(max_workers=npar) as ex:
    rcs = list(ex.map(run, lines))
print('QUEUE_DONE failures=%d of %d' % (sum(1 for r in rcs if r), len(rcs)), flush=True)
