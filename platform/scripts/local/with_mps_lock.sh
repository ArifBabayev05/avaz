#!/bin/zsh
# Run a command while holding the machine-wide Apple-GPU (MPS) lock: only one Chatterbox/VoxCPM synthesis or
# training job at a time on this 16 GB Mac (parallel jobs swap and stall everything). Usage: with_mps_lock.sh cmd args...
# Re-entrant: the holder exports AZCALL_MPS_LOCK_HELD=<its pid>, so nested calls (e.g. with_mps_lock.sh tts_say.sh,
# which locks again inside) run immediately instead of deadlocking. A stale value (holder gone) is ignored.
if [ -n "$AZCALL_MPS_LOCK_HELD" ] && [ "$AZCALL_MPS_LOCK_HELD" != "1" ] && kill -0 "$AZCALL_MPS_LOCK_HELD" 2>/dev/null; then exec "$@"; fi
unset AZCALL_MPS_LOCK_HELD
exec python3 - "$@" <<'PY'
import fcntl, os, subprocess, sys, time
f = open("/tmp/azcall-mps.lock", "w")
t = time.time()
try:
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    print("[mps-lock] waiting for another GPU job ...", file=sys.stderr, flush=True)
    fcntl.flock(f, fcntl.LOCK_EX)
    print(f"[mps-lock] waited {time.time() - t:.0f} s", file=sys.stderr, flush=True)
sys.exit(subprocess.call(sys.argv[1:], env={**os.environ, "AZCALL_MPS_LOCK_HELD": str(os.getpid())}))
PY
