"""Optional file-lock rendezvous before a queued validation loads its model."""
import os
from pathlib import Path


def lock_path(output):
    output = Path(output).resolve()
    job = output.parent.parent
    return job.parent / ".before_gpu" / job.name / output.parent.name / (output.name + ".lock")


def wait_before_eval(output):
    path = lock_path(output)
    if not path.is_file():
        return
    import fcntl

    with path.open("r", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[BEFORE_GPU] waiting at {path}", flush=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(str(os.getppid()), encoding="utf-8")
            tmp.replace(path.with_suffix(".ready"))
            fcntl.flock(handle, fcntl.LOCK_SH)
            print("[BEFORE_GPU] resumed", flush=True)
