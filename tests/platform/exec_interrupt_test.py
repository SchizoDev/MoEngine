"""The replacement process handles Ctrl+C and returns its own exit status after cleanup."""
import os
import signal
import subprocess
import sys


def main(binary):
    child = """
import sys, time
try:
    print('ready', flush=True)
    while True:
        time.sleep(0.1)
except KeyboardInterrupt:
    time.sleep(0.3)
    sys.exit(7)
"""
    proc = subprocess.Popen([binary, "--exec", sys.executable, "-c", child], stdout=subprocess.PIPE)
    try:
        assert proc.stdout.readline().strip() == b"ready"
        os.kill(proc.pid, signal.SIGINT)
        status = proc.wait(timeout=10)
        assert status == 7, f"replacement exit status: expected 7, got {status}"
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()


if __name__ == "__main__":
    main(sys.argv[1])
