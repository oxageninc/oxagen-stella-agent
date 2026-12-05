"""A stand-in for `oxagen hook`. Behavior comes from FAKE_OXAGEN_* variables.

FAKE_OXAGEN_LOG     file that receives one JSON line per call: {"argv": [...], "stdin": "..."}
FAKE_OXAGEN_STDOUT  text to print (default `{}`)
FAKE_OXAGEN_STDERR  text to write to stderr
FAKE_OXAGEN_EXIT    exit code (default 0)
FAKE_OXAGEN_SLEEP   seconds to sleep before answering
"""

import json
import os
import sys
import time


def main() -> int:
    stdin_text = sys.stdin.read()
    log = os.environ.get("FAKE_OXAGEN_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"argv": sys.argv[1:], "stdin": stdin_text}) + "\n")
    time.sleep(float(os.environ.get("FAKE_OXAGEN_SLEEP", "0")))
    sys.stderr.write(os.environ.get("FAKE_OXAGEN_STDERR", ""))
    sys.stdout.write(os.environ.get("FAKE_OXAGEN_STDOUT", "{}"))
    return int(os.environ.get("FAKE_OXAGEN_EXIT", "0"))


if __name__ == "__main__":
    sys.exit(main())
