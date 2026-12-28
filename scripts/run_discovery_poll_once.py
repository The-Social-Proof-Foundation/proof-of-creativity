#!/usr/bin/env python3
"""One-shot discovery scheduler poll (for E2E / ops).

`--dry-run` lists and ranks every enabled seed source and prints what each would keep, by media
type and rights class, without writing to the database or downloading any media.
"""

from __future__ import annotations

import json
import sys

from dotenv import load_dotenv

load_dotenv()


def main() -> int:
    from app.discovery.scheduler import DiscoveryScheduler

    if "--dry-run" in sys.argv[1:]:
        print(json.dumps(DiscoveryScheduler().dry_run(), indent=2))
        return 0
    stats = DiscoveryScheduler().poll_once()
    print(json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
