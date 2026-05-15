from __future__ import annotations

import os
import time


def main() -> None:
    redis_url = os.getenv("REDIS_URL", "redis://redis:6379/0")
    print(f"worker started; async ingestion queue target is {redis_url}", flush=True)
    print("MVP runs ingestion synchronously in the API process.", flush=True)
    while True:
        time.sleep(60)


if __name__ == "__main__":
    main()
