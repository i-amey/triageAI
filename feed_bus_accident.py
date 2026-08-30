"""
Live input feeder -- replays the bus-accident mass-casualty scenario into
the dashboard's live queue, one patient at a time, exactly as they would
arrive at the ED door.

The dashboard (app.py) polls data/live_feed.jsonl every couple of seconds
and scores every new arrival through score_real_patient() the moment it
appears -- so with `streamlit run app.py` open in one terminal and this
script running in another, you watch the surge build up live.

Timestamps carry SCENARIO time (feed start + arrival_min minutes), not
wall-clock replay time, so the dashboard's queue simulation reproduces
the exact waits/breaches of the validated batch scenario
(engine/bus_accident_scenario.py) no matter how fast the replay runs.

Usage:
  python feed_bus_accident.py              # clear feed, replay at 5 s per scenario minute
  python feed_bus_accident.py --speed 2    # faster replay (2 s per scenario minute)
  python feed_bus_accident.py --instant    # all 10 arrivals at once
  python feed_bus_accident.py --keep       # append to the feed without clearing it
"""

import argparse
import datetime
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine.bus_accident_scenario import BUS_ACCIDENT_PATIENTS

FEED_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "live_feed.jsonl")


def main():
    ap = argparse.ArgumentParser(description="Stream the bus-accident scenario into the live dashboard queue.")
    ap.add_argument("--speed", type=float, default=5.0,
                    help="real seconds per scenario minute (default 5.0 -> full surge in ~35 s)")
    ap.add_argument("--instant", action="store_true", help="emit all arrivals immediately")
    ap.add_argument("--keep", action="store_true", help="append without clearing the existing feed")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(FEED_PATH), exist_ok=True)
    if not args.keep:
        open(FEED_PATH, "w").close()
        print(f"cleared {FEED_PATH}")

    start = datetime.datetime.now()
    patients = sorted(BUS_ACCIDENT_PATIENTS, key=lambda p: p["arrival_min"])
    print(f"streaming {len(patients)} arrivals "
          f"({'instant' if args.instant else f'{args.speed:g} s per scenario minute'}) -- "
          f"watch them appear in the dashboard\n")

    t0 = time.monotonic()
    for p in patients:
        if not args.instant:
            delay = p["arrival_min"] * args.speed - (time.monotonic() - t0)
            if delay > 0:
                time.sleep(delay)
        rec = dict(p)
        rec["arrived_at"] = (start + datetime.timedelta(minutes=p["arrival_min"])).isoformat()
        with open(FEED_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        print(f"  [{datetime.datetime.now():%H:%M:%S}] {rec['patient_id']:14} arrived "
              f"(scenario minute {p['arrival_min']})  -- {p['note'][:60]}")

    print(f"\ndone -- {len(patients)} patients in the feed. The dashboard scores each arrival live.")


if __name__ == "__main__":
    main()
