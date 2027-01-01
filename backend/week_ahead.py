"""Week-ahead step of the tracker run. Separate from monitor.py so that a slow or broken download can never stop the
15-minute update: the workflow lets this step fail and gives it a time limit."""
import os

from waddell import week

OUT = os.environ.get("OUT_DIR", "public")

if __name__ == "__main__":
    got = week.update(os.path.join(OUT, "week.json"), os.path.join(OUT, "history"))
    print("Week ahead: nothing to fetch" if not got else f"Week ahead: {got['run']} " + " ".join(f"{d['date'][5:]} {d['chance_pct']}%" for d in got["days"]))
