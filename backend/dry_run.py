"""Run the tracker once against the live feeds without publishing or alerting, then print the current-conditions fields. For source-probe.yml."""
import json
import os

os.environ.update(OUT_DIR=os.environ.get("OUT_DIR", "/tmp/dry"), TELEGRAM_BOT_TOKEN="", TELEGRAM_CHAT_ID="", ANTHROPIC_API_KEY="")

import monitor  # noqa: E402

monitor.main()
s = json.load(open(monitor.STATUS_FILE))
for k in ("generated_at", "status", "headline", "now", "now_night", "bluff_blocked", "sky", "water", "hmb", "nearby", "winter_today", "south_today"):
    print("FIELD", k, json.dumps(s.get(k), ensure_ascii=False))
print("FIELD fog_frames", [{**f, "grid": len(f["grid"].split(";"))} for f in s.get("fog_frames") or []])
