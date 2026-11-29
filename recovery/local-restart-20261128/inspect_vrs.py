"""Print streams, durations and metadata for Aria VRS files (read-only).

usage: python -I inspect_vrs.py <file.vrs> [<file.vrs> ...]
"""
import json
import sys

from projectaria_tools.core import data_provider
from projectaria_tools.core.stream_id import StreamId
from projectaria_tools.core.sensor_data import TimeDomain

NEEDED = {"371-1": "handtracking (stage A)", "371-3": "vio_high_frequency (stage A)",
          "214-1": "camera-rgb (stage A')"}

for path in sys.argv[1:]:
    print(f"=== {path.rsplit('/', 1)[-1]}")
    dp = data_provider.create_vrs_data_provider(path)
    if dp is None:
        print("   could not open")
        continue
    try:
        md = dp.get_metadata()
        fields = {}
        for k in ("device_serial", "recording_profile", "shared_session_id", "filename",
                  "time_sync_mode", "device_id", "start_time_epoch_sec", "end_time_epoch_sec"):
            if hasattr(md, k):
                fields[k] = getattr(md, k)
        print("   metadata:", json.dumps(fields, default=str))
    except Exception as ex:  # metadata layout differs across Gen1/Gen2 builds
        print("   metadata: n/a", ex)
    try:
        print("   device:", dp.get_device_version())
    except Exception:
        pass
    have = {}
    for sid in dp.get_all_streams():
        s = str(sid)
        n = dp.get_num_data(sid)
        label = dp.get_label_from_stream_id(sid)
        t0 = dp.get_first_time_ns(sid, TimeDomain.DEVICE_TIME)
        t1 = dp.get_last_time_ns(sid, TimeDomain.DEVICE_TIME)
        dur = (t1 - t0) * 1e-9
        have[s] = (label, n, dur)
    for s, (label, n, dur) in sorted(have.items()):
        tag = f"  <- {NEEDED[s]}" if s in NEEDED else ""
        print(f"   {s:7s} {label:28s} n={n:7d}  {dur:6.1f}s  {n / dur if dur > 0 else 0:7.1f}Hz{tag}")
    missing = [f"{s} {NEEDED[s]}" for s in NEEDED if s not in have]
    print("   MISSING:", missing if missing else "none")
