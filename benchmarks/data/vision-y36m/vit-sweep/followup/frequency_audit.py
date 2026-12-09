"""Count ftrace records in the GPU-frequency-only Perfetto captures."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def varint(data, cursor):
    value = shift = 0
    while True:
        part = data[cursor]
        cursor += 1
        value |= (part & 127) << shift
        if part < 128:
            return value, cursor
        shift += 7

def fields(data):
    cursor = 0
    while cursor < len(data):
        tag, cursor = varint(data, cursor)
        wire = tag & 7
        if wire == 0:
            value, cursor = varint(data, cursor)
        else:
            count, cursor = varint(data, cursor) if wire == 2 else ({1: 8, 5: 4}[wire], cursor)
            value = data[cursor:cursor+count]
            cursor += count
        yield tag >> 3, value

def audit():
    data = {"event_filter": "power/gpu_frequency", "traces": {}}
    for path in sorted(HERE.glob("frequency-*.trace")):
        raw = path.read_bytes()
        packets = [p for n, p in fields(raw) if n == 1]  # Trace.packet
        bundles = [b for p in packets for n, b in fields(p) if n == 1]  # TracePacket.ftrace_events
        events = [e for b in bundles for n, e in fields(b) if n == 2]  # FtraceEventBundle.event
        data["traces"][path.name] = {"sha256": hashlib.sha256(raw).hexdigest(), "packets": len(packets),
                                    "ftrace_bundles": len(bundles), "ftrace_events": len(events)}
    (HERE / "frequency-audit.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    audit()
