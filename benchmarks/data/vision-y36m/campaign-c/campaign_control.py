"""Process control, airplane-mode/screen state, top/proc snapshots, and thermal gating for Campaign C."""

import json
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[3]

import sys
sys.path.insert(0, str(BENCH))
from run_vision_y36m import adb, shell, thermal, wait_cool, write_json

# A priori background CPU anomaly thresholds (% of total 8-core phone CPU capacity).
# Idle phone under airplane mode + screen off + am kill-all averages ~1-3% (8-core normalized).
# 1 saturated core = 12.5%. Mean > 5.0% (~0.4 core sustained) or 1s-bin max > 15.0% (>1.2 cores) triggers rerun.
BG_MEAN_PCT_THRESHOLD = 5.0
BG_MAX_PCT_THRESHOLD = 15.0


def parse_battery():
    out = shell("dumpsys", "battery")
    info = {}
    for line in out.splitlines():
        line = line.strip()
        if ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if v in ("true", "false"):
                info[k] = v == "true"
            else:
                try:
                    info[k] = int(v)
                except ValueError:
                    info[k] = v
    return {
        "usb_powered": info.get("USB powered"),
        "ac_powered": info.get("AC powered"),
        "wireless_powered": info.get("Wireless powered"),
        "status": info.get("status"),
        "health": info.get("health"),
        "level": info.get("level"),
        "voltage_mv": info.get("voltage"),
        "temperature_tenths_c": info.get("temperature"),
        "charge_counter_uah": info.get("Charge counter"),
    }


def parse_display_state():
    out = shell("dumpsys", "display")
    m_screen = re.search(r"mScreenState=(\w+)", out)
    m_state = re.search(r"mState=(\w+)", out)
    return {
        "mScreenState": m_screen.group(1) if m_screen else None,
        "mState": m_state.group(1) if m_state else None,
    }


def ensure_screen_off():
    state = parse_display_state()
    if state.get("mScreenState") != "OFF" or state.get("mState") != "OFF":
        shell("input", "keyevent", "223")  # KEYCODE_SLEEP
        time.sleep(0.5)
        state = parse_display_state()
    return state


def get_airplane_mode():
    val = shell("settings", "get", "global", "airplane_mode_on").strip()
    return val == "1"


def set_airplane_mode(enable):
    subcmd = "enable" if enable else "disable"
    proc = subprocess.run(
        ["adb", "shell", f"cmd connectivity airplane-mode {subcmd}"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    time.sleep(1.0)
    actual = get_airplane_mode()
    return {
        "requested": subcmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
        "actual_enabled": actual,
        "ok": proc.returncode == 0 and actual == enable,
    }


def get_running_services():
    out = shell("dumpsys", "activity", "services")
    records = [line.strip() for line in out.splitlines() if "ServiceRecord{" in line]
    return {
        "service_record_count": len(records),
        "service_records": records,
    }


def init_campaign_device_state():
    state_file = HERE / "device_state_control.json"
    if state_file.exists():
        data = json.loads(state_file.read_text(encoding="utf-8"))
        # Enforce screen off; keep airplane mode enabled if already enabled or enabled by us
        if not get_airplane_mode():
            set_airplane_mode(True)
        ensure_screen_off()
        return data

    orig_airplane = get_airplane_mode()
    screen = ensure_screen_off()
    if orig_airplane:
        airplane_res = {
            "requested": "unchanged (already enabled)",
            "actual_enabled": True,
            "ok": True,
        }
    else:
        airplane_res = set_airplane_mode(True)
    battery = parse_battery()
    services = get_running_services()
    bg_initial = take_background_snapshot()
    data = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "original_airplane_mode_on": orig_airplane,
        "airplane_enable_result": airplane_res,
        "display_state": screen,
        "battery": battery,
        "thermal": thermal(),
        "clk_tck": int(shell("getconf", "CLK_TCK").strip() or "100"),
        "initial_service_record_count": services["service_record_count"],
        "initial_service_records": services["service_records"],
        "initial_background_snapshot": bg_initial,
        "bg_thresholds": {
            "mean_pct": BG_MEAN_PCT_THRESHOLD,
            "max_pct_ge250ms": BG_MAX_PCT_THRESHOLD,
        },
    }
    write_json(state_file, data)
    return data


def restore_campaign_device_state():
    state_file = HERE / "device_state_control.json"
    if not state_file.exists():
        return None
    data = json.loads(state_file.read_text(encoding="utf-8"))
    orig = data.get("original_airplane_mode_on", False)
    if orig:
        res = {"requested": "unchanged (originally enabled)", "actual_enabled": get_airplane_mode(), "ok": True}
    else:
        res = set_airplane_mode(False)
    data["restored_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    data["airplane_restore_result"] = res
    data["final_battery"] = parse_battery()
    data["final_thermal"] = thermal()
    write_json(state_file, data)
    return res


def am_kill_all():
    shell("am", "kill-all")


def _parse_stat_cpu_line(line):
    nums = [int(x) for x in line.split()[1:9]]  # user nice system idle iowait irq softirq steal
    total = sum(nums)
    idle_all = nums[3] + nums[4]  # idle + iowait
    busy = total - idle_all
    return total, busy, nums


def take_background_snapshot():
    # Single adb round-trip capturing /proc/stat (t0), top -b -n 1, /proc/loadavg, /proc/stat (t1 after ~0.5s)
    script = (
        "head -n 1 /proc/stat; "
        "cat /proc/loadavg; "
        "top -b -n 1; "
        "sleep 0.5; "
        "echo '---STAT1---'; "
        "head -n 1 /proc/stat"
    )
    out = subprocess.check_output(["adb", "shell", script], encoding="utf-8", errors="replace")
    lines = out.splitlines()
    stat0_line = next(l for l in lines if l.startswith("cpu "))
    stat1_idx = next(i for i, l in enumerate(lines) if l == "---STAT1---")
    stat1_line = next(l for l in lines[stat1_idx + 1 :] if l.startswith("cpu "))
    loadavg = lines[1].strip()

    t0_tot, t0_busy, _ = _parse_stat_cpu_line(stat0_line)
    t1_tot, t1_busy, _ = _parse_stat_cpu_line(stat1_line)
    dt_tot = max(1, t1_tot - t0_tot)
    total_cpu_pct = 100.0 * (t1_busy - t0_busy) / dt_tot

    # Parse top -b -n 1 process table excluding our snapshot command itself (top, sh, sleep, head, cat)
    header_idx = next((i for i, l in enumerate(lines) if re.match(r"^\s*PID\s+USER\s+", l)), None)
    top_procs = []
    if header_idx is not None:
        for l in lines[header_idx + 1 : stat1_idx]:
            parts = l.split(None, 11)
            if len(parts) < 12:
                continue
            args_str = parts[11]
            # Exclude our snapshot wrapper and top itself
            if parts[11].startswith(("top -b", "sleep 0.5")) or "head -n 1 /proc/stat" in args_str:
                continue
            try:
                cpu_pct = float(parts[8])
                mem_pct = float(parts[9])
            except ValueError:
                continue
            top_procs.append({
                "pid": int(parts[0]),
                "user": parts[1],
                "cpu_pct_single_core": cpu_pct,
                "mem_pct": mem_pct,
                "time": parts[10],
                "args": args_str,
            })
            if len(top_procs) >= 10:
                break

    return {
        "loadavg": loadavg,
        "proc_stat_cpu_pct": total_cpu_pct,
        "proc_stat_busy_jiffies": t1_busy - t0_busy,
        "proc_stat_total_jiffies": t1_tot - t0_tot,
        "top_10_other_processes": top_procs,
    }


def prepare_for_run(cooldown=20, max_start_c=38):
    am_kill_all()
    ensure_screen_off()
    therm_before = wait_cool(cooldown, max_start_c)
    bat_before = parse_battery()
    bg_before = take_background_snapshot()
    return {
        "thermal_before": therm_before,
        "battery_before": bat_before,
        "bg_before": bg_before,
        "screen_before": parse_display_state(),
    }


def finish_run_snapshot():
    return {
        "thermal_after": thermal(),
        "battery_after": parse_battery(),
        "bg_after": take_background_snapshot(),
    }


def is_bg_anomaly(row):
    bg = row.get("bg_during")
    if not bg:
        return False
    mean_pct = bg.get("bg_cpu_mean_pct", 0.0)
    max_pct = bg.get("bg_cpu_max_pct_ge250ms")
    if max_pct is None:
        max_pct = bg.get("bg_cpu_max_pct_all", 0.0)
    return mean_pct > BG_MEAN_PCT_THRESHOLD or max_pct > BG_MAX_PCT_THRESHOLD


def record_anomaly_file(raw_dir, label, suffix="-anomaly1"):
    for ext in (".json", ".log", "-counters.csv", ".npy"):
        src = raw_dir / f"{label}{ext}"
        if src.exists():
            dst = raw_dir / f"{label}{suffix}{ext}"
            if dst.exists():
                dst.unlink()
            src.rename(dst)


def log_flagged_anomaly(raw_dir, label, orig_row):
    anom_log = HERE / "flagged_anomalies.json"
    items = json.loads(anom_log.read_text(encoding="utf-8")) if anom_log.exists() else []
    items.append({
        "label": label,
        "preserved_file": (raw_dir / f"{label}-anomaly1.json").relative_to(HERE).as_posix(),
        "bg_cpu_mean_pct": orig_row["bg_during"]["bg_cpu_mean_pct"],
        "bg_cpu_max_pct_ge250ms": orig_row["bg_during"]["bg_cpu_max_pct_ge250ms"],
        "throughput_value": orig_row.get("examples_per_s") or orig_row.get("pairs_per_s"),
        "original_row": orig_row,
    })
    write_json(anom_log, items)


def run_controlled_attempt(raw_dir, label, execute_fn, *, cooldown=20, max_start_c=38, allow_anomaly_retry=True):
    """Run execute_fn(label, before_bundle) with am kill-all, thermal/battery/bg snapshots, and 1 anomaly rerun."""
    out_json = raw_dir / f"{label}.json"
    if out_json.exists():
        return json.loads(out_json.read_text(encoding="utf-8"))

    for attempt in (1, 2):
        before_bundle = prepare_for_run(cooldown=cooldown, max_start_c=max_start_c)
        row = execute_fn(label, before_bundle)
        after_bundle = finish_run_snapshot()
        row.update(before_bundle)
        row.update(after_bundle)
        row["anomaly_attempt"] = attempt
        row["bg_anomaly"] = is_bg_anomaly(row)
        write_json(out_json, row)
        if allow_anomaly_retry and attempt == 1 and row["bg_anomaly"]:
            bg = row["bg_during"]
            print(
                f"  [ANOMALY] {label}: bg_mean={bg['bg_cpu_mean_pct']:.2f}% (thr {BG_MEAN_PCT_THRESHOLD}%), "
                f"bg_max={bg['bg_cpu_max_pct_ge250ms']:.2f}% (thr {BG_MAX_PCT_THRESHOLD}%). Preserving & rerunning once!",
                flush=True,
            )
            record_anomaly_file(raw_dir, label, "-anomaly1")
            log_flagged_anomaly(raw_dir, label, row)
            continue
        return row
    raise AssertionError("unreachable")

