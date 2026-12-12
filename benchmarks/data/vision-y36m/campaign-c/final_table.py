"""Generate the paper's throughput table and its machine-readable figure input."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read_json(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def bg_stats(row):
    bg = row["bg_during"]
    peak = bg.get("bg_cpu_max_pct_ge250ms")
    return bg["bg_cpu_mean_pct"], bg["bg_cpu_max_pct_all"] if peak is None else peak


def build_table():
    main = read_json("main_sweep_results.json")
    issue1 = read_json("followup/issue1_cpu_results.json")
    issue2 = read_json("followup/issue2_sampler_abba_results.json")
    logged = read_json("flagged_anomalies.json")
    originals = {row["label"]: row["original_row"] for row in logged}
    if len(originals) != len(logged):
        raise ValueError("Duplicate anomaly labels")
    all_main = [trial for trials in main["vit_trials"].values() for trial in trials]
    all_main += main["mlp_trials"] + main["resnet_trials"]

    def attempts(trials, first):
        for row in trials:
            if row["anomaly_attempt"] == 2 and row["label"] not in originals:
                raise ValueError(f"Missing first attempt: {row['label']}")
            yield originals[row["label"]] if first and row["anomaly_attempt"] == 2 else row

    def result(trials, metric, round_name, config, first):
        trials = list(attempts(trials, first))
        states = {row["sampler_enabled"] for row in trials}
        if len(states) != 1:
            raise ValueError(f"Mixed sampler modes for {config}")
        return {
            "median": median(row[metric] for row in trials),
            "round": round_name,
            "config": config,
            "sampler_enabled": states.pop(),
            "trial_labels": [row["label"] for row in trials],
        }

    def issue_result(group, metric, first, cpu=False, config=None):
        groups = defaultdict(list)
        for row in issue1["trials"]:
            if row["group"] == group:
                key = f"{row['precision']}, {row['cpu_mode']}" if cpu else config
                groups[key].append(row)
        candidates = [result(rows, metric, "Issue 1", key, first) for key, rows in sorted(groups.items())]
        return max(candidates, key=lambda row: row["median"])

    def entry(mali, cpu):
        return {"mali": mali, "cpu": cpu, "ratio": None if mali is None else mali["median"] / cpu["median"],
                "same_round": None if mali is None else mali["round"] == cpu["round"]}

    def summarize(first):
        rows = {}
        sensitivity = {}
        for batch, trials in main["vit_trials"].items():
            batch = int(batch)
            candidates = {}
            for kind in ("cpu", "mali"):
                for precision in ("fp32", "mixed"):
                    config = precision + (", " + main["cpu_setting"] if kind == "cpu" else "")
                    case = f"{kind}-{precision}"
                    candidates[case] = result((row for row in trials if row["case"] == case),
                                              "examples_per_s", "Main", config, first)
            main_cpu = max((candidates[f"cpu-{p}"] for p in ("fp32", "mixed")), key=lambda row: row["median"])
            main_mali = max((candidates[f"mali-{p}"] for p in ("fp32", "mixed")), key=lambda row: row["median"])
            if batch in (32, 64, 128):
                sensitivity[str(batch)] = entry(main_mali, main_cpu)
            if str(batch) in issue2["batches"]:
                off = [row for row in issue2["batches"][str(batch)]["trials"] if not row["sampler_on"]]
                candidates["mali-mixed"] = result(off, "examples_per_s", "Issue 2", "mixed", first)
            mali = max((candidates[f"mali-{p}"] for p in ("fp32", "mixed")), key=lambda row: row["median"])
            cpu = issue_result(f"vit-b{batch}-cpu", "examples_per_s", first, cpu=True) if batch in (64, 128) else main_cpu
            rows[f"vit-{batch}"] = entry(mali, cpu)
        mlp_cpu = issue_result("mlp-cpu", "pairs_per_s", first, cpu=True)
        mlp_default = result((row for row in main["mlp_trials"] if row["case_name"] == "mali-mixed-default"),
                             "pairs_per_s", "Main", "mixed, default tiles", first)
        mlp_packed = issue_result("ref-mlp-packed", "pairs_per_s", first, config="mixed, packed + tuned")
        resnet_cpu = issue_result("resnet-cpu", "examples_per_s", first, cpu=True)
        resnet_mali = issue_result("ref-resnet-pad4", "examples_per_s", first, config="fp32, im2col-pad4")
        rows["mlp-default"] = entry(mlp_default, mlp_cpu)
        rows["mlp-packed"] = entry(mlp_packed, mlp_cpu)
        rows["resnet-native"] = entry(None, resnet_cpu)
        rows["resnet-pad4"] = entry(resnet_mali, resnet_cpu)
        return rows, sensitivity

    rerun, main_rerun = summarize(False)
    first, main_first = summarize(True)
    residuals = []
    for row in all_main:
        if row["anomaly_attempt"] == 2:
            mean, peak = bg_stats(row)
            if mean > 5 or peak > 15:
                residuals.append({"label": row["label"], "mean": mean, "peak": peak,
                                  "rerun_rate": row.get("examples_per_s", row.get("pairs_per_s")),
                                  "first_rate": originals[row["label"]].get("examples_per_s", originals[row["label"]].get("pairs_per_s")),
                                  "unit": "pairs/s" if "pairs_per_s" in row else "img/s"})
    return {
        "rows": [{"id": key, "rerun": row, "first": first[key]} for key, row in rerun.items()],
        "main_only_sensitivity": {b: {"rerun": row, "first": main_first[b]} for b, row in main_rerun.items()},
        "main_residual_anomalies": residuals,
        "main_retries": sum(row["anomaly_attempt"] == 2 for row in all_main),
        "main_trials": len(all_main),
        "main_only_b128_mixed_cpu": {
            "rerun": next(row for row in main["vit_summary"] if row["batch"] == 128)["medians_img_per_s"]["cpu-mixed"],
            "first": median(row["examples_per_s"] for row in attempts((row for row in main["vit_trials"]["128"] if row["case"] == "cpu-mixed"), True)),
        },
        "b64_off_vs_main_cpu": rerun["vit-64"]["mali"]["median"] / main_rerun["64"]["cpu"]["median"],
    }


LABEL = {
    "mlp-default": "MLP b4096, default tile",
    "mlp-packed": "MLP b4096, packed and tuned",
    "resnet-native": "ResNet-8 b16, native",
    "resnet-pad4": "ResNet-8 b16, im2col-pad4",
}


def label(key):
    return LABEL[key] if key in LABEL else f"Tiny ViT b{key.split('-')[1]}"


def cell(rate, mali=False):
    if rate is None:
        return "Compile failure"
    precision = rate["config"].replace("fp32", "FP32")
    source = rate["round"]
    if mali:
        source += ", sampler " + ("on" if rate["sampler_enabled"] else "off")
    return f"{rate['median']:.2f} ({precision}; {source})"


def columns(entry):
    ratio = "--" if entry["ratio"] is None else f"{entry['ratio']:.2f}×"
    same = "--" if entry["same_round"] is None else ("yes" if entry["same_round"] else "no")
    return [cell(entry["mali"], mali=True), cell(entry["cpu"]), ratio, same]


def render(data):
    lines = [
        "# Campaign C training throughput",
        "",
        "Generated by `python -B analyze_campaign_c.py`. The accompanying [JSON](final_table.json) supplies the paper figures and gives exact rates and trial labels.",
        "",
        "Rates are img/s for vision and pairs/s for MLP. Select the largest measured median per device from the configurations available for each row. Mali mixed uses sampler-off data where Issue 2 repeated the setting. The follow-up did not rerun any Mali FP32 configuration or mixed at b4, b8, b32 and b128 with the sampler off. CPU affinity was swept per model in Issue 1, with batch-specific ViT sweeps at b64 and b128. Other ViT batches compare precision within the main sweep's pin-2big setting.",
        "",
        "Sources are [Main](main_sweep_results.json), [Issue 1](followup/issue1_cpu_results.json), [Issue 2](followup/issue2_sampler_abba_results.json), and the [first-attempt log](flagged_anomalies.json). 'Rerun' substitutes the single retry where available. 'First' restores the original trial by exact label for all three sources and reselects the winner. 'Same round' means the same collection stage. Issue 1 references and CPU runs were collected in separate blocks.",
        "",
        "| Model | Mali, rerun | CPU, rerun | Mali/CPU | Same round | Mali, first | CPU, first | Mali/CPU | Same round |",
        "|---|---|---|---:|:---:|---|---|---:|:---:|",
    ]
    for row in data["rows"]:
        lines.append("| " + " | ".join([label(row["id"]), *columns(row["rerun"]), *columns(row["first"])]) + " |")
    lines += [
        "",
        "Native ResNet fails during the GPU compile. The CPU column is the Issue 1 native baseline also used for pad4. See the [compiler diagnostic](raw/resnet-b16-mali-fp32-oob-native.log).",
        "",
        "## Main-sweep anomaly sensitivity",
        "",
        f"The background rule flagged {data['main_retries']} of {data['main_trials']} initial main-sweep trials. The following {len(data['main_residual_anomalies'])} retries still exceeded the rule (mean >5% or max >15% for bins of at least 250 ms, falling back to all bins). Both policies retain one attempt per trial.",
        "",
        "| Retry label | Background mean | Background maximum | Rerun rate | First rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in data["main_residual_anomalies"]:
        lines.append(f"| `{row['label']}` | {row['mean']:.2f}% | {row['peak']:.2f}% | {row['rerun_rate']:.2f} {row['unit']} | {row['first_rate']:.2f} {row['unit']} |")
    lines += ["", "Using only the Main sweep exposes sensitivity that a follow-up denominator can mask:"]
    for batch, comparison in data["main_only_sensitivity"].items():
        rerun, first = comparison["rerun"], comparison["first"]
        lines.append(f"- b{batch}: CPU {cell(rerun['cpu'])} to {cell(first['cpu'])}; Mali/CPU {rerun['ratio']:.2f}× to {first['ratio']:.2f}× (rerun to first; sampler on).")
    b128 = data["main_only_b128_mixed_cpu"]
    lines.append(f"- Main-only b128 CPU mixed falls from {b128['rerun']:.2f} to {b128['first']:.2f} img/s; FP32 becomes the faster Main setting under the first-attempt policy.")
    lines += [
        "",
        f"At b64, holding Issue 2's sampler-off numerator fixed and substituting the Main-sweep rerun CPU baseline gives {data['b64_off_vs_main_cpu']:.2f}×. This isolates denominator drift from the anomaly-policy comparison. The b128 paper denominator comes from Issue 1, so the Main-only anomaly sensitivity does not apply to that denominator.",
    ]
    return "\n".join(lines) + "\n"


def write_final_table():
    data = build_table()
    write_json(HERE / "final_table.json", data)
    (HERE / "FINAL_TABLE.md").write_text(render(data), encoding="utf-8")


if __name__ == "__main__":
    write_final_table()
