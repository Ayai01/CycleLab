"""Project measured job-start and runtime records into the frozen two-core time window."""

import csv
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from heapq import nsmallest
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path


_DT_MS = .25
_WINDOW_TICKS = 640
_COMPUTE_TICKS = 320
_MIN_COMPUTE_TICKS = 2
_GUARD_TICKS = 4


def _stamp(text):
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return value.astimezone(timezone.utc) if value.tzinfo is not None else value


def _weighted_ticks(values, ticks):
    weights = [Fraction(str(value)) for value in values]
    total = sum(weights)
    shares = [weight * ticks / total for weight in weights] if total else [Fraction(ticks, len(values))] * len(values)
    floors = [share.numerator // share.denominator for share in shares]
    order = sorted(range(len(values)), key=lambda index: (-(shares[index] - floors[index]), index))
    for index in order[:ticks - sum(floors)]:
        floors[index] += 1
    return floors


def _workflow(raw):
    source = json.loads(raw)
    execution = source["workflow"]["execution"]
    records = []
    for rank, job in enumerate(execution["tasks"], start=1):
        start = job.get("executedAt")
        runtime = job.get("runtimeInSeconds")
        if not job.get("id") or not start or runtime is None:
            continue
        try:
            time = _stamp(start)
            value = Fraction(str(runtime))
        except ValueError:
            continue
        if value >= 0:
            records.append((time, str(job["id"]), rank, start, value, runtime, {}))
    return records, {
        "execution_name": source["name"], "execution_started_at": execution.get("executedAt"),
        "runtime_system": source.get("runtimeSystem"), "schema_version": source["schemaVersion"],
        "original_rows": len(execution["tasks"]),
    }


def _scheduler(raw, n, archive_member):
    counts = {"original_rows": 0, "eligible_rows": 0}

    def jobs():
        with TextIOWrapper(BytesIO(raw), encoding="utf-8-sig", newline="") as data:
            reader = csv.DictReader(data)
            for rank, row in enumerate(reader, start=1):
                counts["original_rows"] += 1
                start = row["StartTimestamp"]
                runtime = row["Runtime"]
                if not start or not runtime:
                    continue
                try:
                    timestamp, seconds = _stamp(start), Fraction(runtime)
                except ValueError:
                    continue
                if seconds >= 0:
                    counts["eligible_rows"] += 1
                    yield (timestamp, "", rank, start, seconds, float(seconds),
                           {"runtime_raw": runtime, "queued_at": row["QueuedTimestamp"],
                            "finished_at": row["EndTimestamp"]})

    records = nsmallest(n, jobs(), key=lambda row: row[:3])
    return records, {**counts, "execution_name": archive_member, "archive_member": archive_member,
                     "runtime_system": "SC20 HPC job accounting"}



def _canonical(document):
    return json.dumps(document, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _select(name,source,raw):
    if sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError(f"Frozen public source digest changed for {name}")
    n = source["n"]
    if source["format"] == "wfcommons":
        rows, metadata = _workflow(raw)
        if len({row[1] for row in rows}) != len(rows):
            raise ValueError(f"Repeated source task identity for {name}")
    elif source["format"] == "sc20-hpc-csv":
        header, separator, original_rows = raw.partition(b"\n")
        normalized_header = b",".join(field.strip() for field in header.split(b","))
        offset = source.get("eligible_offset", 0)
        rows, metadata = _scheduler(normalized_header + separator + original_rows, offset+n, source["archive_member"])
        if offset:
            rows = rows[offset:]
            metadata["eligible_offset"] = offset
        metadata["source_header_whitespace_normalized"] = header.strip() != normalized_header
    else:
        raise ValueError(f"Unsupported execution format for {name}")
    if len(rows) < n or len({str(row[0].tzinfo) for row in rows}) != 1:
        raise ValueError(f"Insufficient source rows or inconsistent clock basis for {name}")
    chosen = sorted(rows, key=lambda row: row[:3])[:n]
    if "scale_projection" in source:
        compact = [[rank, started, str(weight)] for _, _, rank, started, weight, _, _ in chosen]
    else:
        compact = [[identity, rank, started, str(weight), runtime, extras]
                   for _, identity, rank, started, weight, runtime, extras in chosen]
    return compact


def _project(case,reference):
    identity, rows = case["identity"], case["rows"]
    n = identity["n"]
    if len(rows) != n or sha256(_canonical(rows)).hexdigest() != case["rows_sha256"]:
        raise ValueError("The compact public rows differ from the frozen selection")
    window, compute, guard, dt = _WINDOW_TICKS, _COMPUTE_TICKS, _GUARD_TICKS, _DT_MS
    if projection := identity.get("scale_projection"):
        window = n*projection["window_ticks_per_task"]
        compute = n*projection["compute_ticks_per_task"]
        guard, dt = projection["guard_ticks_per_task"], projection["dt_ms"]
        if dt != _DT_MS or guard != _GUARD_TICKS or not n*_MIN_COMPUTE_TICKS <= compute <= window-n*guard:
            raise ValueError("The public scale projection changed the physical grid or feasible task margin")
    time_column, weight_column = (1, 2) if projection else (2, 3)
    started = [_stamp(row[time_column]) for row in rows]
    gaps = [(right - left).total_seconds() for left, right in zip(started, started[1:])]
    lengths = [_MIN_COMPUTE_TICKS + value for value in _weighted_ticks(
        [Fraction(row[weight_column]) for row in rows], compute - _MIN_COMPUTE_TICKS * n)]
    idle = [*_weighted_ticks(gaps, window - compute - guard * n), 0]
    releases, deadlines, measured, tick = [], [], [], 0
    for row, duration, padding in zip(rows, lengths, idle, strict=True):
        releases.append(tick * dt)
        tick += duration + guard
        deadlines.append(tick * dt)
        tick += padding
        if not projection:
            measured.append({"id": row[0] or None, "original_row": row[1], "executed_at": row[2],
                             "runtime_seconds": row[4], **row[5]})
    if tick != window:
        raise ArithmeticError("Public-time projection did not fill the fixed window")
    projected = {"period_ms": window * dt, "releases_ms": releases, "deadlines_ms": deadlines,
                 "compute_ms": [length * dt for length in lengths]}
    if projection and projection.get("companion_ratio") is not None:
        half = window*dt/2
        projected["fixed_heat"] = {"source": "fixed-phase-companion", "windows_ms": [[0., half]],
                                   "delay_ms": half, "extra_W": reference["compute_extra_W"]*projection["companion_ratio"]}
    return {**reference,**projected}



def derive(name, raw, calendar, spec):
    trace = calendar["trace"]
    n = len(trace["compute_ms"])
    source = dict(n=n, archive_member=spec["member"], eligible_offset=spec["offset"],
                  format=spec["format"], sha256=calendar["source_sha256"])
    if "projection" in spec:
        source["scale_projection"] = spec["projection"]
    chosen = _select(name, source, raw)
    rows = dict(identity=source,rows=chosen,rows_sha256=sha256(_canonical(chosen)).hexdigest())
    common = {k:trace[k] for k in ("compute_extra_W","idle_W_per_chip","setup_energy_mJ","setup_slot_ms")}
    projected = _project(rows, common)
    if projected != trace:
        raise ValueError(f"Different calendar for {name}")
    return projected


def main():
    import argparse
    import sys
    from zipfile import ZipFile
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from verify import load, verify_files
    verify_files()
    examples = load("benchmarks/calendars.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=sorted(examples))
    parser.add_argument("file",type=Path,help="Workflow JSON, extracted job_trace.csv or SC20 trace ZIP")
    args=parser.parse_args()
    spec=load("benchmarks/sources.json")[args.case]
    if args.file.suffix.lower()==".zip":
        with ZipFile(args.file) as archive:
            raw=archive.read(spec["member"])
    else:
        raw=args.file.read_bytes()
    print(json.dumps(derive(args.case,raw,examples[args.case],spec),allow_nan=False))


if __name__ == "__main__":
    main()
