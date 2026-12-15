"""Rebuild the article results from paired numerical observations (standard library only)."""
import argparse
import csv
import hashlib
import json
import lzma
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import analysis as a


def load(path):
    raw = (ROOT / path).read_bytes()
    return json.loads(lzma.decompress(raw) if path.endswith(".xz") else raw)


def verify_files():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    a.check(len(entries)==35, "Different release inventory")
    seen = set()
    for line in entries:
        expected, path = line.split("  ", 1)
        a.check(path not in seen and len(expected)==64, "Invalid manifest")
        seen.add(path)
        source = (ROOT / path).resolve()
        a.check(source.is_file() and source.is_relative_to(ROOT), "Missing artifact: " + path)
        a.check(hashlib.sha256(source.read_bytes()).hexdigest() == expected, "Changed file: " + path)


def compare(e):
    config = load("benchmarks/calendars.json")
    design = load("benchmarks/protocol.json")
    sources = load("benchmarks/sources.json")
    a.check(set(sources)==set(config) and all(v["url"].startswith("https://") for v in sources.values()),
            "Trace attribution mismatch")
    front = e["extra"]["observations"]["fronts"]
    a.check(len(config) == 50 and len(design["cuts"]) == 28, "Calendar inventory")
    for panel, label in (("development", "main"), ("held", "external")):
        a.check({c for c, item in config.items() if item["panel"] == panel} == set(front[label]),
                "Calendar and trial identities differ")
    for label, n in (("extension", 12), ("stress", 10)):
        scores = e["families"]["pair-" + label + "/solvers"]
        a.check(len(scores[0]["case_effects"]) == n and
                {c for c, item in config.items() if item["panel"] == label} == set(scores[0]["case_effects"]),
                "Scaling panel differs")
    a.check(design["model"]["ports"]["strain_map_per_port"] == e["inputs"]["slopes"],
            "Mechanical projections differ")
    for name, item in config.items():
        t = item["trace"]
        n = len(t["compute_ms"])
        a.check(n == 2 * item["cap"] and len(t["releases_ms"]) == len(t["deadlines_ms"]) == n,
                "Task count: " + name)
        a.check(t["deadlines_ms"][-1] <= t["period_ms"], "Frame overrun")
        for k, (r, c, d) in enumerate(zip(t["releases_ms"], t["compute_ms"], t["deadlines_ms"])):
            a.check(d - r - c - t["setup_slot_ms"] == .75, "Service window slack")
            if k:
                a.check(r >= t["deadlines_ms"][k-1], "Overlapping windows")
    from aggregate import paired, PANELS
    trials = load("evaluation/trajectories.json.xz")
    a.check(set(trials) == set(design["cuts"]), "Unexpected trial roster")
    for panel in PANELS:
        paired(panel,config,design,e,trials)
    out = a.numerals(e)
    artifacts = {language: a.floats(e, language == "zh") for language in ("en", "zh")}
    expected = load("evaluation/targets.json")
    for language, blocks in artifacts.items():
        for key, tex in blocks.items():
            a.check(a.digest(tex.encode()) == expected["plates"][language][key],
                    "Different " + language + " plate: " + key)
    a.check(a.digest(a.encode(out)) == expected["values"], "Different numerical results")
    profiles = a.decision_profiles(e)
    a.check(a.digest(profiles) == expected["profiles"], "Different decision profiles")
    return out, artifacts, profiles


def export(folder, evidence, values, blocks, profiles):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "numbers.json").write_bytes(a.encode(values) + b"\n")
    (folder / "decision-profiles.pdf").write_bytes(profiles)
    for language, tables in blocks.items():
        out = folder / language
        out.mkdir(exist_ok=True)
        for name, block in tables.items():
            (out / (name + ".tex")).write_bytes(block.encode() + b"\n")
    with (folder / "tests.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["family", "control", "measure", "budget", "mean_effect",
                         "p_holm", "cases", "positive", "tied", "negative"])
        for family, tests in evidence["families"].items():
            for row in tests:
                data = list(row["case_effects"].values())
                writer.writerow([family, row["baseline"], row["metric"], row.get("nfe", ""),
                                 row["mean"], row["holm_p"], len(data), row["wins"], row["ties"], row["losses"]])
        for panel, tests in evidence["checks"]["temperature"]["tests"].items():
            for row in tests:
                writer.writerow(["peak-" + panel, row["baseline"], "peak_minus_strain_ue", row["budget"],
                                 row["mean"], row["holm_p"], len(row["case_effects"]), *row["wtl"]])
    with (folder / "fronts.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["panel", "case", "method", "seed", "nfe", "transfers", "strain_ue"])
        for panel, cases in evidence["extra"]["observations"]["fronts"].items():
            for case, methods in cases.items():
                for arm, runs in methods.items():
                    for seed, pair in enumerate(runs, 7101):
                        for n, front in zip((4000, 16000), pair, strict=True):
                            for k, strain in front:
                                writer.writerow([panel, case, arm, seed, n, k, strain])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write CSV, JSON, LaTeX fragments and a vector PDF")
    args = parser.parse_args()
    verify_files()
    e = a.audit(load("evaluation/observations.json.xz"))
    values, plates, profiles = compare(e)
    if args.out:
        export(args.out, e, values, plates, profiles)
    families = [*e["families"].values(), *e["checks"]["temperature"]["tests"].values()]
    print(f"Verified {sum(map(len, families))} tests in {len(families)} families, "
          f"{len(values)} numerical fields and {len(plates['en'])} plates per language.")
    for key, label in (("two-budget", "Development"), ("execution", "Held-out")):
        tests = e["families"][key]
        wins = sum(row["superior"] for row in tests)
        print(f"{label} frontier: {wins}/{len(tests)} tests, max adjusted p = {max(r['holm_p'] for r in tests):.9g}")
    print("Held-out 4K: {externalhits} target hits, {prefixours} minimum-count hits in {cftest} trials."
          .format_map(values))
    print("With a new load: {hotredo} reselected vs {hottarget} nominal-minimum hits on {externalactive} inputs."
          .format_map(values))


if __name__ == "__main__":
    main()
