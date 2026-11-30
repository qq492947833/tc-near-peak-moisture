"""Replay event definitions and energy contrasts from the packaged observations and units."""
import argparse
import csv
import hashlib
from pathlib import Path

import energy
import events

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_digest(path):
    # CSV records retain their original order and full precision across newline conventions.
    content = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def main(out):
    out = out.resolve()
    if out == HERE or out == HERE / "inputs" or (HERE / "inputs") in out.parents:
        raise ValueError("Choose a separate output directory.")
    out.mkdir(parents=True, exist_ok=True)
    with (HERE / "input_sources.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if digest(HERE / "inputs" / row["file"]) != row["packaged_sha256"]:
                raise ValueError("Input checksum mismatch: " + row["file"])
    event_ledger = events.run(out).set_index(["sid", "event_id"])
    energy_members = energy.run(out).set_index(["sid", "event_id"])
    paired = event_ledger.join(energy_members, how="outer", validate="one_to_one")
    for left, right in [("keep_rise_ge12h", "keep_event_ge12h"),
                        ("energy_matched_member", "energy_original_member"),
                        ("energy_integral_member", "integral_original_member")]:
        if not paired[left].equals(paired[right]):
            raise ValueError("Inconsistent event membership: " + left)
    with (HERE / "output_checksums.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if csv_digest(out / row["file"]) != row["sha256_lf"]:
                raise ValueError("Output checksum mismatch: " + row["file"])
    print(f"{len(event_ledger)} returns; {event_ledger.keep_rise_ge12h.sum()} retained. Event and energy outputs verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="directory for generated CSVs")
    main(parser.parse_args().out)

