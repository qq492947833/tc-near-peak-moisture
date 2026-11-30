"""Reproduce the short-return estimates and check an optional Supplementary Data 1 CSV archive."""
import argparse
import csv
from decimal import Decimal
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent

def file_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def archived_rows(archive, name):
    with archive.open("short_return/" + name + ".csv") as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", newline="")))

def numeric_equal(left, right):
    if not left or not right:
        return left == right
    return Decimal(left) == Decimal(right)

def compare_archive(output, archive_path):
    estimates = {}
    for group, location in (("water","results.csv"),("events_energy","energy_contrasts.csv")):
        for row in file_rows(output / group / location):
            key = (row.get("domain", row.get("analysis")),row["metric"],row["sample"],row["adjustment"])
            if key in estimates:
                raise ValueError("Duplicate estimate key: " + str(key))
            estimates[key] = row
    with zipfile.ZipFile(archive_path) as archive:
        archived = archived_rows(archive,"contrasts")
        if len(archived) != len(estimates):
            raise ValueError("Contrast table lengths differ.")
        for row in archived:
            key = tuple(row[k] for k in ("domain","metric","sample","adjustment"))
            observed = estimates.pop(key)
            for k in ("estimate","ci_lower","ci_upper","n_sid","n_events","n_bin_pairs","n_pairs","valid_bootstrap","failed_bootstrap"):
                alias = {"ci_lower":"ci_low","ci_upper":"ci_high"}.get(k,k)
                if not numeric_equal(row[k], observed.get(k,observed.get(alias,""))):
                    raise ValueError(f"{row['entry_id']}: {k} differs.")
            if row["unit"] != observed["unit"] or row["status"] != observed.get("status","accepted"):
                raise ValueError("Unit or estimability mismatch: " + row["entry_id"])
        events = {x["event_id"]:x for x in file_rows(output/"events_energy"/"event_definition_audit.csv")}
        archived_events = archived_rows(archive,"event_audit")
        if len(archived_events) != len(events):
            raise ValueError("Event ledger lengths differ.")
        for row in archived_events:
            observed = events.pop(row["event_id"])
            if any(row[k] != v for k,v in observed.items() if k in row):
                raise ValueError("Event ledger mismatch: " + row["event_id"])
        gate, = [x for x in archived_rows(archive,"support") if x["entry_id"]=="SR-S10"]
        model = json.loads((output/"water"/"run.json").read_text(encoding="utf-8"))
        for k in ("n_sid","ess_temporary","ess_decay","attempted","valid","failed","rank_deficient_draws"):
            if not numeric_equal(gate[k],str(model[k])):
                raise ValueError("Adjustment support differs: "+k)
        if model["point_accepted"] or float(gate["minimum_ess_per_class"])!=10:
            raise ValueError("Adjusted reporting eligibility differs.")
    print(f"Verified {len(archived)} contrasts and {len(archived_events)} return events against the supplied archive.")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True,help="destination for regenerated results")
    parser.add_argument("--archive",type=Path,help="optional v2.1.7 Supplementary_Data_1_CSV.zip")
    args=parser.parse_args()
    output=args.out.resolve()
    if output==HERE or any(p==output or p in output.parents for p in [HERE/"water",HERE/"events_energy"]):
        parser.error("Choose an output directory separate from the source files.")
    output.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    for branch in ("events_energy","water"):
        cmd=[sys.executable,"-B",str(HERE/branch/"run.py"),"--out",str(output/branch)]
        if branch=="water":
            cmd.extend(["--events",str(output/"events_energy"/"event_definition_audit.csv")])
        subprocess.run(cmd,env=env,check=True)
    with (HERE/"water_output_checksums.csv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            data=(output/"water"/row["file"]).read_bytes().replace(b"\r\n",b"\n")
            if hashlib.sha256(data).hexdigest()!=row["sha256_lf"]:
                raise ValueError("Moisture output checksum mismatch: "+row["file"])
    if args.archive:
        compare_archive(output,args.archive)
    print("Matched units, event and SID summaries, intervals and adjustment eligibility verified.")
if __name__=="__main__":
    main()

