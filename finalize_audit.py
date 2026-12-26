#!/usr/bin/env python3
"""
Pass B: near-duplicate clustering (within each controlled class, Hamming <= 5
on the dHash from Pass A) and final manifest writing. Run once per source
after audit_chunked.py has printed PASS_A_COMPLETE for it, then run with
--combine after all sources are finalized to write the combined
manifest_table_3_2a.csv / data_manifest.json across all sources.

Usage:
  python3 finalize_audit.py <source_name> <state_dir> <out_dir>
  python3 finalize_audit.py --combine <state_dir> <out_dir> <source1> [<source2> ...]
"""
import csv
import json
import os
import sys

NEAR_DUP_HAMMING_THRESHOLD = 5


def hamming(a, b):
    return bin(a ^ b).count("1")


def finalize_one(source, state_dir, out_dir):
    records_path = os.path.join(state_dir, f"{source}_records.jsonl")
    progress_path = os.path.join(state_dir, f"{source}_progress.json")
    with open(progress_path) as f:
        progress = json.load(f)

    by_class = {}
    with open(records_path) as f:
        for line in f:
            rec = json.loads(line)
            by_class.setdefault(rec["class"], []).append(rec)

    log_rows = []
    kept_records = []
    near_dup_removed = 0
    for cls, recs in by_class.items():
        n = len(recs)
        assigned = [False] * n
        cluster_counter = 0
        for i in range(n):
            if assigned[i]:
                continue
            cluster_counter += 1
            cluster_id = f"{source}_{cls}_cluster_{cluster_counter}"
            assigned[i] = True
            rep = recs[i]
            kept_records.append((cls, rep["path"], cluster_id))
            for j in range(i + 1, n):
                if assigned[j]:
                    continue
                if hamming(recs[i]["hash"], recs[j]["hash"]) <= NEAR_DUP_HAMMING_THRESHOLD:
                    assigned[j] = True
                    near_dup_removed += 1
                    log_rows.append([source, recs[j]["path"], "removed_near_duplicate", "", rep["path"]])

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{source}_cluster_assignments.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "controlled_class", "path", "cluster_id"])
        for cls, path, cid in kept_records:
            w.writerow([source, cls, path, cid])

    with open(os.path.join(out_dir, f"{source}_near_dup_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "path", "reason_code", "detail", "kept_duplicate_of"])
        w.writerows(log_rows)

    final = {
        "source": source,
        "total_seen": progress["next_idx"],
        "unmapped": progress["unmapped"],
        "exact_duplicates": progress["exact_dup"],
        "unreadable": progress["unreadable"],
        "near_duplicates": near_dup_removed,
        "final_count": len(kept_records),
    }
    with open(os.path.join(out_dir, f"{source}_summary.json"), "w") as f:
        json.dump(final, f, indent=2)
    print(json.dumps(final, indent=2))


def combine(state_dir, out_dir, sources):
    summaries = []
    for s in sources:
        with open(os.path.join(out_dir, f"{s}_summary.json")) as f:
            summaries.append(json.load(f))

    with open(os.path.join(out_dir, "manifest_table_3_2a.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Source dataset", "Original size (images)", "Removed (QC + duplicates)", "Final size (images)"])
        for s in summaries:
            removed = s["unmapped"] + s["exact_duplicates"] + s["near_duplicates"] + s["unreadable"]
            w.writerow([s["source"], s["total_seen"], removed, s["final_count"]])

    manifest = {
        "hash_method": "dHash (64-bit difference hash, Pillow+numpy, clustered within class)",
        "near_duplicate_hamming_threshold": NEAR_DUP_HAMMING_THRESHOLD,
        "sources": {s["source"]: s for s in summaries},
        "total_final_images": sum(s["final_count"] for s in summaries),
    }
    with open(os.path.join(out_dir, "data_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "--combine":
        combine(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        finalize_one(sys.argv[1], sys.argv[2], sys.argv[3])
