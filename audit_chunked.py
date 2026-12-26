#!/usr/bin/env python3
"""
Chunked, resumable dataset audit (Pass A): class harmonisation + MD5 exact-dup
removal + dHash computation, one source archive at a time, bounded by a wall-
clock deadline per invocation so it survives a slow/unstable filesystem link
without ever losing completed work. Re-run the same command to continue;
state is persisted to disk between runs.

Usage:
  python3 audit_chunked.py <source_name> <source_folder> <class_map.json> <state_dir> <deadline_seconds>

Prints "PASS_A_COMPLETE" when the source has been fully walked.
Run finalize_audit.py afterwards (once per source, after PASS_A_COMPLETE) to
do the near-duplicate clustering and write the manifest rows.
"""
import hashlib
import json
import os
import sys
import time

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def dhash(path, hash_size=8):
    from PIL import Image
    import numpy as np
    img = Image.open(path).convert("L").resize((hash_size + 1, hash_size))
    arr = np.asarray(img, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    h = 0
    for b in diff.flatten():
        h = (h << 1) | int(b)
    return h


def md5_of_file(path, chunk_size=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    source = sys.argv[1]
    folder = sys.argv[2]
    class_map_file = sys.argv[3]
    state_dir = sys.argv[4]
    deadline = time.time() + float(sys.argv[5])

    os.makedirs(state_dir, exist_ok=True)
    with open(class_map_file) as f:
        class_map = json.load(f)[source]["class_map"]

    filelist_path = os.path.join(state_dir, f"{source}_filelist.json")
    progress_path = os.path.join(state_dir, f"{source}_progress.json")
    records_path = os.path.join(state_dir, f"{source}_records.jsonl")

    if not os.path.exists(filelist_path):
        files = []
        for dirpath, _, filenames in os.walk(folder):
            for fn in filenames:
                if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                    files.append(os.path.join(dirpath, fn))
        files.sort()
        with open(filelist_path, "w") as f:
            json.dump(files, f)
        print(f"[{source}] built file list: {len(files)} images")
    else:
        with open(filelist_path) as f:
            files = json.load(f)

    if os.path.exists(progress_path):
        with open(progress_path) as f:
            progress = json.load(f)
    else:
        progress = {"next_idx": 0, "md5_map": {}, "unmapped": 0, "exact_dup": 0, "unreadable": 0, "kept": 0}

    total = len(files)
    idx = progress["next_idx"]
    md5_map = progress["md5_map"]

    rec_f = open(records_path, "a")
    processed_this_run = 0
    while idx < total and time.time() < deadline:
        path = files[idx]
        native_class = os.path.basename(os.path.dirname(path))
        controlled = class_map.get(native_class)
        if controlled is None:
            progress["unmapped"] += 1
            idx += 1
            processed_this_run += 1
            continue
        try:
            digest = md5_of_file(path)
        except Exception:
            progress["unreadable"] += 1
            idx += 1
            processed_this_run += 1
            continue
        if digest in md5_map:
            progress["exact_dup"] += 1
            idx += 1
            processed_this_run += 1
            continue
        md5_map[digest] = path
        try:
            h = dhash(path)
        except Exception:
            progress["unreadable"] += 1
            idx += 1
            processed_this_run += 1
            continue
        rec_f.write(json.dumps({"class": controlled, "path": path, "hash": h}) + "\n")
        progress["kept"] += 1
        idx += 1
        processed_this_run += 1

    rec_f.close()
    progress["next_idx"] = idx
    progress["md5_map"] = md5_map
    with open(progress_path, "w") as f:
        json.dump(progress, f)

    print(f"[{source}] {idx}/{total} ({processed_this_run} this run) "
          f"kept={progress['kept']} unmapped={progress['unmapped']} "
          f"exact_dup={progress['exact_dup']} unreadable={progress['unreadable']}")
    if idx >= total:
        print("PASS_A_COMPLETE")


if __name__ == "__main__":
    main()
