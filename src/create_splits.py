import csv
import hashlib
import random
from pathlib import Path
from collections import defaultdict

ROOT = Path.cwd()
OUT = ROOT / "outputs" / "splits"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[b] = a


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_split(name, records, report, pair_resolver, output_file):
    print("\n========== " + name + " ==========")

    # Identify exact duplicate contents.
    hash_groups = defaultdict(list)
    for path, label, source in records:
        hash_groups[sha256(path)].append((path, label, source))

    unique = []
    aliases = {}
    excluded = []

    for digest, entries in hash_groups.items():
        entries.sort(key=lambda x: str(x[0]).lower())
        kept = entries[0]
        unique.append((kept[0], kept[1], kept[2]))

        for entry in entries:
            aliases[str(entry[0].resolve())] = str(kept[0].resolve())
            if entry[0] != kept[0]:
                excluded.append({
                    "dataset": name,
                    "excluded_path": entry[0].relative_to(ROOT).as_posix(),
                    "kept_path": kept[0].relative_to(ROOT).as_posix(),
                    "sha256": digest,
                    "reason": "exact_duplicate_copy"
                })

    lookup = {str(r[0].resolve()): r for r in unique}
    paths = list(lookup)
    uf = UnionFind(paths)

    # Keep near-duplicate images in the same group.
    pairs = []
    with report.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pairs.append((
                pair_resolver(row["image_1"]),
                pair_resolver(row["image_2"])
            ))

    matched = 0
    missing = 0

    for left, right in pairs:
        left = aliases.get(str(left.resolve()))
        right = aliases.get(str(right.resolve()))

        if left in lookup and right in lookup:
            uf.union(left, right)
            matched += 1
        else:
            missing += 1

    components = defaultdict(list)
    for path in paths:
        components[uf.find(path)].append(path)

    group_info = []
    for members in components.values():
        counts = defaultdict(int)
        for path in members:
            counts[lookup[path][1]] += 1
        group_info.append((members, counts))

    labels = sorted({r[1] for r in unique})
    totals = defaultdict(int)
    for _, label, _ in unique:
        totals[label] += 1

    targets = {
        split: {label: totals[label] * ratio for label in labels}
        for split, ratio in RATIOS.items()
    }
    assigned = {
        split: defaultdict(int) for split in RATIOS
    }

    rng = random.Random(SEED)
    rng.shuffle(group_info)
    group_info.sort(key=lambda item: len(item[0]), reverse=True)

    assignments = {}

    def score(candidate, counts):
        result = 0
        for split in RATIOS:
            for label in labels:
                current = assigned[split][label]
                if split == candidate:
                    current += counts[label]
                target = targets[split][label]
                result += ((current - target) / max(target, 1)) ** 2
        return result

    for members, counts in group_info:
        choices = list(RATIOS)
        rng.shuffle(choices)
        selected = min(choices, key=lambda s: score(s, counts))

        group_id = hashlib.sha256(
            "\n".join(sorted(members)).encode()
        ).hexdigest()[:12]

        for label, count in counts.items():
            assigned[selected][label] += count

        for path in members:
            assignments[path] = (selected, group_id)

    # Write manifest.
    manifest = OUT / output_file
    with manifest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "image_path", "class_label", "source_class",
            "split", "group_id", "sha256"
        ])

        for path in sorted(paths):
            split, group_id = assignments[path]
            record = lookup[path]
            image_path = Path(path)
            writer.writerow([
                image_path.relative_to(ROOT).as_posix(),
                record[1],
                record[2],
                split,
                group_id,
                sha256(image_path)
            ])

    print("Original images:", len(records))
    print("Unique images:", len(unique))
    print("Exact duplicate copies excluded:", len(excluded))
    print("Similarity pairs:", len(pairs))
    print("Pairs matched:", matched)
    print("Pairs not matched:", missing)
    print("Similarity groups:", len(components))
    print("Manifest:", manifest)

    for label in labels:
        print("\n" + label + ":", totals[label])
        for split in RATIOS:
            count = assigned[split][label]
            pct = count / totals[label] * 100
            print(f"  {split}: {count} ({pct:.2f}%)")

    return excluded


# COLONCARE
colon_records = []
colon_lookup = {}

for folder_name, label in [
    ("benign", "benign"),
    ("adenocarcinoma", "adenocarcinoma")
]:
    folder = ROOT / "data" / "processed" / "colon" / folder_name
    for path in folder.iterdir():
        if path.is_file():
            path = path.resolve()
            colon_records.append((path, label, label))
            colon_lookup[path.name] = path

if len(colon_records) != 10000:
    raise ValueError(f"Expected 10000 colon images, found {len(colon_records)}")

def colon_resolver(value):
    key = Path(value).name
    if key not in colon_lookup:
        raise FileNotFoundError("Colon image not found: " + value)
    return colon_lookup[key]

colon_excluded = make_split(
    "ColonCare",
    colon_records,
    ROOT / "outputs" / "reports" / "colon_near_duplicates.csv",
    colon_resolver,
    "colon_split.csv"
)


# ENDOGUARD
endo_root = ROOT / "data" / "processed" / "endoscopy" / "kvasir_v2_selected"
endo_records = []

for folder_name, label, source in [
    ("polyps/polyps", "polyp", "polyps"),
    ("dyed-lifted-polyps/dyed-lifted-polyps", "polyp", "dyed-lifted-polyps"),
    ("normal-cecum/normal-cecum", "normal", "normal-cecum")
]:
    folder = endo_root / folder_name
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            endo_records.append((path.resolve(), label, source))

if len(endo_records) != 3000:
    raise ValueError(f"Expected 3000 endoscopy images, found {len(endo_records)}")

def endo_resolver(value):
    return (endo_root / Path(value)).resolve()

endo_excluded = make_split(
    "EndoGuard",
    endo_records,
    ROOT / "outputs" / "reports" / "endoscopy_near_duplicates.csv",
    endo_resolver,
    "endoscopy_split.csv"
)


# Save excluded exact duplicate copies.
all_excluded = colon_excluded + endo_excluded
excluded_file = OUT / "excluded_exact_duplicates.csv"

with excluded_file.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "dataset", "excluded_path", "kept_path",
            "sha256", "reason"
        ]
    )
    writer.writeheader()
    writer.writerows(all_excluded)

print("\n========== FINISHED ==========")
print("Split files saved in:", OUT)
print("Excluded duplicate report:", excluded_file)
print("Original images were not moved, deleted, or modified.")
print("Random seed:", SEED)
