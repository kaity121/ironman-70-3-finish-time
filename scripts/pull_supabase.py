"""Pull IRONMAN 70.3 tables and location metadata from Supabase into IRONMAN_70_3_GiaHoi/data/dao/.

Usage:
    1. Install ingest dependencies:
         pip install -r requirements-supabase.txt
    2. Copy .env.example to .env and fill in SUPABASE_URL and SUPABASE_KEY.
    3. Quick test on small lookup tables:
         python scripts/pull_supabase.py --tables athletes races countries
    4. Pull all required tables (including 1.18M+ rows of results) + location map:
         python scripts/pull_supabase.py --include-location
    5. Pull only the verified physical location package from Supabase Storage:
         python scripts/pull_supabase.py --location-only
    6. Resume an interrupted download from .part files:
         python scripts/pull_supabase.py --resume
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from supabase import Client, create_client

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "IRONMAN_70_3_GiaHoi" / "data" / "dao"
DEFAULT_LOCATION_BUCKET = "rq2-thuany"
DEFAULT_LOCATION_PREFIX = "Thuany_RQ2_location"

# Mapping: logical name -> (supabase table, output filename, primary key, keyset_int)
TABLE_SPECS: dict[str, tuple[str, str, str, bool]] = {
    "athletes": ("athletes", "athletes_rows.csv", "athleteid", True),
    "races": ("races", "races_rows.csv", "raceid", True),
    "countries": ("countries", "countries_rows.csv", "countryiso", False),
    "results": ("results", "results.csv", "resultid", True),
}

OPTIONAL_SPECS: dict[str, tuple[str, str, str, bool]] = {
    "dao_snapshot_by_year": (
        "dao_snapshot_by_year",
        "dao_snapshot_by_year_rows.csv",
        "eventyear",
        True,
    ),
}


def load_credentials() -> tuple[str, str]:
    """Load SUPABASE_URL and SUPABASE_KEY from .env or environment."""
    for env_path in (ROOT / ".env", ROOT / "IRONMAN_70_3_GiaHoi" / ".env"):
        if env_path.is_file():
            load_dotenv(env_path, override=False)
    load_dotenv(override=False)

    url = os.getenv("SUPABASE_URL", "").strip()
    key = (
        os.getenv("SUPABASE_KEY", "").strip()
        or os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or os.getenv("SUPABASE_ANON_KEY", "").strip()
    )
    if not url or not key or "your-project-ref" in url:
        raise SystemExit(
            "Missing SUPABASE_URL or SUPABASE_KEY.\n"
            f"Create {ROOT / '.env'} from {ROOT / '.env.example'} and fill in your credentials."
        )
    parsed = urlparse(url)
    if parsed.scheme and parsed.netloc:
        url = f"{parsed.scheme}://{parsed.netloc}"
    return url, key


def execute_with_retry(query_fn, max_retries: int = 6) -> list[dict[str, Any]]:
    """Execute a Supabase query with exponential backoff on transient failures."""
    delay = 1.5
    for attempt in range(1, max_retries + 1):
        try:
            resp = query_fn().execute()
            return resp.data or []
        except Exception as exc:  # noqa: BLE001
            if attempt == max_retries:
                raise
            print(
                f"  [retry {attempt}/{max_retries - 1}] {type(exc).__name__}: {exc} "
                f"(waiting {delay:.1f}s)",
                flush=True,
            )
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
    return []


def inspect_part_file(part_path: Path, pk: str) -> tuple[list[str], int, int]:
    """Read existing .part CSV header, row count, and last integer PK for resume."""
    with part_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Empty header in partial file: {part_path}")
        fieldnames = list(reader.fieldnames)
        count = 0
        last_pk = -1
        for row in reader:
            count += 1
            val = row.get(pk)
            if val is not None and val != "":
                last_pk = int(val)
    return fieldnames, count, last_pk


def format_cell(value: Any) -> str:
    """Serialize cell cleanly without turning 'NA' or None into wrong strings."""
    if value is None:
        return ""
    return str(value)


def export_table(
    client: Client,
    schema: str,
    table_name: str,
    dest: Path,
    pk: str,
    keyset_int: bool,
    page_size: int,
    resume: bool,
) -> int:
    """Stream one Supabase table into dest CSV via .part atomic write."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")

    def tbl():
        return client.schema(schema).table(table_name) if schema != "public" else client.table(table_name)

    fieldnames: list[str] | None = None
    total_rows = 0
    last_int_pk: int | None = None
    offset = 0

    if resume and keyset_int and part_path.is_file() and part_path.stat().st_size > 0:
        fieldnames, total_rows, last_int_pk = inspect_part_file(part_path, pk)
        print(f"Resuming {schema}.{table_name} from {pk} > {last_int_pk} ({total_rows:,} rows already saved)...", flush=True)
        mode = "a"
        encoding = "utf-8"  # BOM already written at start of .part
    else:
        if part_path.exists():
            part_path.unlink()
        print(f"Pulling {schema}.{table_name} -> {dest.relative_to(ROOT)} ...", flush=True)
        mode = "w"
        encoding = "utf-8-sig"

    t_start = time.time()
    next_log = ((total_rows // 50_000) + 1) * 50_000

    with part_path.open(mode, encoding=encoding, newline="") as f:
        writer: csv.DictWriter | None = None
        if fieldnames is not None:
            writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")

        while True:
            if keyset_int:
                def build_q(cur_pk=last_int_pk):
                    q = tbl().select("*").order(pk, desc=False).limit(page_size)
                    if cur_pk is not None:
                        q = q.gt(pk, cur_pk)
                    return q
            else:
                def build_q(cur_off=offset):
                    return tbl().select("*").order(pk, desc=False).range(cur_off, cur_off + page_size - 1)

            rows = execute_with_retry(build_q)
            if not rows:
                break

            if writer is None:
                fieldnames = list(rows[0].keys())
                writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
                writer.writeheader()

            for row in rows:
                writer.writerow({k: format_cell(row.get(k)) for k in fieldnames})

            total_rows += len(rows)
            if keyset_int:
                last_int_pk = int(rows[-1][pk])
            else:
                offset += len(rows)

            if total_rows >= next_log:
                elapsed = time.time() - t_start
                rate = total_rows / max(elapsed, 1e-6)
                print(f"  {table_name}: {total_rows:,} rows ({rate:,.0f} rows/s)", flush=True)
                next_log += 50_000

            if len(rows) < page_size:
                break

    if total_rows == 0:
        if part_path.exists():
            part_path.unlink()
        raise RuntimeError(f"Table {schema}.{table_name} returned 0 rows (check table name or RLS permissions).")

    part_path.replace(dest)
    elapsed = time.time() - t_start
    print(f"Done {table_name}: {total_rows:,} rows in {elapsed:.1f}s -> {dest}", flush=True)
    return total_rows


def pull_location_storage(
    client: Client,
    out_dir: Path,
    bucket: str = DEFAULT_LOCATION_BUCKET,
    prefix: str = DEFAULT_LOCATION_PREFIX,
) -> None:
    """Download verified physical location files from Supabase Storage and verify SHA-256 lock."""
    loc_dir = out_dir / "thuany_rq2_location"
    loc_dir.mkdir(parents=True, exist_ok=True)
    storage = client.storage.from_(bucket)
    items = storage.list(prefix)
    names = [item["name"] for item in items if item.get("name") and not item["name"].endswith("/")]
    if not names:
        raise RuntimeError(f"No files found in storage bucket {bucket}/{prefix}")

    for name in sorted(names):
        remote_path = f"{prefix}/{name}"
        data = storage.download(remote_path)
        dest = loc_dir / name
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
        print(f"Downloaded {remote_path} ({len(data):,} bytes) -> {dest}", flush=True)

    lock_path = loc_dir / "location_map_lock.json"
    map_path = loc_dir / "race_location_map_verified.csv"
    if lock_path.is_file() and map_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        actual_sha = hashlib.sha256(map_path.read_bytes()).hexdigest()
        if actual_sha != lock["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {map_path}: {actual_sha} != {lock['sha256']}")
        print(f"Verified location lock {lock['version']} SHA-256={actual_sha[:12]}...", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables",
        nargs="+",
        choices=list(TABLE_SPECS) + list(OPTIONAL_SPECS),
        default=list(TABLE_SPECS),
        help="Tables to pull (default: athletes races countries results)",
    )
    parser.add_argument("--schema", default="public", help="Supabase schema name (default: public)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for CSVs")
    parser.add_argument(
        "--page-size",
        type=int,
        default=1000,
        help="Rows per API request (PostgREST default max is 1000)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing .part files if present")
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="Also attempt to pull optional tables such as dao_snapshot_by_year",
    )
    parser.add_argument(
        "--include-location",
        action="store_true",
        help="Also download verified physical location files from Supabase Storage (rq2-thuany/Thuany_RQ2_location)",
    )
    parser.add_argument(
        "--location-only",
        action="store_true",
        help="Skip PostgREST tables and only download verified location files from Supabase Storage",
    )
    args = parser.parse_args()

    url, key = load_credentials()
    client = create_client(url, key)

    if args.location_only:
        pull_location_storage(client=client, out_dir=args.out_dir)
        return

    selected = list(args.tables)
    if args.include_optional:
        for opt in OPTIONAL_SPECS:
            if opt not in selected:
                selected.append(opt)

    all_specs = {**TABLE_SPECS, **OPTIONAL_SPECS}
    for name in selected:
        table_name, filename, pk, keyset_int = all_specs[name]
        dest = args.out_dir / filename
        try:
            export_table(
                client=client,
                schema=args.schema,
                table_name=table_name,
                dest=dest,
                pk=pk,
                keyset_int=keyset_int,
                page_size=args.page_size,
                resume=args.resume,
            )
        except Exception as exc:  # noqa: BLE001
            if name in OPTIONAL_SPECS and name not in args.tables:
                print(f"Skipped optional table {table_name}: {exc}", flush=True)
                continue
            raise

    if args.include_location:
        pull_location_storage(client=client, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
