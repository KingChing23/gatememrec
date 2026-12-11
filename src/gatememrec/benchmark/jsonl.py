"""Stream a selected subset of newline-delimited JSON."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class SubsetPreparationError(RuntimeError):
    """The source data cannot satisfy the selected task contract."""


@dataclass(frozen=True)
class StreamStats:
    source_path: str
    source_size: int
    source_sha256: str
    output_path: str
    output_size: int
    output_sha256: str
    total_rows: int
    selected_rows: int
    selected_unique_ids: int


def _stream_select_jsonl(
    *,
    source: Path,
    destination: Path,
    key_field: str,
    wanted_ids: frozenset[str],
    require_all_ids: bool,
    allow_multiple_rows_per_id: bool,
    on_selected: Callable[[dict[str, Any]], None] | None = None,
    progress_every: int = 1_000_000,
) -> StreamStats:
    if not source.is_file():
        raise FileNotFoundError(f"source JSONL not found: {source}")

    key_pattern = re.compile(
        rb'"' + re.escape(key_field.encode("utf-8")) + rb'"\s*:\s*"([^"]+)"'
    )
    wanted_bytes = {value.encode("utf-8") for value in wanted_ids}
    counts: Counter[str] = Counter()
    source_hash = hashlib.sha256()
    output_hash = hashlib.sha256()
    total_rows = 0
    selected_rows = 0

    partial = destination.with_name(destination.name + ".partial")
    try:
        with source.open("rb") as source_file, partial.open("xb") as output_file:
            for raw_line in source_file:
                total_rows += 1
                source_hash.update(raw_line)
                match = key_pattern.search(raw_line)
                if match is None:
                    row = json.loads(raw_line)
                    key_value = row.get(key_field)
                    if not isinstance(key_value, str):
                        raise SubsetPreparationError(
                            f"row {total_rows} in {source} has no string {key_field}"
                        )
                    key_bytes = key_value.encode("utf-8")
                else:
                    key_bytes = match.group(1)

                if key_bytes not in wanted_bytes:
                    if progress_every and total_rows % progress_every == 0:
                        print(
                            f"{source.name}: scanned={total_rows:,} "
                            f"selected={selected_rows:,}",
                            flush=True,
                        )
                    continue

                row = json.loads(raw_line)
                key_value = row.get(key_field)
                if not isinstance(key_value, str) or key_value.encode("utf-8") != key_bytes:
                    raise SubsetPreparationError(
                        f"row {total_rows} in {source} has inconsistent {key_field}"
                    )
                line_to_write = (
                    raw_line if raw_line.endswith(b"\n") else raw_line + b"\n"
                )
                output_file.write(line_to_write)
                output_hash.update(line_to_write)
                counts[key_value] += 1
                selected_rows += 1
                if on_selected is not None:
                    on_selected(row)

                if progress_every and total_rows % progress_every == 0:
                    print(
                        f"{source.name}: scanned={total_rows:,} "
                        f"selected={selected_rows:,}",
                        flush=True,
                    )

        missing = sorted(wanted_ids - set(counts))
        if require_all_ids and missing:
            raise SubsetPreparationError(
                f"{source.name} is missing {len(missing)} required IDs: {missing[:5]}"
            )
        if not allow_multiple_rows_per_id:
            duplicates = sorted(
                key for key, count in counts.items() if count != 1
            )
            if duplicates:
                raise SubsetPreparationError(
                    f"{source.name} has duplicate rows for IDs: {duplicates[:5]}"
                )

        partial.replace(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise

    return StreamStats(
        source_path=str(source),
        source_size=source.stat().st_size,
        source_sha256=source_hash.hexdigest(),
        output_path=destination.name,
        output_size=destination.stat().st_size,
        output_sha256=output_hash.hexdigest(),
        total_rows=total_rows,
        selected_rows=selected_rows,
        selected_unique_ids=len(counts),
    )
