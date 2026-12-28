"""Shared candidate journal transition rules for storage and state merge."""
import json

def canonical(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)

def base_projection(row):
    result = {k:v for k,v in row.items() if k not in {'diagnostics_phase','diagnostics_collected_at','available_at','diagnostics_completeness','symbols'}}
    result['symbols'] = [{k:v for k,v in s.items() if k not in {'market_dynamics','market_context','context_15m','context_15m_collected_at'}} for s in row['symbols']]
    return canonical(result)

def reconcile(previous, incoming):
    if canonical(previous) == canonical(incoming):
        return previous
    phases = previous.get('diagnostics_phase'), incoming.get('diagnostics_phase')
    if set(phases) == {'BASE','POST_NOTIFICATION'} and base_projection(previous) == base_projection(incoming):
        return incoming if phases[1] == 'POST_NOTIFICATION' else previous
    if phases == ('POST_NOTIFICATION', 'POST_NOTIFICATION') and base_projection(previous) == base_projection(incoming):
        def semantic(row):
            def strip(value):
                if isinstance(value, dict):
                    return {k: strip(v) for k,v in value.items() if k not in {'available_at','diagnostics_collected_at','computed_at'}}
                if isinstance(value, list):
                    return [strip(v) for v in value]
                return value
            return canonical(strip(row))
        if semantic(previous) == semantic(incoming):
            return min((previous, incoming), key=lambda r: (r.get('available_at') or '', canonical(r)))
    raise ValueError('Conflicting candidate observations: incompatible payloads')


# Observations are stored exclusively in deterministic UTC hourly partitions.
from datetime import datetime, timezone
import logging
import re

MAX_CANDIDATE_BYTES = 80 * 1024 * 1024
_PARTITION = re.compile(r"^(\d{4}-\d{2}-\d{2})-(\d{2})\.jsonl$")
log = logging.getLogger(__name__)


def partition_day(name):
    match = _PARTITION.fullmatch(name)
    if not match:
        raise ValueError(f"candidate_observations accepts only UTC hourly YYYY-MM-DD-HH.jsonl files; unexpected file: {name}")
    day, hour = match.groups()
    datetime.strptime(day, "%Y-%m-%d")
    if not 0 <= int(hour) <= 23:
        raise ValueError(f"Invalid candidate observation UTC hour: {name}")
    return day


def utc_timestamp(value):
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def hourly_name(stamp):
    return utc_timestamp(stamp).strftime("%Y-%m-%d-%H.jsonl")


def validate_partition(name, stamp):
    day = partition_day(name)
    stamp = utc_timestamp(stamp)
    if day != stamp.strftime("%Y-%m-%d"):
        raise ValueError(f"Candidate observation timestamp does not match UTC file date: {name} contains {stamp.isoformat()}")
    if name != hourly_name(stamp):
        raise ValueError(f"Candidate observation timestamp does not match UTC file hour: {name} contains {stamp.isoformat()}")


def candidate_paths(directory, day=None, *, strict=True):
    if not directory.exists():
        return []
    result = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix != ".jsonl":
            continue
        try:
            actual_day = partition_day(path.name)
        except ValueError:
            if strict:
                raise
            continue
        if day is None or day == actual_day:
            result.append(path)
    return result


def candidate_identity(record):
    contract = str(record.get("contract_type") or "").upper()
    if not contract:
        raise ValueError("Candidate observation missing contract_type")
    return contract, utc_timestamp(record["fetched_at"]).isoformat()


def read_candidate_day(directory, day, *, deadline=None, earliest=None, latest=None, predicate=None):
    """Read bounded UTC hourly partitions, reconciling repeated identities.
    A conflicting identity is not valid historical evidence; leave disk intact.
    """
    from time import monotonic
    records, conflicts = {}, set()
    for path in candidate_paths(directory, day, strict=False):
        from datetime import timedelta
        hour = utc_timestamp(path.stem[:-3] + "T" + path.stem[-2:] + ":00:00+00:00")
        if earliest is not None and hour + timedelta(hours=1) <= earliest:
            continue
        if latest is not None and hour > latest:
            continue
        with path.open("rb") as stream:
            for line in stream:
                if deadline is not None and monotonic() >= deadline:
                    return []
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        continue
                    key = candidate_identity(record)
                    validate_partition(path.name, key[1])
                    stamp = utc_timestamp(key[1])
                    if earliest is not None and stamp < earliest:
                        continue
                    if latest is not None and stamp > latest:
                        continue
                    if predicate is not None and not predicate(stamp):
                        continue
                    if key in conflicts:
                        continue
                    if key in records:
                        try:
                            records[key] = reconcile(records[key], record)
                        except (ValueError, KeyError, TypeError):
                            conflicts.add(key)
                            records.pop(key, None)
                            log.warning("Conflicting candidate observation omitted from diagnostics: %s", key)
                    else:
                        records[key] = record
                except (ValueError, TypeError, KeyError, OverflowError):
                    continue
    return sorted(records.values(), key=lambda record: candidate_identity(record)[1])
