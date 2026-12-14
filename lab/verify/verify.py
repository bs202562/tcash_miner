"""Verify captured TCASH solver output offline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


LOCAL_DEPS = Path(__file__).with_name(".deps")
if LOCAL_DEPS.is_dir():
    sys.path.insert(0, str(LOCAL_DEPS))

from blake3 import blake3


CONTEXT = "TCASH 2026-12-06 Equihash 200,9 list hash"
HEADER_BYTES = 140
SOLUTION_BYTES = 1344
INDEX_COUNT = 512
INDEX_BITS = 21
INDEX_MASK = (1 << INDEX_BITS) - 1
PACKED_SOLUTION_LENGTH = bytes.fromhex("fd4005")


def decode_hex(value, length, label):
    if (
        not isinstance(value, str)
        or len(value) != 2 * length
        or re.fullmatch(r"[0-9a-fA-F]+", value) is None
    ):
        raise ValueError(f"{label} must be {length} bytes of hex")
    return bytes.fromhex(value)


def unpack_indices(solution):
    packed = int.from_bytes(solution, "big")
    return [
        (packed >> shift) & INDEX_MASK
        for shift in range((INDEX_COUNT - 1) * INDEX_BITS, -1, -INDEX_BITS)
    ]


class HeaderVerifier:
    def __init__(self, header):
        self.header = header
        self.state = blake3(header, derive_key_context=CONTEXT)
        self.list_calls = {}

    def leaf(self, index):
        group, half = divmod(index, 2)
        if group not in self.list_calls:
            state = self.state.copy()
            state.update(group.to_bytes(4, "little"))
            self.list_calls[group] = state.digest(length=50)
        start = half * 25
        return int.from_bytes(self.list_calls[group][start:start + 25], "big")

    def verify(self, solution):
        indices = unpack_indices(solution)
        if len(set(indices)) != INDEX_COUNT:
            raise ValueError("duplicate Equihash index")

        for round_number in range(1, 10):
            group_size = 1 << round_number
            right = group_size // 2
            for start in range(0, INDEX_COUNT, group_size):
                if indices[start] >= indices[start + right]:
                    raise ValueError(f"noncanonical index order in round {round_number}")

        hashes = [self.leaf(index) for index in indices]
        for round_number in range(1, 10):
            hashes = [left ^ right for left, right in zip(hashes[::2], hashes[1::2])]
            remaining_bits = 200 - 20 * round_number
            for pair, value in enumerate(hashes):
                if value >> remaining_bits:
                    raise ValueError(f"collision failed in round {round_number}, pair {pair}")
        if hashes[0]:
            raise ValueError("nonzero Equihash root")

    def work_hash(self, solution):
        preimage = self.header + PACKED_SOLUTION_LENGTH + solution
        return sha256(sha256(preimage).digest()).digest()[::-1]


def read_cases(stream):
    for line_number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
            if not isinstance(case, dict) or not isinstance(case.get("solutions"), list):
                raise ValueError("expected an object with a header and a solutions array")
            header = decode_hex(case.get("header"), HEADER_BYTES, "header")
        except ValueError as error:
            raise ValueError(f"line {line_number}: {error}") from error
        yield line_number, header, case


def load_baseline(filename):
    baseline = {}
    with filename.open(encoding="utf-8-sig") as stream:
        for line, header, case in read_cases(stream):
            if header in baseline:
                raise ValueError(f"baseline line {line}: duplicate header")
            baseline[header] = {
                decode_hex(value, SOLUTION_BYTES, "baseline solution")
                for value in case["solutions"]
            }
    if not baseline:
        raise ValueError("baseline contains no cases")
    return baseline


def check_case(line, header, case):
    verifier = HeaderVerifier(header)
    target = decode_hex(case["target"], 32, "target") if "target" in case else None
    result = {"line": line, "candidates": len(case["solutions"]), "valid": 0, "errors": []}
    valid = set()
    if target is not None:
        result["meets_target"] = 0
    for position, value in enumerate(case["solutions"], 1):
        try:
            solution = decode_hex(value, SOLUTION_BYTES, "solution")
            if solution in valid:
                raise ValueError("duplicate solution in worker response")
            verifier.verify(solution)
        except ValueError as error:
            result["errors"].append(f"solution {position}: {error}")
            continue
        valid.add(solution)
        if target is not None and verifier.work_hash(solution) <= target:
            result["meets_target"] += 1
    result["valid"] = len(valid)
    return result, valid


def run(stream, baseline, min_solutions):
    total = {"cases": 0, "candidates": 0, "valid": 0, "failed_cases": 0}
    seen = set()
    for line, header, case in read_cases(stream):
        try:
            result, valid = check_case(line, header, case)
        except ValueError as error:
            raise ValueError(f"line {line}: {error}") from error
        if baseline is not None:
            if header in seen:
                result["errors"].append("duplicate capture header")
            if header not in baseline:
                result["errors"].append("header absent from baseline")
            else:
                expected = baseline[header]
                missing, extra = expected - valid, valid - expected
                result["baseline_missing"] = len(missing)
                result["baseline_extra"] = len(extra)
                if missing or extra:
                    result["errors"].append("verified solution set differs from baseline")
            seen.add(header)
        total["cases"] += 1
        total["candidates"] += result["candidates"]
        total["valid"] += result["valid"]
        total["failed_cases"] += bool(result["errors"])
        if "meets_target" in result:
            total["meets_target"] = total.get("meets_target", 0) + result["meets_target"]
        print(json.dumps(result))
    if baseline is not None:
        total["baseline_headers_missing"] = len(set(baseline) - seen)
    success = bool(
        total["cases"]
        and not total["failed_cases"]
        and not total.get("baseline_headers_missing")
        and total["valid"] >= min_solutions
    )
    print(json.dumps({"summary": total, "ok": success}))
    return 0 if success else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", nargs="?", default="-", help="JSONL file, or - for stdin")
    parser.add_argument("--baseline", type=Path, help="require exact fixed-header solution sets")
    parser.add_argument("--min-solutions", type=int, default=0, help="minimum valid total")
    args = parser.parse_args()
    if args.min_solutions < 0:
        parser.error("--min-solutions must be nonnegative")
    try:
        baseline = load_baseline(args.baseline) if args.baseline is not None else None
        if args.capture == "-":
            return run(sys.stdin, baseline, args.min_solutions)
        with open(args.capture, encoding="utf-8-sig") as stream:
            return run(stream, baseline, args.min_solutions)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
