# Offline TCASH solver verification

Run from this directory with Python 3.10 or newer. The Windows workspace has the pinned `blake3` wheel in `.deps`. To set up a fresh copy:

```powershell
python -m pip install --only-binary=:all: --target .deps -r requirements.txt
```

Verify a captured sample:

```powershell
python verify.py capture.jsonl --min-solutions 1
```

For each input nonce, write one JSON object to the capture. Set `header` to the exact 280-character hexadecimal worker input, including the 32-byte nonce. Set `solutions` to an array of each worker output's 2,688-character hexadecimal value, with its `solution ` prefix removed. On a `done` with no solutions, record an empty array. Include any malformed candidate in the capture if the intention is to catch malformed worker output.

The verifier checks 512 distinct 21-bit big-endian indices, canonical order at each branch, all nine collisions and the zero root. It uses BLAKE3's derive-key mode to regenerate only the 25-byte leaves used in the supplied proof. The optional `target` field takes the 64-character big-endian Stratum target. `meets_target` counts valid solutions whose SHA-256d header hash is at or below that target.

Every output line is JSON. The last line summarizes the run. Exit code 0 means the verification passed, 1 means a case or requested coverage check failed, and 2 means malformed input or a file error. `--min-solutions` applies to the overall capture, so zero-solution cases remain valid.

## Check a fixed-input regression

```powershell
python verify.py official-vectors.jsonl --baseline official-vectors.jsonl --min-solutions 5
python verify.py candidate.jsonl --baseline reference.jsonl
```

`--baseline` requires every reference header exactly once and compares the unordered sets of verified solutions for each header. The bundled vector set has three fixed inputs and five solutions, including an input with no solutions. Use the same exact inputs and nonce schedule for both miners when measuring solution coverage. To check proof correctness while allowing differences in coverage, leave out `--baseline`.

The algorithm and public fixtures come from the TCASH consensus design and pinned Desktop Equihash vectors. [TCASH proof-of-work specification and vectors](https://git.tcash.one/tcash/tcash-core/src/tag/v0.2.0-testnet/docs/plans/PLAN-POW-BLAKE3.md) · [TCASH Desktop worker source](https://git.tcash.one/tcash/tcash-desktop/src/tag/v0.5.1/miners)
