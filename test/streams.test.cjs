'use strict';
// Offline CUDA tests only. No credentials or Stratum connection required.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { spawnSync } = require('node:child_process');
const vectors = readFileSync(join(__dirname, '../lab/verify/official-vectors.jsonl'), 'utf8')
  .trim().split(/\r?\n/).map(line => JSON.parse(line));
const binary = join(__dirname, '../build/batchv2/tcash-fast.exe');

function solve(streams, input) {
  return spawnSync(binary, ['0'], {
    input, encoding: 'utf8', windowsHide: true, timeout: 30000,
    env: { ...process.env, TCASH_STREAMS: String(streams) },
  });
}

for (const count of [1, 2, 3, 4]) {
  test('preserve nonce order with ' + count + ' stream(s) and a partial final batch', () => {
    // Cross frame boundaries and wrap the frame ring repeatedly. Include
    // zero-proof headers so a misplaced "done" cannot pass by coincidence.
    const sequence = Array.from({ length: 29 }, (_, i) => vectors[i % vectors.length]);
    const result = solve(count, sequence.map(v => v.header + '\n').join(''));
    assert.equal(result.status, 0, result.error?.message || result.stderr);
    const lines = result.stdout.trim().split(/\r?\n/);
    for (const v of sequence) {
      const actual = [];
      while (lines[0]?.startsWith('solution ')) actual.push(lines.shift().slice(9));
      assert.equal(lines.shift(), 'done');
      assert.deepEqual(actual.sort(), [...v.solutions].sort());
    }
    assert.deepEqual(lines, []);
  });
}

test('reject a stream count outside the supported range', () => {
  const result = solve(5, '');
  assert.notEqual(result.status, 0);
  assert.match(result.stderr, /TCASH_STREAMS/);
});
