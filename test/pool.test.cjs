'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const { GraphMiner } = require('../mine.cjs');
const { jobFrom, qualifies } = require('../src/core/pool');
const { createHash } = require('node:crypto');

function job(id) {
  return [id, ...[4,32,32,32,4,4].map(n => '00'.repeat(n)), true];
}

test('job header has 108 bytes before the nonce, malformed fields fail', () => {
  assert.equal(jobFrom(job('a')).header.length, 216);
  const malformed = job('b');
  malformed[2] = '00';
  assert.throws(() => jobFrom(malformed));
});

test('a new target applies when the next job arrives', () => {
  const miner = new GraphMiner('unused');
  const s = { authorized: false };
  const send = (method, params) => miner.message(s, {method, params});
  send('mining.set_target', ['01'.repeat(32)]);
  send('mining.notify', job('a'));
  send('mining.set_target', ['02'.repeat(32)]);
  assert.equal(s.jobTarget[0], 1);
  send('mining.notify', job('b'));
  assert.equal(s.jobTarget[0], 2);
});

test('late first target is bound to the first job', () => {
  const miner = new GraphMiner('unused');
  const s = { authorized: false };
  miner.message(s, {method:'mining.notify', params:job('a')});
  miner.message(s, {method:'mining.set_target', params:['03'.repeat(32)]});
  assert.equal(s.jobTarget[0], 3);
});

test('count acknowledgments once and classify stale replies separately', () => {
  const miner = new GraphMiner('unused');
  const s = {authorized:false, pending:new Map([[3,Date.now()],[4,Date.now()]]),
    stats:{accepted:0, rejected:0, stale:0}};
  miner.message(s, {id:3, result:true});
  miner.message(s, {id:3, result:true});
  miner.message(s, {id:4, result:false, error:[21,'job not found']});
  assert.equal(s.stats.accepted, 1);
  assert.equal(s.stats.rejected, 1);
  assert.equal(s.stats.stale, 1);
  assert.equal(s.pending.size, 0);
});

test('accept equality with the share target and reject one less', () => {
  const {header, solutions} = JSON.parse(require('node:fs').readFileSync(
    require('node:path').join(__dirname,'../lab/verify/official-vectors.jsonl'),'utf8'
  ).split(/\r?\n/)[0]);
  const proof = 'fd4005' + solutions[0];
  const hash = bytes => createHash('sha256').update(bytes).digest();
  const target = hash(hash(Buffer.from(header + proof, 'hex'))).reverse();
  const smaller = BigInt('0x'+target.toString('hex'))-1n;
  assert.ok(qualifies(header,proof,target));
  assert.ok(!qualifies(header,proof,Buffer.from(smaller.toString(16).padStart(64,'0'),'hex')));
});
