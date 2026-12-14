'use strict';
// Reuse Desktop's pool handshake, parser, share target check and retry logic.
const fs = require('node:fs');
const path = require('node:path');
const net = require('node:net');
const { spawn, execFileSync } = require('node:child_process');
const { randomBytes } = require('node:crypto');
const { PoolMiner, options, qualifies } = require('./src/core/pool.js');

class GraphMiner extends PoolMiner {
  constructor(exe) {
    super();
    this.exe = exe;
  }
  connect(s) {
    s.stats.unacknowledged = (s.stats.unacknowledged || 0) + (s.pending?.size || 0);
    s.jobTarget = null;
    super.connect(s);
    s.socket.setNoDelay(true);
  }
  message(s, msg) {
    // ZIP 301 applies changed targets with the next notification. A late
    // initial target is bound to the already received first job.
    if (msg.method === 'mining.notify') s.jobTarget = s.target;
    super.message(s, msg);
    if (s.job && s.target && !s.jobTarget) s.jobTarget = s.target;
  }
  worker(s, device) {
    const adapter = s.adapters.find(g => g.id === device);
    const child = spawn(this.exe, [String(adapter.cudaIndex)], { windowsHide: true, stdio: 'pipe' });
    const w = { child, error: '' };
    const fifo = [];
    s.workers.push(w);
    s.stats.state = 'Starting workers';
    s.stats.backends[device] = 'CUDA Graphs';
    const live = () => this.session === s && s.workers.includes(w);
    function produce() {
      if (!live() || s.socket.destroyed) return;
      const job = s.job;
      const tail = randomBytes(32 - s.nonce1.length/2).toString('hex');
      const header = job.header + s.nonce1 + tail;
      fifo.push({ job, tail, header, target: s.jobTarget || s.target });
      child.stdin.write(header + '\n');
    }
    child.on('error', err => { w.error = err.message; });
    child.stderr.on('data', chunk => { w.error = (w.error + chunk).slice(-600); });
    child.stdin.on('error', err => { if (live()) { w.error ||= err.message; child.kill(); } });
    child.once('close', code => {
      if (live()) this.stop(w.error.trim() || 'CUDA worker exited with ' + code);
    });
    let buffer = '';
    child.stdout.setEncoding('ascii');
    child.stdout.on('data', chunk => {
      if (!live() || s.socket.destroyed) return;
      buffer += chunk;
      let end;
      while ((end = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, end).trim();
        buffer = buffer.slice(end + 1);
        const item = fifo[0];
        if (!item) return this.stop('Unexpected CUDA response');
        if (line === 'done') {
          fifo.shift();
          s.stats.iterations++;
          s.stats.state = 'Mining';
          produce();
          continue;
        }
        if (!/^solution [0-9a-f]{2688}$/.test(line)) return this.stop('Invalid proof encoding');
        const second = Math.floor(Date.now() / 1000);
        if (s.samples.at(-1)?.second !== second) {
          s.samples.push({ second, count: 0 });
          if (s.samples.length > 900) s.samples.shift();
        }
        s.samples.at(-1).count++;
        s.stats.solutions++;
        const proof = 'fd4005' + line.slice(9);
        if (!qualifies(item.header, proof, item.target)) continue;
        if (item.job !== s.job) { s.stats.discarded++; continue; }
        if (s.pending.size >= 256) return s.socket.destroy(new Error('Share acknowledgements timed out'));
        const id = ++s.id;
        s.pending.set(id, Date.now());
        s.stats.submitted++;
        s.send('mining.submit', [s.worker, item.job.id, item.job.time, item.tail, proof], id);
      }
      if (buffer.length > 2700) this.stop('CUDA response too long');
    });
    // Two graphs execute in order. One extra nonce covers the IPC turnaround.
    const depth = 9;
    for (let i = 0; i < depth; ++i) produce();
  }
}

const pipe = '\\\\.\\pipe\\tcash-graph-miner-gpu01';
const lock = net.createServer(client => client.end());
async function main() {
  const variant = 'batchwide';
  const exe = path.join(__dirname, 'build', variant, 'tcash-fast.exe');
  if (!fs.existsSync(exe)) throw new Error('Run build.cmd before mining.');
  const addressFile = path.join(__dirname, 'receive-address.txt');
  const address = (process.env.TCASH_ADDRESS || (fs.existsSync(addressFile) ?
    fs.readFileSync(addressFile, 'utf8') : '')).trim();
  if (!/^tcpq1[023456789acdefghjklmnpqrstuvwxyz]{59}$/.test(address))
    throw new Error('Set TCASH_ADDRESS or put your public mainnet tcpq1 address in receive-address.txt.');
  const ordinal = process.env.TCASH_DEVICE || '0';
  if (!/^(0|[1-9]\d{0,2})$/.test(ordinal)) throw new Error('Invalid TCASH_DEVICE');
  const inventory = execFileSync(exe, ['--devices'], { windowsHide: true, encoding: 'utf8', timeout: 15000 });
  const device = inventory.split(/\r?\n/).find(line => line.startsWith(ordinal+' 7.5 '));
  if (!device) throw new Error('Expected a CUDA 7.5 device at index ' + ordinal + '. Detected:\n' + inventory);
  const gpu = { id: '0:' + ordinal, name: device.split(' ').slice(2).join(' '), cudaIndex: ordinal };
  const worker = process.env.TCASH_WORKER || 'cuda01';
  const config = options({ url: process.env.TCASH_POOL || 'stratum+tcp://pool.tcash.one:3334',
    worker, device: gpu.id, threads: 0, profile: 'full' });
  const miner = new GraphMiner(exe);
  const key = 'tcash-graph';
  miner.start(key, address, config, [gpu.id], [gpu]);
  function report() {
    const { state, message, backends, iterations, solutions, submitted, accepted, rejected,
      discarded, stale, duplicate, lowDifficulty, reconnects, responseMs, unacknowledged,
      rate, rate5, elapsed, running } = miner.status(key);
    const pending = submitted - accepted - rejected - unacknowledged;
    console.log(JSON.stringify({ time: new Date().toISOString(), worker, variant, state, message, backends,
      iterations, solutions, submitted, accepted, rejected, discarded, stale, duplicate, lowDifficulty,
      reconnects, responseMs, unacknowledged, pending, rate, rate5, elapsed }));
    if (!running) {
      clearInterval(timer);
      lock.close();
      if (state === 'Error') process.exitCode = 1;
    }
  }
  const timer = setInterval(report, 10000);
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGBREAK']) process.once(sig, () => {
    if (miner.running) { miner.stop(); report(); }
  });
  report();
}
if (require.main === module) {
  lock.on('error', e => {
    console.error(e.code === 'EADDRINUSE' ? 'The TCASH miner is already running.' : e.message);
    process.exitCode = 1;
  });
  lock.listen(pipe, () => main().catch(e => {
    console.error(e.message);
    lock.close();
    process.exitCode = 1;
  }));
}
module.exports = { GraphMiner };
