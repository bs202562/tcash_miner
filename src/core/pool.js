'use strict';
// Based on TCASH Desktop 0.5.1, MIT. Modified 2026-12-15 to use a standalone CUDA host.

const net = require('node:net');
const tls = require('node:tls');
const crypto = require('node:crypto');
const { availableParallelism } = require('node:os');
const { version } = require('../../package.json');
const { readPoolStats, dailyEstimate } = require('./pool-stats');
const duty = new Map([['quiet', 0.4], ['balanced', 0.75], ['full', 1]]);

// Accumulate fractional waits and credit timer overshoot on the next iteration.
function workerDelay(worker, profile, now) {
  const fraction = duty.get(profile) ?? 1;
  if (profile !== worker.profile || worker.balance == null) {
    worker.profile = profile;
    worker.balance = 0;
  }
  const work = now - worker.started;
  const idle = worker.finished == null ? 0 : worker.started - worker.finished;
  worker.finished = now;
  if (fraction === 1) return 0;
  // Limit catch-up after an unusually long scheduling stall.
  worker.balance = Math.max(-10, worker.balance - idle);
  worker.balance += work * (1 / fraction - 1);
  return Math.floor(worker.balance);
}

function energyOptions(data) {
  if (data.thermalLimit !== undefined && !['fair', 'serious'].includes(data.thermalLimit))
    throw new Error('Choose a valid thermal limit.');
  if (data.profile !== undefined && !duty.has(data.profile))
    throw new Error('Choose a valid power profile.');
  if (data.pauseOnBattery !== undefined && typeof data.pauseOnBattery !== 'boolean')
    throw new Error('Choose whether to pause on battery.');
  return {
    ...(data.thermalLimit !== undefined && { thermalLimit: data.thermalLimit }),
    ...(data.profile !== undefined && { profile: data.profile }),
    ...(data.pauseOnBattery !== undefined && { pauseOnBattery: data.pauseOnBattery }),
  };
}

function endpoint(value) {
  const url = new URL(value);
  if (
    !['stratum+tcp:', 'stratum+tls:'].includes(url.protocol) ||
    !url.hostname ||
    !url.port ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    !['', '/'].includes(url.pathname)
  )
    throw new Error('Enter a Stratum pool URL with a hostname and port.');
  return {
    host: url.hostname.replace(/^\[|\]$/g, ''),
    port: Number(url.port),
    secure: url.protocol === 'stratum+tls:',
  };
}
function options(data) {
  if (typeof data.url !== 'string' || data.url.length > 512)
    throw new Error('Enter a pool URL.');
  endpoint(data.url);
  if (
    typeof data.worker !== 'string' ||
    !/^[a-zA-Z0-9_-]{1,48}$/.test(data.worker)
  )
    throw new Error(
      'Use 1–48 letters, numbers, underscores or hyphens for the worker name.',
    );
  if (
    typeof data.device !== 'string' ||
    !/^(cpu|all|\d{1,3}:\d{1,3}|cuda:[a-f0-9]{32})$/.test(data.device)
  )
    throw new Error('Select a mining device.');
  if (
    !Number.isInteger(data.threads) ||
    data.threads < (data.device === 'cpu' ? 1 : 0) ||
    data.threads > availableParallelism()
  )
    throw new Error('Choose a valid CPU thread count.');
  return {
    url: data.url,
    worker: data.worker,
    device: data.device,
    threads: data.threads,
    ...energyOptions(data),
  };
}
function hex(s, bytes) {
  return (
    typeof s === 'string' && s.length === bytes * 2 && /^[0-9a-f]+$/i.test(s)
  );
}
function jobFrom(params) {
  if (
    !Array.isArray(params) ||
    typeof params[0] !== 'string' ||
    params[0].length > 256 ||
    ![4, 32, 32, 32, 4, 4].every((size, i) => hex(params[i + 1], size))
  )
    throw new Error('Pool sent an invalid Equihash job.');
  return {
    id: params[0],
    header: params.slice(1, 7).join('').toLowerCase(),
    time: params[5],
  };
}
function qualifies(header, proof, target) {
  const first = crypto
    .createHash('sha256')
    .update(Buffer.from(header + proof, 'hex'))
    .digest();
  return (
    crypto
      .createHash('sha256')
      .update(first)
      .digest()
      .reverse()
      .compare(target) <= 0
  );
}

// One explicitly started session, scoped to the selected wallet and the desktop process.
class PoolMiner {
  constructor() {
    this.session = null;
    this.last = null;
    this.powerState = {};
  }
  power(changes) {
    Object.assign(this.powerState, changes);
    this.updatePower();
  }
  async estimate(wallet) {
    const s = this.session;
    if (!s || s.wallet !== wallet.id) throw new Error('No pool session for this wallet.');
    const snapshot = await readPoolStats(wallet.network, s.config.url);
    if (this.session !== s) throw new Error('The pool session changed.');
    s.snapshot = snapshot;
  }
  control(wallet, changes) {
    const s = this.session;
    if (!s || s.wallet !== wallet) throw new Error('No pool session for this wallet.');
    if (typeof changes.paused === 'boolean') s.manualPause = changes.paused;
    const options = energyOptions(changes);
    Object.assign(s.config, options);
    Object.assign(s.stats, options);
    this.updatePower();
    return options;
  }
  updatePower() {
    const s = this.session;
    if (!s) return;
    const power = this.powerState;
    let reason = '';
    if (s.manualPause) reason = 'Paused by you';
    else if (power.suspended) reason = 'Computer asleep';
    else if (['serious', 'critical'].includes(power.thermalState) ||
             (s.config.thermalLimit === 'fair' && power.thermalState === 'fair'))
      reason = 'Waiting for the computer to cool down';
    else if (power.onBattery && s.config.pauseOnBattery !== false) reason = 'Waiting for external power';
    if (reason) {
      if (!s.stats.pauseReason) {
        clearTimeout(s.retry);
        const socket = s.socket;
        s.socket = null; // Invalidate callbacks before disconnecting.
        socket?.destroy();
        this.killWorkers(s);
        s.target = null;
        s.stats.state = 'Paused';
      }
      s.stats.pauseReason = reason;
    } else if (s.stats.pauseReason) {
      s.stats.pauseReason = '';
      s.stats.state = 'Connecting';
      s.stats.reconnects++;
      this.connect(s);
    }
    s.stats.manualPause = !!s.manualPause;
    s.stats.onBattery = power.onBattery;
    s.stats.thermalState = power.thermalState;
  }
  get running() {
    return this.session !== null;
  }
  status(id) {
    const s = this.session;
    if (!s || s.wallet !== id)
      return this.last?.wallet === id ? this.last : null;
    const now = Date.now();
    const second = Math.floor(now / 1000);
    s.samples = s.samples.filter(x => x.second > second - 900);
    const rateFor = (seconds) => s.samples.reduce((n, b) =>
      n + (b.second > second - seconds ? b.count : 0), 0) /
      Math.max(1, Math.min(seconds, (now - s.started) / 1000));
    const rate = rateFor(60);
    const rate15 = rateFor(900);
    const probability = s.target
      ? Number(BigInt('0x' + s.target.toString('hex')) + 1n) / 2 ** 256 : 0;
    return {
      ...s.stats,
      rate, rate5: rateFor(300), rate15,
      snapshot: s.snapshot,
      grossDaily: s.stats.state === 'Mining' ? dailyEstimate(s.snapshot, rate15, now) : null,
      secondsPerShare: rate && probability && s.stats.state === 'Mining' ? 1 / (rate * probability) : null,
      elapsed: Math.max(0, Math.floor((now - s.started) / 1000)),
      running: true,
    };
  }
  start(wallet, address, config, gpuIds = config.device === 'cpu' ? [] : [config.device], adapters = []) {
    if (this.session) throw new Error('Stop the running pool miner first.');
    const s = {
      wallet,
      config,
      gpuIds,
      adapters,
      address,
      worker: address + '.' + config.worker,
      started: Date.now(),
      samples: [],
      workers: [],
      retry: null,
      stats: {
        state: 'Connecting',
        accepted: 0,
        rejected: 0,
        stale: 0,
        duplicate: 0,
        lowDifficulty: 0,
        discarded: 0,
        submitted: 0,
        iterations: 0,
        solutions: 0,
        gpuIds,
        backends: {},
        reconnects: 0,
        address,
        ...config,
        message: '',
      },
    };
    this.last = null;
    this.session = s;
    this.updatePower();
    if (!s.stats.pauseReason) this.connect(s);
  }
  stop(reason = 'Stopped') {
    const s = this.session;
    if (!s) return;
    this.last = {
      ...this.status(s.wallet),
      wallet: s.wallet,
      state: reason === 'Stopped' ? 'Stopped' : 'Error',
      message: reason === 'Stopped' ? '' : reason,
      running: false,
      secondsPerShare: null,
      grossDaily: null,
    };
    this.session = null;
    clearTimeout(s.retry);
    s.socket?.destroy();
    this.killWorkers(s);
  }
  killWorkers(s) {
    for (const w of s.workers) {
      clearTimeout(w.delay);
      w.child.kill();
      w.child.stdin.destroy();
    }
    s.workers = [];
  }
  connect(s) {
    const address = endpoint(s.config.url);
    const socket = address.secure
      ? tls.connect({
          host: address.host,
          port: address.port,
          ...(net.isIP(address.host) ? {} : { servername: address.host }),
        })
      : net.createConnection({ host: address.host, port: address.port });
    s.socket = socket;
    s.job = null;
    s.target = null;
    s.nonce1 = null;
    s.authorized = false;
    s.pending = new Map();
    s.id = 2;
    const live = () => this.session === s && s.socket === socket;
    const send = (method, params, id) =>
      socket.write(JSON.stringify({ id, method, params }) + '\n');
    s.send = send;
    socket.setTimeout(90000, () =>
      socket.destroy(new Error('Pool connection timed out.')),
    );
    socket.once(address.secure ? 'secureConnect' : 'connect', () => {
      if (!live()) return;
      s.stats.state = 'Authorizing';
      s.stats.message = '';
      send(
        'mining.subscribe',
        ['tcash-miner/' + version, null, address.host, String(address.port)],
        1,
      );
      send('mining.authorize', [s.worker, 'x'], 2);
    });
    let buffer = '';
    socket.setEncoding('utf8');
    socket.on('data', (chunk) => {
      if (!live()) return;
      try {
        buffer += chunk;
        let end;
        while ((end = buffer.indexOf('\n')) >= 0) {
          if (end > 65536) throw new Error('Pool message too large.');
          const line = buffer.slice(0, end).trim();
          buffer = buffer.slice(end + 1);
          if (line) this.message(s, JSON.parse(line));
          if (!live()) return;
        }
        if (buffer.length > 65536) throw new Error('Pool message too large.');
      } catch (e) {
        this.stop('Pool protocol error: ' + e.message);
      }
    });
    socket.on('error', (e) => {
      if (live()) s.stats.message = e.message;
    });
    socket.once('close', () => {
      if (!live()) return;
      this.killWorkers(s);
      s.stats.state = 'Reconnecting';
      s.stats.reconnects++;
      s.retry = setTimeout(() => {
        if (live()) this.connect(s);
      }, 5000);
    });
  }
  message(s, msg) {
    if (msg.method === 'mining.notify') s.job = jobFrom(msg.params);
    else if (msg.method === 'mining.set_target') {
      if (!hex(msg.params?.[0], 32)) throw new Error('Invalid pool target.');
      s.target = Buffer.from(msg.params[0], 'hex');
    } else if (msg.id === 1) {
      const n = msg.result?.[1];
      if (
        typeof n !== 'string' ||
        n.length > 48 ||
        n.length % 2 ||
        !/^[a-f0-9]*$/i.test(n)
      )
        throw new Error('Invalid pool subscription.');
      s.nonce1 = n.toLowerCase();
    } else if (msg.id === 2) {
      if (msg.result !== true)
        throw new Error('Pool rejected the payout address or worker name.');
      s.authorized = true;
    } else if (s.pending.has(msg.id)) {
      s.stats.responseMs = Math.max(0, Date.now() - s.pending.get(msg.id));
      s.pending.delete(msg.id);
      if (msg.result === true) s.stats.accepted++;
      else {
        s.stats.rejected++;
        // S-NOMP uses 21 for expired or unknown job IDs, 22 for duplicates,
        // and 23 for shares below the requested difficulty.
        if (msg.error?.[0] === 21) s.stats.stale++;
        else if (msg.error?.[0] === 22) s.stats.duplicate++;
        else if (msg.error?.[0] === 23) s.stats.lowDifficulty++;
        s.stats.message = String(msg.error?.[1] || 'Share rejected').slice(
          0,
          200,
        );
      }
    }
    if (!s.authorized || !s.job || !s.target || s.nonce1 === null) return;
    if (!s.workers.length) {
      for (let i = 0; i < s.config.threads; i++) this.worker(s, 'cpu');
      for (const id of s.gpuIds) this.worker(s, id);
    }
  }
  worker() { throw new Error('Implement a CUDA worker in a subclass.'); }
}
module.exports = { PoolMiner, workerDelay, options, jobFrom, qualifies };
