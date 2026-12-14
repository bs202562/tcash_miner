'use strict';

const { spawn } = require('node:child_process');
const { access, mkdir, writeFile } = require('node:fs/promises');
const { join, resolve } = require('node:path');
const { performance } = require('node:perf_hooks');
const { createInterface } = require('node:readline');

const root = __dirname;
const { workerDelay } = require('./src/core/pool.js');
const warmup = 48;
const sampleIntervalMs = 500;
const headerPrefix = Buffer.from(Array.from({ length: 108 }, (_, index) => index));
const nonceTail = Buffer.from('b1b4b7babdc0c3c6c9cccfd2d5d8dbdee1e4e7eaedf0f3f6f9fcff02', 'hex');

function work(index) {
  const header = Buffer.alloc(140);
  headerPrefix.copy(header);
  header.writeUInt32LE(index, 108);
  nonceTail.copy(header, 112);
  return { header: header.toString('hex'), warmup: index < warmup, solutions: [] };
}

function listen(stream, callback) {
  const lines = createInterface({ input: stream, crlfDelay: Infinity });
  lines.on('line', callback);
}

function measurePower() {
  const samples = [];
  let error = '';
  const process = spawn('nvidia-smi', [
    '-i', '0', '--query-gpu=power.draw,temperature.gpu',
    '--format=csv,noheader,nounits', '-lms', String(sampleIntervalMs),
  ], { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });

  const closed = new Promise((resolveClose) => process.once('close', resolveClose));
  process.once('error', (err) => { error = err.message; });
  process.stderr.setEncoding('utf8');
  process.stderr.on('data', (chunk) => { error = (error + chunk).slice(-1000); });
  const number = (field) => field && Number.isFinite(Number(field)) ? Number(field) : null;
  listen(process.stdout, (line) => {
    const [power, temperature] = line.split(',').map((field) => field.trim());
    const watts = number(power);
    const temperatureC = number(temperature);
    if (watts !== null || temperatureC !== null)
      samples.push({ time: performance.now(), watts, temperatureC });
  });

  return {
    samples,
    async stop() {
      if (process.exitCode === null && process.signalCode === null) process.kill();
      await closed;
      return error.trim() || null;
    },
  };
}

function benchmark(executable, mode, args, depth, records) {
  return new Promise((resolveRun, rejectRun) => {
    const pending = [];
    const pace = {};
    let sent = 0;
    let completed = 0;
    let started;
    let finished;
    let timer;
    let stderr = '';
    let failure;
    const child = spawn(executable, args, {
      windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'],
    });
    const watchdog = setTimeout(() => fail(new Error('No worker output for 60 seconds')), 60_000);

    function fail(error) {
      if (failure) return;
      failure = error;
      child.kill();
    }

    function send() {
      if (failure) return;
      while (pending.length < depth && sent < records.length) {
        const record = records[sent++];
        pending.push(record);
        pace.started = performance.now();
        child.stdin.write(record.header + '\n');
      }
      if (sent === records.length && !child.stdin.writableEnded) child.stdin.end();
    }

    child.once('error', fail);
    child.stdin.on('error', fail);
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', (chunk) => { stderr = (stderr + chunk).slice(-2000); });
    child.once('close', (code, signal) => {
      clearTimeout(timer);
      clearTimeout(watchdog);
      if (failure) return rejectRun(failure);
      if (code !== 0 || completed !== records.length) {
        return rejectRun(new Error(
          `Worker exited (${signal ?? code}) after ${completed}/${records.length} headers` +
          (stderr ? `\n${stderr.trim()}` : ''),
        ));
      }
      resolveRun({ started, finished, stderr: stderr.trim() || null });
    });

    listen(child.stdout, (line) => {
      if (failure || !line.trim()) return;
      watchdog.refresh();
      if (line.startsWith('solution ') && pending.length) {
        pending[0].solutions.push(line.slice(9).trim());
        return;
      }
      if (line !== 'done' || !pending.length) {
        fail(new Error(`Unexpected worker output: ${line.slice(0, 160)}`));
        return;
      }
      const now = performance.now();
      pending.shift();
      completed++;
      if (completed === warmup) started = now;
      if (completed === records.length) {
        finished = now;
        return;
      }
      const delay = mode === 'balanced' ? workerDelay(pace, mode, now) : 0;
      if (delay >= 1) timer = setTimeout(send, delay);
      else send();
    });

    send();
  });
}

function powerMetrics(samples, started, finished, monitorError) {
  const during = samples.filter(({ time }) => time >= started && time <= finished);
  const power = during.filter(({ watts }) => watts !== null);
  const temperatures = during.map(({ temperatureC }) => temperatureC).filter(Number.isFinite);
  let joules = null;
  if (power.length) {
    let wattMs = power[0].watts * (power[0].time - started);
    for (let index = 1; index < power.length; index++) {
      const previous = power[index - 1];
      const current = power[index];
      wattMs += (previous.watts + current.watts) / 2 * (current.time - previous.time);
    }
    const last = power.at(-1);
    wattMs += last.watts * (finished - last.time);
    joules = wattMs / 1000;
  }
  return {
    intervalMs: sampleIntervalMs,
    samples: during.map(({ time, ...values }) => ({ elapsedMs: time - started, ...values })),
    averageWatts: joules === null ? null : joules * 1000 / (finished - started),
    joules,
    maxTemperatureC: temperatures.length ? Math.max(...temperatures) : null,
    error: monitorError,
  };
}

async function main() {
  const [mode, countText = '1024', outputLabel = mode, ...extra] = process.argv.slice(2);
  const safeName = /^[a-z0-9][a-z0-9_-]*$/i;
  const count = Number(countText);
  if (extra.length || !safeName.test(mode ?? '') || !safeName.test(outputLabel ?? '') ||
      !/^\d+$/.test(countText) || !Number.isSafeInteger(count) || count < 1 ||
      count > 2 ** 32 - warmup) {
    throw new Error('Usage: node fast-miner/bench.cjs <mode> [count=1024] [outputLabel=mode]');
  }

  const stock = mode === 'balanced' || mode === 'full';
  const executable = stock
    ? process.env.TCASH_STOCK
    : join(__dirname, 'build', mode, 'tcash-fast.exe');
  if (!executable) throw new Error('Set TCASH_STOCK to the full path of the optional official CUDA worker.');
  await access(executable);
  const records = Array.from({ length: count + warmup }, (_, index) => work(index));
  const telemetry = measurePower();
  let timing;
  let monitorError;
  try {
    timing = await benchmark(executable, mode, stock ? ['0', '0'] : ['0'], stock ? 1 : mode.startsWith('batch') ? 9 : 3, records);
  } finally {
    monitorError = await telemetry.stop();
  }

  const seconds = (timing.finished - timing.started) / 1000;
  const measured = records.slice(warmup);
  const solutions = measured.reduce((sum, record) => sum + record.solutions.length, 0);
  const power = powerMetrics(telemetry.samples, timing.started, timing.finished, monitorError);
  const result = {
    mode,
    count,
    warmup,
    seconds,
    solutions,
    solutionsPerSecond: solutions / seconds,
    iterationsPerSecond: count / seconds,
    solutionsPerJoule: power.joules > 0 ? solutions / power.joules : null,
    averageWatts: power.averageWatts,
    maxTemperatureC: power.maxTemperatureC,
    power,
    workerStderr: timing.stderr,
  };
  const output = join(root, 'lab', 'results');
  await mkdir(output, { recursive: true });
  const samples = records.map((record) => JSON.stringify(record)).join('\n') + '\n';
  await writeFile(join(output, outputLabel + '.jsonl'), samples);
  await writeFile(join(output, outputLabel + '.json'), JSON.stringify(result, null, 2) + '\n');
  const { power: telemetryDetails, ...summary } = result;
  console.log(JSON.stringify({ ...summary, powerSamples: telemetryDetails.samples.length }, null, 2));
}

main().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
