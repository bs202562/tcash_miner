'use strict';

// Zebra's TCASH consensus vectors (parameters/network/tests/tcash.rs).
// Height 1 activates NU7, with 25 s target spacing and no funding streams.
function subsidy(height) {
  const era = Math.floor((height + 5) / 5040000);
  return Math.floor(208333333 / 2 ** era) / 100000000;
}

function officialPool(network, url) {
  if (!['testnet', 'mainnet'].includes(network)) return null;
  const host = network === 'testnet' ? 'testnet-pool.tcash.one' : 'pool.tcash.one';
  return new URL(url).hostname.toLowerCase() === host ? host : null;
}

function poolSnapshot(data, network, now = Date.now()) {
  const p = data?.pools?.['tcash_' + network];
  const networkRate = Number(p?.poolStats?.networkSols);
  const height = Number(p?.poolStats?.networkBlocks);
  const time = data?.time * 1000;
  if (data?.hashrateUnit !== 'Sol/s' || p?.symbol !== 'TCSH' ||
      !Number.isSafeInteger(height) || height < 1 || height > 0xffffffff ||
      !Number.isFinite(networkRate) || networkRate <= 0 ||
      !Number.isSafeInteger(time) || time > now + 60000 || now - time > 300000)
    throw new Error('Current network rate unavailable. Check the system clock or try again later.');
  return { networkRate, time, height, reward: subsidy(height + 1) };
}

async function readPoolStats(network, url) {
  const host = officialPool(network, url);
  if (!host) throw new Error('Daily estimates require the official pool.');
  // Never forward the worker name, payout address, custom endpoint or credentials.
  const response = await fetch('https://' + host + '/api/stats', {
    redirect: 'error', credentials: 'omit', signal: AbortSignal.timeout(8000),
  });
  if (!response.ok) throw new Error('Pool statistics unavailable.');
  const parts = [];
  let length = 0;
  for await (const bytes of response.body) {
    length += bytes.length;
    if (length > 4194304) throw new Error('Pool statistics response too large.');
    parts.push(bytes);
  }
  return poolSnapshot(JSON.parse(Buffer.concat(parts).toString()), network);
}

function dailyEstimate(stats, rate, now = Date.now()) {
  if (!stats || now - stats.time > 300000 || stats.time > now + 60000 ||
      !Number.isFinite(rate) || rate <= 0 || rate > stats.networkRate) return null;
  return stats.reward * (86400 / 25) * (rate / stats.networkRate);
}

module.exports = { dailyEstimate, officialPool, poolSnapshot, readPoolStats, subsidy };
