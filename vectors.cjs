'use strict';
// Fixed official vector coverage. A solver can legitimately find a subset.
const { readFileSync, writeFileSync, mkdirSync } = require('node:fs');
const { join } = require('node:path');
const { spawnSync } = require('node:child_process');
const path = join(__dirname,'lab');
mkdirSync(join(path,'results'), {recursive:true});
const inputs = readFileSync(join(path,'verify','official-vectors.jsonl'),'utf8').trim().split(/\r?\n/).map(s=>JSON.parse(s));
for (const mode of (process.argv.length > 2 ? process.argv.slice(2) : ['batchwide'])) {
  if (!/^[a-z0-9_-]+$/i.test(mode)) throw new Error('Bad build');
  const stock = mode === 'full';
  const exe = stock ? process.env.TCASH_STOCK
    : join(__dirname,'build',mode,'tcash-fast.exe');
  if (!exe) throw new Error('Set TCASH_STOCK for the optional official CUDA worker.');
  const res = spawnSync(exe,stock ? ['0','0'] : ['0'],{
    input: inputs.map(v => v.header + '\n').join(''), encoding:'utf8', windowsHide:true, timeout:15000
  });
  if (res.status !== 0) throw new Error(mode + ': ' + (res.error || res.stderr || res.status));
  const capture = inputs.map(({header})=>({header,solutions:[]}));
  let i=0;
  for (const line of res.stdout.trim().split(/\r?\n/)) {
    if (line === 'done') { ++i; continue; }
    const proof = line.slice(9);
    if (!line.startsWith('solution ') || !inputs[i].solutions.includes(proof) ||
        capture[i].solutions.includes(proof)) throw new Error('Unexpected solution from ' + mode);
    capture[i].solutions.push(proof);
  }
  if (i!==inputs.length) throw new Error('Short response from ' + mode);
  writeFileSync(join(path,'results',mode+'-vectors.jsonl'),capture.map(s=>JSON.stringify(s)+'\n').join(''));
  console.log(mode, capture.map((r,i)=>r.solutions.length+'/'+inputs[i].solutions.length).join(' '));
}
