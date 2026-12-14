'use strict';
// Combine complementary benchmark orders by elapsed time. Verify each recorded
// capture, and never count warm-up work as measured throughput.
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const lab=join(__dirname,'lab','results');
const read=(stem, ext)=>readFileSync(join(lab,stem+'.'+ext),'utf8').trim();
const result=[];
let ref;
for (const mode of ['balanced','full','batchwide']) {
  let count=0, solutions=0, seconds=0, joules=0, maxTemp=0, checked=0;
  for (const order of ['d','e']) {
    const stem=mode+'-'+order;
    const sample=JSON.parse(read(stem,'json'));
    const rows=read(stem,'jsonl').split(/\r?\n/).map(s=>JSON.parse(s));
    const headers=rows.map(r=>r.header).join('\n');
    ref??=headers;
    const verification=JSON.parse(read(stem,'verified').split(/\r?\n/).at(-1));
    const n=rows.reduce((v,r)=>v+r.solutions.length,0);
    if (headers!==ref || !verification.ok || verification.summary.valid!==n ||
        sample.mode!==mode || sample.count!==rows.length-sample.warmup ||
        sample.solutions!==rows.filter(r=>!r.warmup).reduce((v,r)=>v+r.solutions.length,0))
      throw Error('Mismatched input or invalid solutions in '+stem);
    count+=sample.count;
    solutions+=sample.solutions;
    checked+=n;
    seconds+=sample.seconds;
    joules+=sample.power.joules;
    maxTemp=Math.max(maxTemp,sample.maxTemperatureC);
  }
  result.push({mode,count,solutions,checked,seconds,solPerSec:solutions/seconds,avgW:joules/seconds,
    maxTemp,solPerJ:solutions/joules});
}
const [base,full,fast]=result;
console.log(JSON.stringify({result,relativeToBalanced:fast.solPerSec/base.solPerSec,
  relativeToFull:fast.solPerSec/full.solPerSec,efficiencyGain:fast.solPerJ/base.solPerJ-1},null,2));
