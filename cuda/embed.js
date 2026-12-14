// Embed device code in the worker so it never loads kernels from the working directory.
'use strict';
const fs = require('node:fs');
const bytes = fs.readFileSync(process.argv[2]);
const rows = [];
for (let i = 0; i < bytes.length; i += 32)
  rows.push(bytes.subarray(i, i + 32).join(',') + ',');
fs.writeFileSync(process.argv[3], rows.join('\n') + '\n');
