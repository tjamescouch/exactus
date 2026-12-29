import {readFileSync} from 'node:fs';
import {run} from './jobs.mjs';
process.stdout.write(JSON.stringify(await run(JSON.parse(readFileSync(0, 'utf8')))));
