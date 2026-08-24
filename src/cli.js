import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { RulesEngine } from './models/rulesEngine.js';
import { loadModelBundle } from './models/modelBundle.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function usage() {
  console.log('Usage: node src/cli.js <ticket.json> [--engine rules|ml|neural|compare]');
}

const args = process.argv.slice(2);
if (args.length === 0 || args.includes('--help')) {
  usage();
  process.exit(args.length === 0 ? 1 : 0);
}

const inputPath = path.resolve(args[0]);
let engineName = 'compare';
const engineIndex = args.indexOf('--engine');
if (engineIndex >= 0) engineName = args[engineIndex + 1];

const ticket = JSON.parse(await readFile(inputPath, 'utf8'));
const bundle = await loadModelBundle(process.env.ARTIFACTS_DIR ?? path.join(root, 'artifacts'));
const rules = new RulesEngine();

const result = engineName === 'rules'
  ? rules.classify(ticket)
  : engineName === 'ml'
    ? bundle.machineLearning.classify(ticket)
    : engineName === 'neural'
      ? bundle.neuralNetwork.classify(ticket)
      : {
          ticketId: ticket.id ?? null,
          predictions: {
            rules: rules.classify(ticket),
            machineLearning: bundle.machineLearning.classify(ticket),
            neuralNetwork: bundle.neuralNetwork.classify(ticket),
          },
        };

console.log(JSON.stringify(result, null, 2));
