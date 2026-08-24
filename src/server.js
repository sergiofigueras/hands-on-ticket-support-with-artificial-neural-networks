import http from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { RulesEngine } from './models/rulesEngine.js';
import { loadModelBundle } from './models/modelBundle.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MIME_TYPES = new Map([
  ['.html', 'text/html; charset=utf-8'],
  ['.js', 'text/javascript; charset=utf-8'],
  ['.css', 'text/css; charset=utf-8'],
  ['.json', 'application/json; charset=utf-8'],
  ['.svg', 'image/svg+xml'],
  ['.png', 'image/png'],
]);

function sendJson(response, statusCode, payload) {
  const body = JSON.stringify(payload, null, 2);
  response.writeHead(statusCode, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(body),
    'cache-control': 'no-store',
    'access-control-allow-origin': '*',
  });
  response.end(body);
}

async function readBody(request, limitBytes = 1_000_000) {
  const chunks = [];
  let total = 0;
  for await (const chunk of request) {
    total += chunk.length;
    if (total > limitBytes) throw new Error('Request body exceeds the 1 MB limit.');
    chunks.push(chunk);
  }
  const text = Buffer.concat(chunks).toString('utf8');
  if (!text) return {};
  try {
    return JSON.parse(text);
  } catch {
    throw new Error('Request body must contain valid JSON.');
  }
}

async function serveStatic(response, publicDirectory, pathname) {
  const requested = pathname === '/' ? '/index.html' : pathname;
  const publicRoot = path.resolve(publicDirectory);
  const candidate = path.resolve(publicRoot, `.${requested}`);
  const relative = path.relative(publicRoot, candidate);
  if (relative.startsWith('..') || path.isAbsolute(relative)) return false;

  try {
    const information = await stat(candidate);
    if (!information.isFile()) return false;
    const content = await readFile(candidate);
    response.writeHead(200, {
      'content-type': MIME_TYPES.get(path.extname(candidate)) ?? 'application/octet-stream',
      'content-length': content.length,
      'cache-control': path.extname(candidate) === '.html' ? 'no-store' : 'public, max-age=300',
    });
    response.end(content);
    return true;
  } catch {
    return false;
  }
}

export async function createApplication({
  artifactsDirectory = process.env.ARTIFACTS_DIR ?? path.join(root, 'artifacts'),
  publicDirectory = path.join(root, 'public'),
} = {}) {
  const bundle = await loadModelBundle(artifactsDirectory);
  const rules = new RulesEngine();

  const handler = async (request, response) => {
    const url = new URL(request.url, 'http://localhost');

    if (request.method === 'OPTIONS') {
      response.writeHead(204, {
        'access-control-allow-origin': '*',
        'access-control-allow-methods': 'GET,POST,OPTIONS',
        'access-control-allow-headers': 'content-type',
      });
      response.end();
      return;
    }

    try {
      if (request.method === 'GET' && url.pathname === '/health') {
        sendJson(response, 200, {
          status: 'ok',
          modelVersion: bundle.metadata.modelVersion,
          engines: ['rules', 'machine_learning', 'neural_network'],
        });
        return;
      }

      if (request.method === 'GET' && url.pathname === '/v1/models/metrics') {
        sendJson(response, 200, bundle.metrics);
        return;
      }

      if (request.method === 'GET' && url.pathname === '/v1/models/metadata') {
        sendJson(response, 200, bundle.metadata);
        return;
      }

      if (request.method === 'GET' && url.pathname === '/v1/models/training-history') {
        sendJson(response, 200, bundle.trainingHistory);
        return;
      }

      if (request.method === 'POST' && url.pathname.startsWith('/v1/tickets/classify/')) {
        const ticket = await readBody(request);
        const engineName = url.pathname.split('/').at(-1);

        if (engineName === 'rules') {
          sendJson(response, 200, rules.classify(ticket));
          return;
        }
        if (engineName === 'ml') {
          sendJson(response, 200, bundle.machineLearning.classify(ticket));
          return;
        }
        if (engineName === 'neural') {
          sendJson(response, 200, bundle.neuralNetwork.classify(ticket));
          return;
        }
        if (engineName === 'compare') {
          const comparisonStarted = process.hrtime.bigint();
          const predictions = {
            rules: rules.classify(ticket),
            machineLearning: bundle.machineLearning.classify(ticket),
            neuralNetwork: bundle.neuralNetwork.classify(ticket),
          };
          sendJson(response, 200, {
            ticketId: ticket.id ?? null,
            predictions,
            agreement: new Set(Object.values(predictions).map(({ category }) => category)).size === 1,
            totalLatencyMs: Number(process.hrtime.bigint() - comparisonStarted) / 1e6,
          });
          return;
        }

        sendJson(response, 404, { error: `Unknown classifier engine: ${engineName}` });
        return;
      }

      if (request.method === 'GET' && await serveStatic(response, publicDirectory, url.pathname)) return;
      sendJson(response, 404, { error: 'Route not found.' });
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Unexpected error.';
      const statusCode = error instanceof TypeError || /JSON|body|Ticket|customerTier|previousTickets/.test(message) ? 400 : 500;
      sendJson(response, statusCode, { error: message });
    }
  };

  return {
    handler,
    bundle,
    rules,
    server: http.createServer(handler),
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const port = Number(process.env.PORT ?? 3000);
  const { server, bundle } = await createApplication();
  server.listen(port, '0.0.0.0', () => {
    console.log(`Support Ticket AI Benchmark listening on http://127.0.0.1:${port}`);
    console.log(`Loaded model ${bundle.metadata.modelVersion}`);
  });
}
