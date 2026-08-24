import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';

export async function ensureDirectory(directory) {
  await mkdir(directory, { recursive: true });
}

export async function readJson(filePath) {
  const content = await readFile(filePath, 'utf8');
  return JSON.parse(content);
}

export async function writeJson(filePath, value) {
  await ensureDirectory(path.dirname(filePath));
  const temporaryPath = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  await writeFile(temporaryPath, `${JSON.stringify(value, null, 2)}\n`, 'utf8');
  await rename(temporaryPath, filePath);
}

export async function writeJsonLines(filePath, values) {
  await ensureDirectory(path.dirname(filePath));
  const content = values.map((value) => JSON.stringify(value)).join('\n');
  await writeFile(filePath, `${content}\n`, 'utf8');
}

export async function readJsonLines(filePath) {
  const content = await readFile(filePath, 'utf8');
  return content
    .split(/\r?\n/)
    .filter(Boolean)
    .map((line) => JSON.parse(line));
}

export function sha256(value) {
  return crypto.createHash('sha256').update(value).digest('hex');
}
