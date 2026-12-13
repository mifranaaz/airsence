import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const cache = new Map();

export function loadBundle(filename) {
  if (cache.has(filename)) return cache.get(filename);
  const candidates = [
    path.join(process.cwd(), 'api', '_bundle', filename),
    path.join(__dirname, '..', '_bundle', filename),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) {
      const parsed = JSON.parse(fs.readFileSync(p, 'utf-8'));
      cache.set(filename, parsed);
      return parsed;
    }
  }
  throw new Error(`AirSense bundle file not found: ${filename}`);
}
