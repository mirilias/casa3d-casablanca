import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT_DIR = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT) || 8080;

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.spz': 'application/octet-stream',
  '.ply': 'application/octet-stream',
  '.rad': 'application/octet-stream',
  '.sog': 'application/octet-stream',
  '.glb': 'model/gltf-binary',
  '.obj': 'text/plain; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
};

const IMMUTABLE_EXTS = new Set(['.spz', '.ply', '.rad', '.sog', '.glb', '.obj']);

function safeResolve(urlPathname) {
  let decoded;
  try {
    decoded = decodeURIComponent(urlPathname);
  } catch {
    return null;
  }
  const rel = decoded === '/' ? 'index.html' : decoded.replace(/^\/+/, '');
  const resolved = path.resolve(ROOT_DIR, rel);
  if (resolved !== ROOT_DIR && !resolved.startsWith(ROOT_DIR + path.sep)) {
    return null;
  }
  // Never expose server source or dotfiles
  const base = path.basename(resolved);
  if (base.startsWith('.') || base === 'server.mjs' || base === 'package.json') {
    return null;
  }
  return resolved;
}

const server = http.createServer((req, res) => {
  const method = req.method || 'GET';
  if (method !== 'GET' && method !== 'HEAD') {
    res.writeHead(405, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Method Not Allowed');
    return;
  }

  const reqUrl = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);
  if (reqUrl.pathname === '/healthz') {
    const body = JSON.stringify({ ok: true, service: 'casa3d-casablanca' });
    res.writeHead(200, {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
    });
    res.end(method === 'HEAD' ? undefined : body);
    return;
  }

  let filePath = safeResolve(reqUrl.pathname);
  if (!filePath) {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Not Found');
    return;
  }

  let stat;
  try {
    stat = fs.statSync(filePath);
    if (stat.isDirectory()) {
      filePath = path.join(filePath, 'index.html');
      stat = fs.statSync(filePath);
    }
  } catch {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Not Found');
    return;
  }

  const ext = path.extname(filePath).toLowerCase();
  const contentType = MIME_TYPES[ext] || 'application/octet-stream';
  const cacheControl = IMMUTABLE_EXTS.has(ext)
    ? 'public, max-age=86400'
    : 'no-cache';

  const baseHeaders = {
    'Content-Type': contentType,
    'Accept-Ranges': 'bytes',
    'Access-Control-Allow-Origin': '*',
    'Cache-Control': cacheControl,
    'X-Content-Type-Options': 'nosniff',
  };

  const rangeHeader = req.headers.range;
  if (rangeHeader && method === 'GET') {
    const match = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader.trim());
    if (match) {
      const start = match[1] ? Number(match[1]) : 0;
      const end = match[2] ? Math.min(Number(match[2]), stat.size - 1) : stat.size - 1;
      if (start >= 0 && start <= end && end < stat.size) {
        const chunkLen = end - start + 1;
        res.writeHead(206, {
          ...baseHeaders,
          'Content-Range': `bytes ${start}-${end}/${stat.size}`,
          'Content-Length': String(chunkLen),
        });
        fs.createReadStream(filePath, { start, end }).pipe(res);
        return;
      }
    }
    res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` });
    res.end();
    return;
  }

  if (method === 'HEAD') {
    res.writeHead(200, {
      ...baseHeaders,
      'Content-Length': String(stat.size),
    });
    res.end();
    return;
  }

  // Cloud Run enforces a 32 MiB limit on buffered HTTP/1.1 responses with Content-Length.
  // Streaming with Transfer-Encoding: chunked (no Content-Length) lifts the 32 MiB cap for large .spz assets.
  if (stat.size > 16 * 1024 * 1024) {
    res.writeHead(200, baseHeaders);
    res.flushHeaders();
  } else {
    res.writeHead(200, {
      ...baseHeaders,
      'Content-Length': String(stat.size),
    });
  }
  fs.createReadStream(filePath, { highWaterMark: 256 * 1024 }).pipe(res);
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`Casa3D Viewer listening on http://0.0.0.0:${PORT}`);
});
