import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import esbuild from 'esbuild';

const root = path.dirname(fileURLToPath(import.meta.url));
const distDir = path.join(root, 'dist');
const assetsDir = path.join(distDir, 'assets');
fs.mkdirSync(assetsDir, { recursive: true });

await esbuild.build({
  entryPoints: [path.join(root, 'src', 'main.jsx')],
  bundle: true,
  minify: true,
  sourcemap: true,
  format: 'esm',
  jsx: 'automatic',
  loader: { '.js': 'jsx', '.jsx': 'jsx', '.css': 'css' },
  outfile: path.join(assetsDir, 'index.js'),
  define: {
    'process.env.NODE_ENV': '"production"',
  },
});

const rawHtml = fs.readFileSync(path.join(root, 'index.html'), 'utf-8');
const builtHtml = rawHtml
  .replace(
    '<script type="module" src="/src/main.jsx"></script>',
    '<link rel="stylesheet" href="/assets/index.css" />\n    <script type="module" src="/assets/index.js"></script>',
  );
fs.writeFileSync(path.join(distDir, 'index.html'), builtHtml, 'utf-8');
console.log('Built AirSense 3D frontend bundle into', distDir);
