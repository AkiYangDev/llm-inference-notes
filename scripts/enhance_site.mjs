// Render code, math and Mermaid at publication time with content-addressed caching.
import {readFile, writeFile, mkdir, cp, readdir, unlink, stat} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import {load} from 'cheerio';
import katex from 'katex';
import hljs from 'highlight.js/lib/common';
import {
  createDiagramRenderer,
  getMermaidSalt,
  mermaidCacheKey,
  readCachedDiagram,
} from './render_diagrams.mjs';

const SELF_PATH = fileURLToPath(import.meta.url);
const root = fileURLToPath(new URL('../', import.meta.url));
const out = join(root, '_site');
const vendor = join(out, 'assets/vendor');
const diagramFolder = join(out, 'assets/diagrams');
const cacheRoot = join(root, '.build-cache');
const mermaidCacheDir = join(cacheRoot, 'mermaid');
const proseCacheDir = join(cacheRoot, 'prose');
const checkOnly = process.argv.includes('--check-misses');

const lockBytes = await readFile(join(root, 'pnpm-lock.yaml'));
const selfBytes = await readFile(SELF_PATH);
const version = createHash('sha256').update(lockBytes).digest('hex').slice(0, 12);
const mermaidSalt = await getMermaidSalt(root);
const proseSalt = createHash('sha256').update(selfBytes).update(lockBytes).update(mermaidSalt).digest('hex').slice(0, 12);
const katexLink = `<link rel="stylesheet" href="/llm-inference-notes/assets/vendor/katex.min.css?v=${version}">`;

function dedentShellOptions(source) {
  const lines = source.split('\n');
  const options = lines.filter(line => line.trim());
  // Flag-only excerpts are pasted after an existing command. Leave full
  // scripts, command output and indentation-sensitive examples intact.
  if (!options.length || !options.every(line => /^[ \t]+--[\w-]+/.test(line))) return source;
  const indent = Math.min(...options.map(line => line.match(/^[ \t]+/)[0].length));
  return lines.map(line => line.slice(indent)).join('\n');
}

const PROSE_RE = /<article class="prose">[\s\S]*?<\/article>/;

async function collectHtmlFiles(folder, acc = []) {
  let entries;
  try {
    entries = await readdir(folder, {withFileTypes: true});
  } catch {
    return acc;
  }
  for (const entry of entries) {
    const path = join(folder, entry.name);
    if (entry.isDirectory()) {
      await collectHtmlFiles(path, acc);
    } else if (entry.name.endsWith('.html')) {
      acc.push(path);
    }
  }
  return acc;
}

async function exists(path) {
  try {
    await stat(path);
    return true;
  } catch {
    return false;
  }
}

function proseCacheKey(proseHtml) {
  return `${proseSalt}-${createHash('sha256').update(proseHtml).digest('hex').slice(0, 16)}`;
}

async function tryProseCache(key, outputDir, copiedFiles) {
  const cachePath = join(proseCacheDir, `${key}.json`);
  if (!(await exists(cachePath))) return null;
  let cached;
  try {
    cached = JSON.parse(await readFile(cachePath, 'utf8'));
  } catch {
    return null;
  }
  if (!cached || typeof cached.proseHtml !== 'string' || !Array.isArray(cached.diagramKeys)) return null;
  const diagramFiles = [];
  for (const dKey of cached.diagramKeys) {
    const meta = await readCachedDiagram(mermaidCacheDir, outputDir, dKey, copiedFiles);
    if (!meta) return null;
    diagramFiles.push(`${dKey}.json`, meta.light.file, meta.dark.file);
  }
  return {...cached, diagramFiles};
}

const htmlFiles = [
  ...(await collectHtmlFiles(join(out, 'articles'))),
  ...(await collectHtmlFiles(join(out, 'skills'))),
];

if (checkOnly) {
  const missingMermaid = new Set();
  for (const path of htmlFiles) {
    const source = await readFile(path, 'utf8');
    const match = source.match(PROSE_RE);
    if (!match) continue;
    const pKey = proseCacheKey(match[0]);
    const hit = await tryProseCache(pKey, null, null);
    if (hit) continue;
    if (!match[0].includes('class="diagram"')) continue;
    const $ = load(match[0], {decodeEntities: false});
    for (const el of $('.diagram').toArray()) {
      const diagramSource = $(el).find('.diagram-source pre').text();
      const dKey = mermaidCacheKey(mermaidSalt, diagramSource);
      const cached = await readCachedDiagram(mermaidCacheDir, null, dKey, null);
      if (!cached) missingMermaid.add(dKey);
    }
  }
  console.log(`needs_playwright=${missingMermaid.size > 0 ? 'true' : 'false'}`);
  console.log(`missing_mermaid=${missingMermaid.size}`);
  process.exit(0);
}

const t0 = performance.now();
await Promise.all([
  mkdir(vendor, {recursive: true}),
  mkdir(diagramFolder, {recursive: true}),
  mkdir(mermaidCacheDir, {recursive: true}),
  mkdir(proseCacheDir, {recursive: true}),
]);
await Promise.all([
  cp(join(root, 'node_modules/katex/dist/katex.min.css'), join(vendor, 'katex.min.css')),
  cp(join(root, 'node_modules/katex/dist/fonts'), join(vendor, 'fonts'), {recursive: true}),
  ...[['mermaid', 'LICENSE'], ['katex', 'LICENSE'], ['highlight.js', 'LICENSE']].map(
    ([name, license]) => cp(join(root, `node_modules/${name}/${license}`), join(vendor, `${name}-LICENSE.txt`)),
  ),
]);

let formulas = 0, blocks = 0, diagrams = 0;
let proseHits = 0, proseTotal = 0;
let mermaidHits = 0, mermaidRendered = 0;

const copiedSvgFiles = new Set();
const usedProseFiles = new Set();
const usedMermaidFiles = new Set();
const pendingPages = [];
const uncachedDiagrams = new Map(); // dKey -> {key, source, context}

for (const path of htmlFiles) {
  const source = await readFile(path, 'utf8');
  const match = source.match(PROSE_RE);
  if (!match) continue;
  proseTotal++;
  const rawProse = match[0];
  const pKey = proseCacheKey(rawProse);
  usedProseFiles.add(`${pKey}.json`);

  const cached = await tryProseCache(pKey, diagramFolder, copiedSvgFiles);
  if (cached) {
    proseHits++;
    blocks += cached.blocks || 0;
    formulas += cached.formulas || 0;
    diagrams += cached.diagrams || 0;
    mermaidHits += cached.diagrams || 0;
    for (const f of cached.diagramFiles) usedMermaidFiles.add(f);
    const updated = source
      .replace(rawProse, () => cached.proseHtml)
      .replace('</head>', () => `${katexLink}</head>`);
    await writeFile(path, updated, 'utf8');
    continue;
  }

  const $ = load(rawProse, {decodeEntities: false}, false);
  let pageBlocks = 0, pageFormulas = 0;
  $('.prose pre code').each((_, element) => {
    const code = $(element);
    const language = (code.attr('class') || '').match(/language-([\w+-]+)/)?.[1];
    if (language === 'math') {
      // Reserve the old code-block position so published line links still resolve.
      code.parent().replaceWith($('<div class="math-block" data-code-slot></div>').text(code.text().trim()));
      return;
    }
    if (['bash', 'sh', 'shell', 'zsh'].includes(language)) {
      code.text(dedentShellOptions(code.text()));
    }
    if (!language || !hljs.getLanguage(language)) return;
    code.html(hljs.highlight(code.text(), {language, ignoreIllegals: true}).value).addClass('hljs');
    pageBlocks++;
  });
  $('.math-block, .math-inline').each((_, element) => {
    const node = $(element);
    // Keep the exact TeX visible if a document uses an unsupported command.
    try {
      const tex = node.attr('data-tex') ?? node.text();
      node.html(katex.renderToString(tex, {displayMode: node.hasClass('math-block'), throwOnError: true, strict: 'ignore', trust: false, output: 'htmlAndMathml'}));
      node.addClass('math-rendered');
      pageFormulas++;
    } catch (error) {
      console.warn(`Formula kept as TeX in ${path}: ${error.message}`);
    }
  });

  const pageDiagrams = [];
  for (const [index, element] of $('.diagram').toArray().entries()) {
    const node = $(element);
    const diagramSource = node.find('.diagram-source pre').text();
    const dKey = mermaidCacheKey(mermaidSalt, diagramSource);
    const meta = await readCachedDiagram(mermaidCacheDir, diagramFolder, dKey, copiedSvgFiles);
    if (meta) {
      mermaidHits++;
      usedMermaidFiles.add(`${dKey}.json`);
      usedMermaidFiles.add(meta.light.file);
      usedMermaidFiles.add(meta.dark.file);
      pageDiagrams.push({index, node, dKey, meta});
    } else {
      if (!uncachedDiagrams.has(dKey)) {
        uncachedDiagrams.set(dKey, {key: dKey, source: diagramSource, context: `${path} (diagram ${index + 1})`});
      }
      pageDiagrams.push({index, node, dKey, meta: null});
    }
  }

  pendingPages.push({path, source, rawProse, pKey, $, pageBlocks, pageFormulas, pageDiagrams});
}

let renderedMap = new Map();
let bundleNameToKeep = `mermaid-bundle-${version}.js`;
if (uncachedDiagrams.size > 0) {
  const renderer = await createDiagramRenderer(root, diagramFolder, {
    cacheDir: mermaidCacheDir,
    salt: mermaidSalt,
    concurrency: Math.min(4, uncachedDiagrams.size),
  });
  bundleNameToKeep = renderer.bundleName;
  try {
    renderedMap = await renderer.renderBatch([...uncachedDiagrams.values()]);
    mermaidRendered = renderedMap.size;
  } finally {
    await renderer.close();
  }
}
usedMermaidFiles.add(bundleNameToKeep);

for (const item of pendingPages) {
  const {path, source, rawProse, pKey, $, pageBlocks, pageFormulas, pageDiagrams} = item;
  const diagramKeys = [];
  for (const d of pageDiagrams) {
    const images = d.meta || renderedMap.get(d.dKey);
    diagramKeys.push(d.dKey);
    usedMermaidFiles.add(`${d.dKey}.json`);
    usedMermaidFiles.add(images.light.file);
    usedMermaidFiles.add(images.dark.file);
    for (const [theme, {file, width, height}] of Object.entries(images)) {
      const url = '/llm-inference-notes/assets/diagrams/' + file;
      const image = $('<img>').attr({
        src: url, width, height, alt: `本页流程图 ${d.index + 1}`,
        loading: 'lazy', decoding: 'async', 'data-svg-theme': theme,
      });
      d.node.prepend($('<a class="diagram-image"></a>').attr({href: url, 'data-diagram-theme': theme}).append(image));
    }
    d.node.attr('data-diagram-rendered', '');
  }
  const enhancedProse = $.html();
  blocks += pageBlocks;
  formulas += pageFormulas;
  diagrams += pageDiagrams.length;

  await writeFile(
    join(proseCacheDir, `${pKey}.json`),
    JSON.stringify({proseHtml: enhancedProse, diagramKeys, blocks: pageBlocks, formulas: pageFormulas, diagrams: pageDiagrams.length}),
    'utf8',
  );
  const updated = source
    .replace(rawProse, () => enhancedProse)
    .replace('</head>', () => `${katexLink}</head>`);
  await writeFile(path, updated, 'utf8');
}

// Prune unreferenced cache entries so CI cache stays small and clean.
async function pruneDir(dir, keepSet) {
  for (const name of await readdir(dir)) {
    if (!keepSet.has(name)) {
      await unlink(join(dir, name)).catch(() => {});
    }
  }
}
await Promise.all([
  pruneDir(proseCacheDir, usedProseFiles),
  pruneDir(mermaidCacheDir, usedMermaidFiles),
]);

const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
console.log(
  `Static rendering: ${blocks} code blocks, ${formulas} formulas, ${diagrams} Mermaid diagrams in two themes ` +
  `(prose cache ${proseHits}/${proseTotal}, mermaid cache ${mermaidHits}/${diagrams}, rendered ${mermaidRendered}, ${elapsed}s).`,
);
