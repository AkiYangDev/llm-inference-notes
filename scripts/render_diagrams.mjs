import {createHash} from 'node:crypto';
import {copyFile, mkdir, readFile, stat, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {build} from 'esbuild';
import {chromium} from 'playwright';

const SELF_PATH = fileURLToPath(import.meta.url);

const themes = {
  light: {
    primaryColor: '#eaf0ff', primaryTextColor: '#243554', primaryBorderColor: '#9aafd9',
    lineColor: '#6a7f9e', secondaryColor: '#f4f7fc', tertiaryColor: '#ffffff',
    edgeLabelBackground: '#f4f7fc', clusterBkg: '#f4f7fc', clusterBorder: '#d0daec',
  },
  dark: {
    darkMode: true, background: '#19263a',
    primaryColor: '#263a59', primaryTextColor: '#e6edf9', primaryBorderColor: '#6e8fbb',
    lineColor: '#a4b6d0', secondaryColor: '#1b2a42', tertiaryColor: '#22314b',
    edgeLabelBackground: '#19263a', clusterBkg: '#17263c', clusterBorder: '#405777',
  },
};

function digest(value, len = 16) {
  return createHash('sha256').update(value).digest('hex').slice(0, len);
}

async function exists(path) {
  try {
    await stat(path);
    return true;
  } catch {
    return false;
  }
}

export async function getMermaidSalt(root) {
  const [selfBytes, lockBytes] = await Promise.all([
    readFile(SELF_PATH),
    readFile(join(root, 'pnpm-lock.yaml')),
  ]);
  return digest(Buffer.concat([selfBytes, lockBytes]), 12);
}

export function mermaidCacheKey(salt, source) {
  return `${salt}-${digest(source, 16)}`;
}

export async function readCachedDiagram(cacheDir, outputDir, key, copiedFiles) {
  const metaPath = join(cacheDir, `${key}.json`);
  if (!(await exists(metaPath))) return null;
  let meta;
  try {
    meta = JSON.parse(await readFile(metaPath, 'utf8'));
  } catch {
    return null;
  }
  for (const theme of ['light', 'dark']) {
    const entry = meta?.[theme];
    if (!entry?.file || !entry.width || !entry.height) return null;
    const cachedSvg = join(cacheDir, entry.file);
    if (!(await exists(cachedSvg))) return null;
  }
  if (outputDir) {
    for (const theme of ['light', 'dark']) {
      const file = meta[theme].file;
      if (!copiedFiles || !copiedFiles.has(file)) {
        await copyFile(join(cacheDir, file), join(outputDir, file));
        copiedFiles?.add(file);
      }
    }
  }
  return meta;
}

async function loadMermaidBundle(root, cacheDir) {
  const lockHash = digest(await readFile(join(root, 'pnpm-lock.yaml')), 12);
  const bundleFile = join(cacheDir, `mermaid-bundle-${lockHash}.js`);
  if (await exists(bundleFile)) {
    return {text: await readFile(bundleFile, 'utf8'), bundleName: `mermaid-bundle-${lockHash}.js`};
  }
  const {outputFiles: [bundle]} = await build({
    stdin: {
      contents: "import mermaid from 'mermaid'; globalThis.mermaid = mermaid;",
      resolveDir: root,
    },
    bundle: true,
    minify: true,
    write: false,
    format: 'iife',
  });
  await mkdir(cacheDir, {recursive: true});
  await writeFile(bundleFile, bundle.text, 'utf8');
  return {text: bundle.text, bundleName: `mermaid-bundle-${lockHash}.js`};
}

export async function createDiagramRenderer(root, output, options = {}) {
  const cacheDir = options.cacheDir || join(root, '.build-cache/mermaid');
  const salt = options.salt || await getMermaidSalt(root);
  const concurrency = Math.max(1, Math.min(options.concurrency || 4, 6));
  await mkdir(cacheDir, {recursive: true});
  await mkdir(output, {recursive: true});
  const {text: bundleText, bundleName} = await loadMermaidBundle(root, cacheDir);

  // Use the pinned Chromium by default. Local builders may select installed Edge.
  const browser = await chromium.launch({channel: process.env.SITE_RENDER_BROWSER || undefined});
  try {
    const pages = [];
    for (let i = 0; i < concurrency; i++) {
      const page = await browser.newPage();
      await page.route('**/*', route => route.abort());
      await page.setContent('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><body></body></html>');
      await page.addScriptTag({content: bundleText});
      pages.push(page);
    }

    const renderWithPage = async (page, source, key) => {
      const idBase = 'mermaid-' + digest(source, 16);
      const diagrams = {};
      for (const [theme, themeVariables] of Object.entries(themes)) {
        const {svg, width, height} = await page.evaluate(async ({source, id, themeVariables}) => {
          await document.fonts.ready;
          mermaid.initialize({
            startOnLoad: false,
            securityLevel: 'strict',
            theme: 'base',
            themeVariables: {
              ...themeVariables,
              fontFamily: "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', sans-serif",
              fontSize: '15px',
            },
            flowchart: {htmlLabels: false},
            deterministicIds: true,
            deterministicIDSeed: id,
          });
          const template = document.createElement('template');
          const renderIntoTemplate = async (diagram) => {
            const {svg} = await mermaid.render(id, diagram);
            template.innerHTML = svg;
          };
          // Mermaid accepts these plain labels in flowchart syntax but its
          // Markdown renderer can replace them with list or deletion errors.
          await renderIntoTemplate(source);
          if (template.content.textContent.includes('Unsupported markdown:')) {
            const escaped = source.replace(/"([^"\r\n]*)"/g, (_, label) => {
              const plain = label
                .replace(/(^|<br\/>)(\s*\d+)\.(?=\s)/g, '$1$2\\.')
                .replace(/(?<![\\~])~(?!~)/g, '\\~');
              return '"' + plain + '"';
            });
            if (escaped !== source) await renderIntoTemplate(escaped);
            if (template.content.textContent.includes('Unsupported markdown:')) {
              throw new Error('Mermaid produced an unsupported Markdown label');
            }
          }
          // Parse HTML labels and serialize them as standalone XML for images.
          const graphic = template.content.querySelector('svg');
          if (!graphic) throw new Error('Mermaid emitted no SVG');
          const dimensions = (graphic.getAttribute('viewBox') || '').trim().split(/[\s,]+/).map(Number);
          const [, , width, height] = dimensions;
          if (!Number.isFinite(width) || width <= 0 || !Number.isFinite(height) || height <= 0) {
            throw new Error('Mermaid emitted an invalid viewBox');
          }
          // Standalone SVGs need intrinsic pixel dimensions for lazy images and zoom.
          graphic.removeAttribute('style');
          graphic.setAttribute('width', Math.ceil(width));
          graphic.setAttribute('height', Math.ceil(height));
          return {svg: new XMLSerializer().serializeToString(graphic), width: Math.ceil(width), height: Math.ceil(height)};
        }, {source, id: idBase, themeVariables});
        const file = digest(svg) + '-' + theme + '.svg';
        const content = svg + '\n';
        await Promise.all([
          writeFile(join(cacheDir, file), content, 'utf8'),
          writeFile(join(output, file), content, 'utf8'),
        ]);
        diagrams[theme] = {file, width, height};
      }
      await writeFile(join(cacheDir, `${key}.json`), JSON.stringify(diagrams), 'utf8');
      return diagrams;
    };

    const memCache = new Map();
    return {
      bundleName,
      async render(source) {
        const key = mermaidCacheKey(salt, source);
        if (memCache.has(key)) return memCache.get(key);
        const result = await renderWithPage(pages[0], source, key);
        memCache.set(key, result);
        return result;
      },
      async renderBatch(items) {
        // items: [{key, source, context}]
        const results = new Map();
        let cursor = 0;
        const worker = async (page) => {
          while (true) {
            const idx = cursor++;
            if (idx >= items.length) break;
            const item = items[idx];
            try {
              const diagrams = await renderWithPage(page, item.source, item.key);
              results.set(item.key, diagrams);
              memCache.set(item.key, diagrams);
            } catch (error) {
              throw new Error(`Cannot render Mermaid diagram in ${item.context}: ${error.message}`, {cause: error});
            }
          }
        };
        await Promise.all(pages.slice(0, Math.min(pages.length, items.length)).map(worker));
        return results;
      },
      close: () => browser.close(),
    };
  } catch (error) {
    await browser.close();
    throw error;
  }
}
