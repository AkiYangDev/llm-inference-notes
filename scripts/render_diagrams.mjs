import {createHash} from 'node:crypto';
import {mkdir, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {build} from 'esbuild';
import {chromium} from 'playwright';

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

function digest(value) {
  return createHash('sha256').update(value).digest('hex').slice(0, 16);
}

export async function createDiagramRenderer(root, output) {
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
  await mkdir(output, {recursive: true});
  // Use the pinned Chromium by default. Local builders may select installed Edge.
  const browser = await chromium.launch({channel: process.env.SITE_RENDER_BROWSER || undefined});
  try {
    const page = await browser.newPage();
    await page.route('**/*', route => route.abort());
    await page.setContent('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><body></body></html>');
    await page.addScriptTag({content: bundle.text});
    const cache = new Map();

    return {
      async render(source) {
        const key = digest(source);
        if (cache.has(key)) return cache.get(key);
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
          }, {source, id: 'mermaid-' + key, themeVariables});
          const file = digest(svg) + '-' + theme + '.svg';
          await writeFile(join(output, file), svg + '\n', 'utf8');
          diagrams[theme] = {file, width, height};
        }
        cache.set(key, diagrams);
        return diagrams;
      },
      close: () => browser.close(),
    };
  } catch (error) {
    await browser.close();
    throw error;
  }
}

