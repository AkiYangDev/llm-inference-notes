// Render code, math and Mermaid at publication time.
import {readFile, writeFile, mkdir, cp, readdir} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {join} from 'node:path';
import {createHash} from 'node:crypto';
import {load} from 'cheerio';
import katex from 'katex';
import hljs from 'highlight.js/lib/common';
import {createDiagramRenderer} from './render_diagrams.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const out = join(root, '_site');
const vendor = join(out, 'assets/vendor');
const diagramFolder = join(out, 'assets/diagrams');
const version = createHash('sha256').update(await readFile(join(root,'pnpm-lock.yaml'))).digest('hex').slice(0,12);
await mkdir(vendor, {recursive:true});
await cp(join(root, 'node_modules/katex/dist/katex.min.css'), join(vendor, 'katex.min.css'));
await cp(join(root, 'node_modules/katex/dist/fonts'), join(vendor, 'fonts'), {recursive:true});
for (const [name, license] of [['mermaid','LICENSE'], ['katex','LICENSE'], ['highlight.js','LICENSE']]) {
  await cp(join(root, `node_modules/${name}/${license}`), join(vendor, `${name}-LICENSE.txt`));
}
let formulas = 0, blocks = 0, diagrams = 0;

function dedentShellOptions(source) {
  const lines = source.split('\n');
  const options = lines.filter(line => line.trim());
  // Flag-only excerpts are pasted after an existing command. Leave full
  // scripts, command output and indentation-sensitive examples intact.
  if (!options.length || !options.every(line => /^[ \t]+--[\w-]+/.test(line))) return source;
  const indent = Math.min(...options.map(line => line.match(/^[ \t]+/)[0].length));
  return lines.map(line => line.slice(indent)).join('\n');
}

let renderer;
async function enhance(folder) {
  for (const entry of await readdir(folder, {withFileTypes:true})) {
    const path = join(folder, entry.name);
    if (entry.isDirectory()) { await enhance(path); continue; }
    if (!entry.name.endsWith('.html')) continue;
    const source = await readFile(path, 'utf8');
    if (!source.includes('class="prose"')) continue;
    const $ = load(source, {decodeEntities:false});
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
      code.html(hljs.highlight(code.text(), {language, ignoreIllegals:true}).value).addClass('hljs');
      blocks++;
    });
    $('.math-block, .math-inline').each((_, element) => {
      const node = $(element);
      // Keep the exact TeX visible if a document uses an unsupported command.
      try {
        const tex = node.attr('data-tex') ?? node.text();
        node.html(katex.renderToString(tex, {displayMode:node.hasClass('math-block'), throwOnError:true, strict:'ignore', trust:false, output:'htmlAndMathml'}));
        node.addClass('math-rendered');
        formulas++;
      } catch (error) { console.warn(`Formula kept as TeX in ${path}: ${error.message}`); }
    });
    for (const [index, element] of $('.diagram').toArray().entries()) {
      const node = $(element);
      const source = node.find('.diagram-source pre').text();
      renderer ??= await createDiagramRenderer(root, diagramFolder);
      let images;
      try {
        images = await renderer.render(source);
      } catch (error) {
        throw new Error(`Cannot render Mermaid diagram ${index + 1} in ${path}: ${error.message}`, {cause:error});
      }
      for (const [theme, {file, width, height}] of Object.entries(images)) {
        const url = '/llm-inference-notes/assets/diagrams/' + file;
        const image = $('<img>').attr({
          src:url, width, height, alt:`本页流程图 ${index + 1}`,
          loading:'lazy', decoding:'async', 'data-svg-theme':theme,
        });
        node.prepend($('<a class="diagram-image"></a>').attr({href:url, 'data-diagram-theme':theme}).append(image));
      }
      node.attr('data-diagram-rendered', '');
      diagrams++;
    }
    $('head').append(`<link rel="stylesheet" href="/llm-inference-notes/assets/vendor/katex.min.css?v=${version}">`);
    await writeFile(path, $.html(), 'utf8');
  }
}
try {
  await enhance(join(out,'articles'));
  await enhance(join(out,'skills'));
} finally {
  await renderer?.close();
}
console.log(`Static rendering: ${blocks} code blocks, ${formulas} formulas, ${diagrams} Mermaid diagrams in two themes.`);
