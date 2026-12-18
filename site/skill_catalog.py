'''Render the curated engineering skills and package the published directories.'''
from collections import Counter
from html import escape
from pathlib import Path
import json
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def load_catalog(root):
    catalog = json.loads((root / 'site/skills.json').read_text(encoding='utf-8'))
    for slug, item in catalog.items():
        readme = (root / 'skills' / slug / 'README.md').read_text(encoding='utf-8')
        prompt = re.search(r'^```text\n(\$' + re.escape(slug) + r' .+)\n```', readme, re.M)
        item['prompt'] = prompt[1] if prompt else '$' + slug
    return catalog


def package_skills(root, out, catalog, repo):
    '''Include only tracked public files. Keep each folder independently installable.'''
    files = subprocess.check_output(['git', 'ls-files', '-z', 'skills/'], cwd=root)
    folders = {slug: [] for slug in catalog}
    for name in files.decode().split('\0'):
        parts = Path(name).parts
        if len(parts) >= 3 and parts[1] in folders:
            folders[parts[1]].append(root / name)
    dest = out / 'skills'
    dest.mkdir(exist_ok=True)
    with ZipFile(dest / 'sglang-skills.zip', 'w') as bundle:
        for slug, paths in folders.items():
            with ZipFile(dest / (slug + '.zip'), 'w') as single:
                for path in paths:
                    data = path.read_bytes()
                    if path.name == 'README.md':
                        data = data.replace(b'](../../docs/', f']({repo}/blob/main/docs/'.encode())
                    # Each writer sets its own offset on the ZipInfo object.
                    for archive in (single, bundle):
                        info = ZipInfo(path.relative_to(root / 'skills').as_posix())
                        info.compress_type = ZIP_DEFLATED
                        info.external_attr = 0o100644 << 16
                        archive.writestr(info, data)


def illustration(base):
    return f'''<div class="kit-art" aria-hidden="true">
    <svg viewBox="0 0 400 220" fill="none" stroke-linecap="round" stroke-linejoin="round">
      <g transform="translate(48 78) rotate(-10)" stroke="#889abb" stroke-width="1.6">
        <rect width="122" height="86" rx="9" fill="#fffdf8"/>
        <path d="M13 19H108M15 33H30M15 50H30M15 67H30" opacity=".65"/>
        <circle cx="15" cy="10" r="2" fill="#f2be88" stroke="none"/>
        <circle cx="23" cy="10" r="2" fill="#8cb2c2" stroke="none"/>
        <path d="M39 28h25v10H39zM70 28h32v10H70z" fill="#b7d6ee"/>
        <path d="M55 45h34v10H55z" fill="#a0cfc7"/>
        <path d="M40 62h13v10H40zM59 62h37v10H59z" fill="#efca98"/>
      </g>
      <g stroke="#849cc0" stroke-width="2.4">
        <path d="M58 43l-11 9 12 7m24-19 10 7-8 9M71 35l-5 27M349 139q23-6 21-19t-12-1q-2 11 27 11" />
        <path d="M338 48l3 11 11 3-10 4-3 11-4-10-11-3 11-5z" fill="#fff"/>
        <path d="M119 176q-18 2-26 14m30-8-7 12"/>
      </g>
      <path d="M148 19l3 10 10 3-9 3-4 10-3-10-10-3 10-3zM362 84l2 6 6 2-6 2-2 6-2-6-6-2 6-2z" fill="#e4ae6e"/>
    </svg>
    <img src="{base}assets/whale-note-archive.webp" width="288" height="263" alt="" fetchpriority="high">
    </div>'''


ICONS = {
    '压测与调优': 'M3 18a10 10 0 1 1 18 0H3zM12 14l5-6M6 13h1m5-7v1m5 6h1',
    '性能分析': 'M2 13h5l3-9 4 16 3-10 2 3h3',
    '正确性与测试': 'M12 2l8 3v6c0 5-3 8-8 11-5-3-8-6-8-11V5zM8 11l3 3 5-5',
    '代码评审': 'M8 6l-6 6 6 6m8-12 6 6-6 6M14 4l-4 16',
    '论文与写作': 'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
}


def icon(path):
    return f'<svg aria-hidden="true" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7"><path d="{path}"/></svg>'


def catalog_html(base, repo, skills, catalog):
    items = {s['url'].rstrip('/').split('/')[-1]: s for s in skills}
    groups = Counter(x['group'] for x in catalog.values())
    origins = Counter(x['origin'] for x in catalog.values())
    count = len(catalog)
    by_task = ''.join(
        f'<button type="button" aria-pressed="false" data-task="{task}">{icon(ICONS[task])}{task}<span>{size}</span></button>'
        for task, size in groups.items())
    by_origin = ''.join(
        f'<button type="button" aria-pressed="false" data-from="{key}"><i></i>{key} <span>{size}</span></button>'
        for key, size in origins.items())
    sections = []
    copy_icon = icon('M9 9h11v12H9zM5 16H3V3h11v2')
    for task in groups:
        cards = []
        for slug, meta in catalog.items():
            if meta['group'] != task:
                continue
            skill = items[slug]
            origin = meta['origin']
            cards.append(f'''<article class="kit-entry" data-origin="{origin}">
            <div class="kit-by"><i></i>{origin}</div>
            <h3><a href="{skill['url']}">{escape(skill['title'])}</a></h3>
            <code>{slug}</code>
            <p>{escape(skill['excerpt'])}</p>
            <div class="kit-actions"><a href="{skill['url']}">查看用法 <span aria-hidden="true">→</span></a>
            <button type="button" data-example="{escape(meta['prompt'])}" aria-label="复制提问示例 · {escape(skill['title'])}">{copy_icon}<span>复制示例</span></button></div>
            </article>''')
        sections.append(f'<section class="kit-group" data-group="{task}"><h2>{task}</h2><div class="kit-grid">{"".join(cards)}</div></section>')
    extra = ''.join(f'<a href="{s["url"]}">{escape(s["title"])} →</a>' for n, s in items.items() if n not in catalog)
    return f'''<main id="main" class="kit wrap">
    <header class="kit-hero">
      <div><h1>SGLang 开发 Skills</h1>
      <p>把推理开发中反复用到的排查方法，整理成 {count} 个 Agent Skills。<br>从一份压测报告、一段时间线或一条 PR 开始。</p>
      <div class="kit-download"><a download href="{base}skills/sglang-skills.zip">{icon('M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4')}下载全部技能</a>
      <a href="#usage">如何使用 <span aria-hidden="true">↓</span></a></div></div>
      {illustration(base)}
    </header>
    <div class="kit-tools" hidden>
      <div class="kit-origins" role="group" aria-label="按来源筛选">
      <button type="button" data-from="" aria-pressed="true">全部 <span>{count}</span></button>{by_origin}</div>
      <label>{icon('M16 16l5 5M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0')}<input type="search" aria-label="搜索技能" placeholder="搜索技能、场景或关键词"></label>
    </div>
    <div class="kit-body">
      <aside class="kit-tasks" hidden><div role="group" aria-label="按任务筛选">
      <button type="button" data-task="" aria-pressed="true">{icon('M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z')}全部任务<span>{count}</span></button>{by_task}</div>
      <a href="{repo}/tree/main/skills">GitHub 源码 ↗</a></aside>
      <div class="kit-results">
      <div class="kit-status" hidden><output aria-live="polite"></output><button type="button">清除筛选</button></div>
      {''.join(sections)}
      </div>
    </div>
    <section id="usage" class="kit-guide"><img src="{base}assets/whale-note-guide.webp" width="280" height="280" alt="" loading="lazy">
    <div><h2>怎样用一份 Skill？</h2>
    <p>下载并解压，挑出需要的技能目录。以 <a href="https://developers.openai.com/codex/skills/">Codex</a> 为例，把整个目录放入项目的 <code>.agents/skills/</code>，保留其中的 <code>SKILL.md</code>、参考资料和脚本。在新会话中粘贴示例，附上你自己的代码或数据。</p>
    <p>例如，比较两次 Decode 压测时，先<a href="{base}skills/inference-benchmark-validation/">核对请求和计时窗口</a>。若同一负载下单步仍然变慢，再<a href="{base}skills/ascend-profiling-anomaly/">查看设备时间线</a>。</p>
    <p>原创指自行设计和编写的技能。深度优化保留原有实现并扩展核心流程，昇腾重写针对设备和数据格式另做实现，方法重编沿用已有思路重新编写规则。各页列出了具体改动与参考来源。</p>
    <p>延伸阅读　{extra}</p></div></section></main>'''
