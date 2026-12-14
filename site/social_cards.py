"""Generate readable article-specific PNG cards without a browser or remote fonts."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import shutil
from PIL import Image, ImageDraw, ImageFont
from publishing import SITE_NAME

_ROOT = Path(__file__).resolve().parents[1]
_CACHE_DIR = _ROOT / '.build-cache' / 'cards'
_SCHEMA_VERSION = sha256(Path(__file__).read_bytes()).hexdigest()[:8]
_USED_CACHE_FILES = set()


@lru_cache(maxsize=1)
def font_path():
    candidates = [
        Path('C:/Windows/Fonts/msyh.ttc'),
        Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
        Path('/System/Library/Fonts/PingFang.ttc'),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    raise RuntimeError('Social cards need a Chinese font: install fonts-noto-cjk on Linux.')


@lru_cache(maxsize=16)
def _load_font(size):
    return ImageFont.truetype(font_path(), size)


def wrapped(draw, text, font, width, limit):
    lines, line = [], ''
    for char in text:
        if line and draw.textlength(line + char, font=font) > width:
            lines.append(line)
            line = ''
        line += char
    if line:
        lines.append(line)
    if len(lines) > limit:
        lines = lines[:limit]
        while draw.textlength(lines[-1] + '…', font=font) > width:
            lines[-1] = lines[-1][:-1]
        lines[-1] += '…'
    return lines


def make_site_cover(assets):
    art_path = assets / 'whale-note-home.webp'
    cover_hash = sha256(art_path.read_bytes() + SITE_NAME.encode('utf-8')).hexdigest()[:12]
    cache_name = f'cover-{_SCHEMA_VERSION}-{cover_hash}.png'
    cached = _CACHE_DIR / cache_name
    _USED_CACHE_FILES.add(cache_name)
    target = assets / 'notes-cover.png'
    if cached.is_file():
        shutil.copy2(cached, target)
        return
    image = Image.new('RGB', (1200, 630), '#f9faf8')
    draw = ImageDraw.Draw(image)
    draw.text((82, 170), 'AkiYang', font=_load_font(28), fill='#31538b')
    draw.text((79, 235), SITE_NAME, font=_load_font(67), fill='#202d40')
    draw.text((82, 347), 'SGLang · Ascend · DeepSeek', font=_load_font(31), fill='#536477')
    with Image.open(art_path) as illustration:
        image.paste(illustration, (777, 95), illustration.getchannel('A'))
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    image.save(cached, optimize=True)
    shutil.copy2(cached, target)


def make_card(out, slug, title, topic, summary):
    version = sha256((SITE_NAME + title + topic + summary).encode('utf-8')).hexdigest()[:10]
    filename = slug.replace('/', '--') + '-' + version + '.png'
    relative = 'assets/cards/' + filename
    target = out / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    cache_name = f'card-{_SCHEMA_VERSION}-{filename}'
    cached = _CACHE_DIR / cache_name
    _USED_CACHE_FILES.add(cache_name)
    if cached.is_file():
        shutil.copy2(cached, target)
        return relative
    image = Image.new('RGB', (1200, 630), '#f8fafd')
    draw = ImageDraw.Draw(image)
    small = _load_font(26)
    heading = _load_font(49)
    body = _load_font(27)
    draw.rectangle((0, 0, 15, 630), fill='#235fd3')
    draw.rounded_rectangle((1010, -95, 1330, 225), radius=90, fill='#e3ecfc')
    draw.text((70, 48), f'{topic} / {SITE_NAME}', font=small, fill='#235fd3')
    for i, line in enumerate(wrapped(draw, title, heading, 1050, 3)):
        draw.text((70, 120 + i * 72), line, font=heading, fill='#182c46')
    for i, line in enumerate(wrapped(draw, summary, body, 1050, 2)):
        draw.text((70, 374 + i * 43), line, font=body, fill='#52677d')
    draw.line((70, 518, 1130, 518), fill='#dfe8f3', width=2)
    draw.text((70, 551), 'AkiYang', font=small, fill='#182c46')
    draw.text((760, 554), 'SGLang · Ascend · DeepSeek', font=small, fill='#52677d')
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    image.save(cached, optimize=True)
    shutil.copy2(cached, target)
    return relative


def prune_card_cache():
    if not _CACHE_DIR.is_dir():
        return
    for item in _CACHE_DIR.iterdir():
        if item.is_file() and item.name not in _USED_CACHE_FILES:
            item.unlink(missing_ok=True)
