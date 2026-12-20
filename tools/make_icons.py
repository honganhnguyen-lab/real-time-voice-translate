"""Draws the extension icon at 1024 px and downsamples to Chrome's sizes."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(sys.argv[1])
WORD = sys.argv[2] if len(sys.argv) > 2 else "Hello"
FONT = "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf"
N = 1024

PINK_TOP = (255, 158, 196)
PINK_BOTTOM = (255, 105, 160)
WHITE = (255, 255, 255, 255)
FACE = (110, 40, 72, 255)
BLUSH = (255, 150, 190, 255)


def background():
    grad = Image.new("RGBA", (N, N))
    gd = ImageDraw.Draw(grad)
    for y in range(N):
        t = y / (N - 1)
        gd.line([(0, y), (N, y)], fill=tuple(round(a + (b - a) * t) for a, b in zip(PINK_TOP, PINK_BOTTOM)) + (255,))
    mask = Image.new("L", (N, N), 0)
    ImageDraw.Draw(mask).rounded_rectangle([24, 24, N - 24, N - 24], radius=230, fill=255)
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    img.paste(grad, (0, 0), mask)
    return img


def draw_mic(img, cx, top, s):
    """Cute microphone with a face; (cx, top) is the capsule's top centre, s the scale."""
    d = ImageDraw.Draw(img)
    p = lambda x, y: (cx + x * s, top + y * s)
    box = lambda x0, y0, x1, y1: [*p(x0, y0), *p(x1, y1)]

    # Sound waves
    waves = Image.new("RGBA", img.size, (0, 0, 0, 0))
    wd = ImageDraw.Draw(waves)
    for r, alpha in ((235, 230), (320, 150)):
        b = box(-r, 180 - r, r, 180 + r)
        wd.arc(b, 148, 212, fill=(255, 255, 255, alpha), width=round(34 * s))
        wd.arc(b, -32, 32, fill=(255, 255, 255, alpha), width=round(34 * s))
    img.alpha_composite(waves)

    # Holder, stem, base
    d.arc(box(-190, 120, 190, 480), 0, 180, fill=WHITE, width=round(40 * s))
    d.rounded_rectangle(box(-20, 470, 20, 550), radius=round(10 * s), fill=WHITE)
    d.rounded_rectangle(box(-100, 540, 100, 582), radius=round(21 * s), fill=WHITE)

    # Capsule
    d.rounded_rectangle(box(-120, 0, 120, 360), radius=round(120 * s), fill=WHITE)

    # Face
    for ex in (-50, 50):
        d.ellipse(box(ex - 22, 168, ex + 22, 212), fill=FACE)
        d.ellipse(box(ex - 9, 174, ex + 3, 186), fill=WHITE)  # eye sparkle
    for bx in (-74, 74):
        d.ellipse(box(bx - 28, 228, bx + 28, 258), fill=BLUSH)
    d.arc(box(-30, 200, 30, 255), 25, 155, fill=FACE, width=round(12 * s))


def draw_word(img, word):
    d = ImageDraw.Draw(img)
    size = 200
    font = ImageFont.truetype(FONT, size)
    while d.textlength(word, font=font) > N * 0.78:
        size -= 8
        font = ImageFont.truetype(FONT, size)
    x = N / 2
    y = 870
    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(shadow).text((x, y + 10), word, font=font, anchor="mm", fill=(190, 40, 105, 150))
    img.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(6)))
    d.text((x, y), word, font=font, anchor="mm", fill=WHITE)


def render(with_word):
    img = background()
    if with_word:
        draw_mic(img, N / 2, 120, 1.0)
        draw_word(img, WORD)
    else:
        draw_mic(img, N / 2, 175, 1.17)
    return img


OUT.mkdir(parents=True, exist_ok=True)
big_word, big_plain = render(True), render(False)
for size in (16, 32, 48, 128):
    src = big_word if size >= 48 else big_plain
    src.resize((size, size), Image.LANCZOS).save(OUT / f"icon{size}.png")

print("wrote", sorted(p.name for p in OUT.iterdir()))
