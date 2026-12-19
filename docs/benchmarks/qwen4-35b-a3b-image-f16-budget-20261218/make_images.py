"""Writes the image set of the Qwen4-35B-A3B image F16 budget: ten freely licensed photographs from scikit-image 0.25.0's data, scaled, and six synthetic text-heavy images drawn with Pillow's bundled Aileron font.
usage: make_images.py OUTDIR; sources and licences are in record.json, and the committed files, not a rerun, are what the record's hashes name.
"""
import os
import sys

import skimage
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1]
DATA = os.path.join(os.path.dirname(skimage.__file__), "data")
# name: (scikit-image file, longest side after scaling)
PHOTOS = {"astronaut": ("astronaut.png", 384), "coffee": ("coffee.png", 448), "chelsea": ("chelsea.png", 448), "rocket": ("rocket.jpg", 448),
          "coins": ("coins.png", 384), "hubble": ("hubble_deep_field.jpg", 448), "camera": ("camera.png", 320), "retina": ("retina.jpg", 384),
          "clock": ("clock_motion.png", 400), "text": ("text.png", 448)}


def photo(name, source, side):
    im = Image.open(os.path.join(DATA, source))
    im = im.convert("L" if im.mode in ("L", "I", "I;16") else "RGB")
    w, h = im.size
    s = side / max(w, h)
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    im.save(os.path.join(OUT, name + ".jpg"), quality=90)


def font(size):
    return ImageFont.load_default(size=size)


def receipt():
    im = Image.new("RGB", (320, 448), (250, 248, 240))
    d = ImageDraw.Draw(im)
    d.text((160, 20), "CORNER GROCERY", fill=(0, 0, 0), font=font(24), anchor="mt")
    d.text((160, 52), "12 Elm Street, Springfield", fill=(40, 40, 40), font=font(14), anchor="mt")
    d.text((20, 80), "2024-03-14   10:42   Till 3", fill=(40, 40, 40), font=font(14))
    items = [("Bananas 1.2 kg", "2.38"), ("Whole milk 2 L", "1.89"), ("Sourdough bread", "3.50"), ("Eggs, dozen", "4.25"),
             ("Cheddar 400 g", "5.10"), ("Apples 6 pcs", "3.00"), ("Coffee beans", "8.99")]
    y = 112
    for item, price in items:
        d.text((20, y), item, fill=(0, 0, 0), font=font(16))
        d.text((300, y), price, fill=(0, 0, 0), font=font(16), anchor="ra")
        y += 28
    d.line((20, y + 4, 300, y + 4), fill=(0, 0, 0), width=2)
    d.text((20, y + 14), "TOTAL", fill=(0, 0, 0), font=font(20))
    d.text((300, y + 14), "29.11", fill=(0, 0, 0), font=font(20), anchor="ra")
    d.text((20, y + 46), "Paid by card  **** 4821", fill=(40, 40, 40), font=font(14))
    d.text((160, y + 80), "Thank you for shopping!", fill=(0, 0, 0), font=font(16), anchor="mt")
    im.save(os.path.join(OUT, "receipt.png"))


def table():
    im = Image.new("RGB", (448, 288), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((224, 12), "Largest cities by population", fill=(0, 0, 0), font=font(20), anchor="mt")
    rows = [("City", "Country", "Population"), ("Tokyo", "Japan", "37.4 M"), ("Delhi", "India", "31.0 M"), ("Shanghai", "China", "27.1 M"),
            ("Sao Paulo", "Brazil", "22.0 M"), ("Mexico City", "Mexico", "21.8 M"), ("Cairo", "Egypt", "21.3 M")]
    x = (16, 176, 312, 432)
    y0 = 48
    for r, row in enumerate(rows):
        y = y0 + r * 32
        if r == 0:
            d.rectangle((x[0], y, x[3], y + 32), fill=(210, 225, 245))
        for c, cell in enumerate(row):
            d.text((x[c] + 8, y + 7), cell, fill=(0, 0, 0), font=font(17))
    for r in range(len(rows) + 1):
        d.line((x[0], y0 + r * 32, x[3], y0 + r * 32), fill=(90, 90, 90))
    for c in x:
        d.line((c, y0, c, y0 + len(rows) * 32), fill=(90, 90, 90))
    im.save(os.path.join(OUT, "table.png"))


def code():
    im = Image.new("RGB", (448, 320), (30, 32, 40))
    d = ImageDraw.Draw(im)
    lines = ["def fibonacci(n):", "    \"\"\"Return the first n Fibonacci numbers.\"\"\"", "    seq = [0, 1]", "    while len(seq) < n:",
             "        seq.append(seq[-1] + seq[-2])", "    return seq[:n]", "", "if __name__ == \"__main__\":", "    print(fibonacci(10))"]
    for i, line in enumerate(lines):
        d.text((14, 16 + i * 32), "%2d" % (i + 1), fill=(120, 120, 140), font=font(16))
        d.text((50, 16 + i * 32), line, fill=(220, 220, 200) if not line.startswith(("def", "if")) else (120, 190, 255), font=font(16))
    im.save(os.path.join(OUT, "code.png"))


def chart():
    im = Image.new("RGB", (448, 320), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.text((224, 10), "Monthly rainfall (mm)", fill=(0, 0, 0), font=font(20), anchor="mt")
    values = [("Jan", 78), ("Feb", 64), ("Mar", 52), ("Apr", 41), ("May", 30), ("Jun", 12)]
    base, top = 280, 60
    d.line((40, base, 430, base), fill=(0, 0, 0), width=2)
    d.line((40, top - 10, 40, base), fill=(0, 0, 0), width=2)
    for i, (month, v) in enumerate(values):
        x = 60 + i * 62
        h = v * (base - top) / 80
        d.rectangle((x, base - h, x + 40, base), fill=(70, 130, 180))
        d.text((x + 20, base - h - 18), str(v), fill=(0, 0, 0), font=font(14), anchor="mt")
        d.text((x + 20, base + 6), month, fill=(0, 0, 0), font=font(14), anchor="mt")
    im.save(os.path.join(OUT, "chart.png"))


def slide():
    im = Image.new("RGB", (448, 256), (245, 245, 250))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 448, 48), fill=(40, 60, 110))
    d.text((20, 12), "Quarterly Review: Q3", fill=(255, 255, 255), font=font(24))
    bullets = ["Revenue up 12% over Q2", "Two new offices opened", "Customer churn down to 3.1%", "Hiring: 18 engineers, 4 designers",
               "Next: launch the mobile app in Q4"]
    for i, b in enumerate(bullets):
        y = 66 + i * 36
        d.ellipse((24, y + 6, 32, y + 14), fill=(40, 60, 110))
        d.text((44, y), b, fill=(20, 20, 20), font=font(18))
    im.save(os.path.join(OUT, "slide.png"))


def notice():
    im = Image.new("RGB", (384, 384), (255, 214, 0))
    d = ImageDraw.Draw(im)
    d.rectangle((10, 10, 374, 374), outline=(0, 0, 0), width=6)
    d.text((192, 40), "LIBRARY HOURS", fill=(0, 0, 0), font=font(34), anchor="mt")
    hours = [("Mon - Thu", "9:00 - 20:00"), ("Friday", "9:00 - 17:00"), ("Saturday", "10:00 - 16:00"), ("Sunday", "Closed")]
    for i, (day, h) in enumerate(hours):
        y = 110 + i * 44
        d.text((36, y), day, fill=(0, 0, 0), font=font(24))
        d.text((348, y), h, fill=(0, 0, 0), font=font(24), anchor="ra")
    d.text((192, 310), "Returns: use the drop box", fill=(0, 0, 0), font=font(20), anchor="mt")
    d.text((192, 338), "by the main entrance", fill=(0, 0, 0), font=font(20), anchor="mt")
    im.save(os.path.join(OUT, "notice.png"))


for name, (source, side) in PHOTOS.items():
    photo(name, source, side)
receipt()
table()
code()
chart()
slide()
notice()
