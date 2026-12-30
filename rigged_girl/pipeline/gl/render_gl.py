import sys, json, time, io, subprocess, os
from playwright.sync_api import sync_playwright
from PIL import Image, ImageDraw, ImageFont
D = '/home/claude/rig/gl/data'; OUT = sys.argv[1]; frames = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 and sys.argv[2] != 'all' else None
os.makedirs(OUT, exist_ok=True); meta = json.load(open(D + '/meta.json'))
srv = subprocess.Popen(['python3', '-m', 'http.server', '8765', '--bind', '127.0.0.1', '-d', D], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 30); small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
os.environ['NO_PROXY'] = '127.0.0.1,localhost'
try:
    with sync_playwright() as p:
        b = p.chromium.launch(args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--use-gl=angle'])
        pg = b.new_page(viewport={'width': 640, 'height': 960}); pg.on('console', lambda m: print('console:', m.text)); pg.on('pageerror', lambda e: print('pageerror:', e))
        pg.goto('http://127.0.0.1:8765/index.html'); pg.evaluate('window.ready'); t0 = time.time(); pg.evaluate('window.flat=%s' % ('true' if os.environ.get('FLAT') else 'false'))
        for f in (frames if frames is not None else range(meta['nf'])):
            pg.evaluate(f'draw({f})'); png = pg.locator('#c').screenshot(); im = Image.open(io.BytesIO(png)).convert('RGB'); d = ImageDraw.Draw(im)
            d.text((24, 20), meta['frames'][f]['label'], font=font, fill=(240, 236, 232)); d.text((24, 60), 'real WebGL rasteriser | 160 jelly bones + hair baked', font=small, fill=(150, 150, 160))
            im.save(f'{OUT}/f{f:04d}.png')
            if f % 20 == 0: print(f, '%.1fs' % (time.time() - t0), flush=True)
        b.close()
finally: srv.kill()
