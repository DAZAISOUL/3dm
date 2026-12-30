import sys, io, json, time, subprocess, os
import numpy as np
from playwright.sync_api import sync_playwright
from PIL import Image
D = '/home/claude/rig/gl/data'; f = int(sys.argv[1])
srv = subprocess.Popen(['python3', '-m', 'http.server', '8765', '--bind', '127.0.0.1', '-d', D], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1)
out = {}
try:
    with sync_playwright() as p:
        b = p.chromium.launch(args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist', '--use-gl=angle'])
        pg = b.new_page(viewport={'width': 640, 'height': 960}); pg.goto('http://127.0.0.1:8765/index.html'); pg.evaluate('window.ready')
        for mode in (0, 1, 2, 3):
            pg.evaluate(f'window.mode={mode}; draw({f})'); out[mode] = np.asarray(Image.open(io.BytesIO(pg.locator('#c').screenshot())).convert('RGB')).astype(np.float64)
        b.close()
finally: srv.kill()
col = out[0]; U = (out[1][..., 0] + out[1][..., 1] / 255.0) / 255.0; V = (out[2][..., 0] + out[2][..., 1] / 255.0) / 255.0
VID = (out[3][..., 0] + 256 * out[3][..., 1] + 65536 * out[3][..., 2]).astype(np.int64)
np.savez('/home/claude/preview/probe.npz', col=col, U=U, V=V, VID=VID)
