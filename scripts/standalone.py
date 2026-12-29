"""Bundle the studio, worker, and wiki into an HTML file that runs offline."""
import base64
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1] / "docs"
settings = (root / "settings.js").read_text()
worker = (root / "worker.js").read_text().split("\n", 1)[1]
worker = "\n".join([(root / "vendor/tf.min.js").read_text(), settings, (root / "engine.js").read_text(), worker])
source = base64.b64encode(worker.encode()).decode()
app = (root / "storage.js").read_text() + "\n" + (root / "app.js").read_text().replace('new Worker("worker.js")', 'new Worker(workerURL)')
app += "\n" + (root / "gallery.js").read_text() + "\n" + (root / "workspace.js").read_text()
app += "\n" + (root / "monitor.js").read_text()
app += "\n" + (root / "studio.js").read_text()
app += "\n" + (root / "tasks.js").read_text()
app = f'const workerURL = URL.createObjectURL(new Blob([Uint8Array.from(atob("{source}"), c => c.charCodeAt(0))], {{type:"text/javascript"}}));\n' + app
css_link = '<link rel="stylesheet" href="style.css">'
style = '<style>' + (root / "style.css").read_text() + '</style>'
analytics = '<script defer src="./analytics-consent.js"></script>'
wiki = (root / "wiki.html").read_text().replace(css_link, style).replace(analytics, '')
# The offline wiki opens alongside the studio, which can keep training.
wiki = wiki.replace('href="./"', 'href="#templates"').replace('<nav><a href="#templates">Open studio →</a></nav>', '')
app += '\nconst wikiURL = URL.createObjectURL(new Blob([' + json.dumps(wiki) + '], {type:"text/html"}));'
app += '\nfor (const link of document.querySelectorAll(\'a[href^="wiki.html"]\')) link.href = link.getAttribute("href").replace("wiki.html", wikiURL);'
html = (root / "index.html").read_text().replace(css_link, style).replace(analytics, '')
html = html.replace('<link rel="manifest" href="manifest.webmanifest"><link rel="icon" href="icon.svg">', '')
html = html.replace('<script src="tasks.js" defer></script>', '')
html = html.replace('<script src="studio.js" defer></script>', '')
html = html.replace('<script src="monitor.js" defer></script>', '')
html = html.replace('<script src="gallery.js" defer></script>', '')
html = html.replace('<script src="workspace.js" defer></script>', '')
html = html.replace('<script src="storage.js" defer></script>', '')
html = html.replace('<script src="settings.js" defer></script>', '').replace('<script src="app.js" defer></script>', '')
html = html.replace('</body>', '<script>' + settings + '\n' + app + '</script></body>')
html += '\n<!-- TensorFlow.js license\n' + (root / "vendor/LICENSE-tensorflowjs").read_text().replace('--', '—') + '\n-->'
Path(sys.argv[1]).write_text(html)
