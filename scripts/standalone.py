"""Bundle the studio and its worker into an HTML file that also runs offline."""
import base64
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1] / "docs"
worker = (root / "worker.js").read_text().split("\n", 1)[1]
worker = "\n".join([(root / "vendor/tf.min.js").read_text(), (root / "engine.js").read_text(), worker])
source = base64.b64encode(worker.encode()).decode()
app = (root / "app.js").read_text().replace('new Worker("worker.js")', 'new Worker(workerURL)')
app = f'const workerURL = URL.createObjectURL(new Blob([Uint8Array.from(atob("{source}"), c => c.charCodeAt(0))], {{type:"text/javascript"}}));\n' + app
html = (root / "index.html").read_text().replace('<link rel="stylesheet" href="style.css">', '<style>' + (root / "style.css").read_text() + '</style>')
html = html.replace('<script src="app.js" defer></script>', '').replace('</body>', '<script>' + app + '</script></body>')
html += '\n<!-- TensorFlow.js license\n' + (root / "vendor/LICENSE-tensorflowjs").read_text().replace('--', '—') + '\n-->'
Path(sys.argv[1]).write_text(html)
