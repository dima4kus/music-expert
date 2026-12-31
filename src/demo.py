"""Loopback-only interface. No remote assets, logs or API calls."""
from http.server import BaseHTTPRequestHandler
from socketserver import TCPServer as HTTPServer
from pathlib import Path
import json,time,sys
from pipeline import predictor
from typed import model, view
from lexicon import scan
from spoken import prepare

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self,data,kind,status=200):
        self.send_response(status)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path!='/':return self.send_error(404)
        self.send(Path(__file__).with_name('demo.html').read_bytes(),'text/html')

    def do_POST(self):
        if self.path!='/solve' or self.headers.get_content_type()!='application/json':
            return self.send_error(400)
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<4096:raise ValueError()
            text=json.loads(self.rfile.read(n))['text'].strip()
            if not 0<len(text)<=350:raise ValueError()
            request = prepare(text)
            out = {'typed': view(request.text)[0],
                   'terms': [e['text'] for e in scan(request.text)],
                   'assumptions': request.assumptions, 'methods': {}}
            for name,fn in models.items():
                t=time.perf_counter()
                # Keep the original v1 comparator unchanged.
                p = fn(text) if name == 'hybrid' else request.parse(fn)
                p.update(ms=round(1000*(time.perf_counter()-t),2))
                out['methods'][name]=p
            self.send(json.dumps(out).encode(),'application/json')
        except (ValueError,TypeError,AttributeError,KeyError,IndexError):
            self.send_error(400)

if __name__=='__main__':
    models={'candidate':model(), 'grammar':model('grammar'), 'hybrid':predictor('hybrid')}
    port=int(sys.argv[1]) if len(sys.argv)>1 else 8765
    HTTPServer.allow_reuse_address=True
    with HTTPServer(('127.0.0.1',port),Handler) as server:
        print(f'http://127.0.0.1:{port}',flush=True)
        server.serve_forever()
