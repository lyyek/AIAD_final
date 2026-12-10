#!/usr/bin/env python
"""Live training dashboard: reads student/experiments/*/ (config.json, metrics.csv, episodes.csv, train.log)
and serves a page with progress charts at http://127.0.0.1:8765 (this PC only).

    python "Final Project/tools/dashboard.py"               # then open http://127.0.0.1:8765
    python "Final Project/tools/dashboard.py" --port 8800

stdlib only (any Python 3.8+). Read-only: it never writes into the experiment folders.
Runs of the other PC appear after `git pull` (their config / metrics / episodes CSVs are committed).
"""
import argparse
import csv
import json
import math
import os
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_ROOT = os.path.join(os.path.dirname(HERE), 'student', 'experiments')
PAGE = os.path.join(HERE, 'dashboard.html')
LOG_SKIP = ('Gym has been', 'Please upgrade', 'migration guide', 'DeprecationWarning', 'deprecation(')


def num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return f if math.isfinite(f) else None


def read_csv(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline='', encoding='utf-8', errors='replace') as f:
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def log_tail(path, n=14):
    if not os.path.isfile(path):
        return []
    with open(path, 'rb') as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 20000))
        lines = f.read().decode('utf-8', errors='replace').splitlines()
    return [l for l in lines if l.strip() and not any(s in l for s in LOG_SKIP)][-n:]


def experiments():
    out = []
    if not os.path.isdir(EXP_ROOT):
        return out
    for exp_id in sorted(os.listdir(EXP_ROOT)):
        d = os.path.join(EXP_ROOT, exp_id)
        if not os.path.isfile(os.path.join(d, 'config.json')):
            continue
        try:
            with open(os.path.join(d, 'config.json'), encoding='utf-8') as f:
                cfg = json.load(f)
        except (OSError, ValueError):
            cfg = {}
        files = [os.path.join(d, n) for n in ('metrics.csv', 'episodes.csv', 'train.log')]
        mtimes = [os.path.getmtime(p) for p in files if os.path.isfile(p)]
        out.append({
            'id': exp_id,
            'agent': cfg.get('agent', 'agent'), 'machine': cfg.get('machine'), 'segment': cfg.get('segment'),
            'total_updates': cfg.get('total_updates'), 'horizon': cfg.get('horizon'), 'parent': cfg.get('parent'),
            'started': (cfg.get('run') or {}).get('started'),
            'last_write_age_s': (time.time() - max(mtimes)) if mtimes else None,
            'metrics': read_csv(files[0]),
            'episodes': read_csv(files[1]),
            'log': log_tail(files[2]),
        })
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, ctype):
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith('/api/data'):
            self._send(json.dumps({'now': time.time(), 'experiments': experiments()}).encode(), 'application/json')
        elif self.path in ('/', '/index.html'):
            with open(PAGE, 'rb') as f:
                self._send(f.read(), 'text/html; charset=utf-8')
        else:
            self.send_error(404)

    def log_message(self, *args):      # keep the console quiet
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'dashboard: http://127.0.0.1:{args.port}   (experiments: {EXP_ROOT})   Ctrl+C to stop')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
