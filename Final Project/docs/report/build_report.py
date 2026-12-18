#!/usr/bin/env python
"""Build the final report: figures from the experiment logs -> report.html -> PDF (headless Chrome).

Run from anywhere:  python build_report.py [--no-pdf]
Reads  ../../student/experiments/<run>/{episodes,metrics}.csv   (figures and the numbers marked "from the logs")
Writes report.html and 20264232_yeoeunkim_report.pdf next to this file.
Numbers that come from evaluation logs (official runs, margin / noise probes) are typed in below from
EXPERIMENTS.md; the source log of each is named there.
"""
import csv
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.normpath(os.path.join(HERE, '..', '..', 'student', 'experiments'))
PDF_NAME = '20264232_yeoeunkim_report.pdf'
CHROME = r'C:\Program Files\Google\Chrome\Application\chrome.exe'

RUNS = {
    'scratch': '20261211-1626_local_csteer-kl-stall',
    'safe2': '20261212-0246_local_csteer-s-il-ppo',
    'bc2': '20261212-1021_local_csteer-s-il-ppo-safe3',
    'bc10': '20261212-1805_local_csteer-s-il-ppo-safe3-bc10',
    'bc0': '20261212-2005_local_csteer-s-il-ppo-safe3-bc0',
}

# Mean of the minimum gap to the pedestrians [m], S1 segment, 8 episodes per model, deterministic policy
# (tools/margin_probe.py; EXPERIMENTS.md rows 0246 and 1021). Index 0 = the imitation model both runs start from.
GAP_UPDATES = [0, 20, 40, 60, 80, 100]
GAP_SAFE2 = [6.58, 6.56, 6.55, 6.57, 2.96, 4.13]
GAP_SAFE3 = [6.58, 6.6, 6.6, 6.6, 6.6, 6.7]

INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
FONT = "Segoe UI, Arial, sans-serif"


def rows(run, name):
    with open(os.path.join(EXP, RUNS[run], name), newline='') as f:
        return list(csv.DictReader(f))


def scale(d0, d1, p0, p1):
    return lambda v: p0 + (v - d0) * (p1 - p0) / (d1 - d0)


def text(x, y, s, size=10, fill=INK2, anchor='start', weight='normal'):
    return ('<text x="%.1f" y="%.1f" font-size="%s" fill="%s" text-anchor="%s" font-weight="%s">%s</text>'
            % (x, y, size, fill, anchor, weight, s))


def line(x1, y1, x2, y2, stroke=GRID, width=1, dash=None):
    d = ' stroke-dasharray="%s"' % dash if dash else ''
    return '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="%s"%s/>' % (x1, y1, x2, y2, stroke, width, d)


def polyline(points, stroke, width=2, dash=None):
    d = ' stroke-dasharray="%s"' % dash if dash else ''
    pts = ' '.join('%.1f,%.1f' % p for p in points)
    return ('<polyline points="%s" fill="none" stroke="%s" stroke-width="%s" stroke-linejoin="round" '
            'stroke-linecap="round"%s/>' % (pts, stroke, width, d))


def svg(width, height, body, label):
    return ('<svg viewBox="0 0 %d %d" width="100%%" role="img" aria-label="%s" font-family="%s" '
            'xmlns="http://www.w3.org/2000/svg">%s</svg>' % (width, height, label, FONT, ''.join(body)))


def axes(out, x, y, left, right, top, bottom, xticks, yticks, xfmt, yfmt, xtitle):
    for v in yticks:
        out.append(line(left, y(v), right, y(v)))
        out.append(text(left - 6, y(v) + 3.5, yfmt(v), anchor='end'))
    for v in xticks:
        out.append(line(x(v), bottom, x(v), bottom + 4, AXIS))
        out.append(text(x(v), bottom + 16, xfmt(v), anchor='middle'))
    out.append(line(left, bottom, right, bottom, AXIS))
    out.append(text((left + right) / 2, bottom + 31, xtitle, anchor='middle'))


def fig_learning():
    """Route progress at the end of every full-course training episode: PPO from scratch vs PPO after imitation."""
    data = {}
    for run in ('scratch', 'bc10'):
        data[run] = [(int(r['total_steps']), float(r['route_s'])) for r in rows(run, 'episodes.csv')
                     if r['segment'] == 'full']
    out = []
    top, bottom, pw = 46, 214, 262
    y = scale(0, 1200, bottom, top)
    panels = (('PPO from scratch (baseline, run D)', 'scratch', MAGENTA, 58),
              ('PPO after imitation pre-training (submitted run)', 'bc10', BLUE, 404))
    for title, run, color, left in panels:
        right = left + pw
        x = scale(0, 410000, left, right)
        out.append(text(left - 44, 15, title, size=11, fill=INK, weight='600'))
        out.append(text(left - 44, 31, 'route progress at the end of the episode (m), %d full-course episodes'
                        % len(data[run])))
        axes(out, x, y, left, right, top, bottom, (0, 100000, 200000, 300000, 400000), (0, 300, 600, 900, 1200),
             lambda v: '%dk' % (v // 1000) if v else '0', lambda v: '{:,}'.format(v), 'environment steps')
        for v, label in ((207, 'crosswalk, 207 m'), (1185, 'goal, 1,185 m')):
            out.append(line(left, y(v), right, y(v), '#8a8a8a', 1, '4 3'))
            out.append(text(right - 2, y(v) + (13 if v > 1000 else -5), label, anchor='end'))
        for steps, s in data[run]:
            out.append('<circle cx="%.1f" cy="%.1f" r="2.3" fill="%s" fill-opacity="0.6"/>' % (x(steps), y(s), color))
        if run == 'bc10':
            out.append(line(x(204800), bottom, x(204800), bottom - 6, AXIS))
            out.append(text(x(204800) + 4, bottom - 8, 'run ends at 204,800 steps'))
    return svg(680, 252, out, 'Route progress per training episode, PPO from scratch and PPO after imitation'), data


def fig_bc():
    """Left: cumulative pedestrian collisions during fine-tuning. Right: imitation loss on the expert data."""
    out = []
    top, bottom = 46, 204
    series = (('bc0', ORANGE, 'coefficient 0'), ('bc2', AQUA, 'coefficient 2'), ('bc10', BLUE, 'coefficient 10'))
    # left panel
    left, right = 58, 300
    x, y = scale(0, 100, left, right), scale(0, 25, bottom, top)
    out.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="#f3f3f3"/>' % (x(0), top, x(10) - x(0), bottom - top))
    out.append(text(left - 44, 15, 'Pedestrian collisions during fine-tuning', size=11, fill=INK, weight='600'))
    out.append(text(left - 44, 31, 'cumulative number of training episodes ended by a collision'))
    axes(out, x, y, left, right, top, bottom, (0, 20, 40, 60, 80, 100), (0, 5, 10, 15, 20, 25),
         str, str, 'PPO update')
    out.append(text(x(5), top + 12, 'critic', anchor='middle', size=9))
    out.append(text(x(5), top + 23, 'only', anchor='middle', size=9))
    totals = {}
    for run, color, _ in series:
        hits = [int(r['update']) for r in rows(run, 'episodes.csv') if r['end_reason'] == 'collision']
        totals[run] = len(hits)
        pts, n = [(x(0), y(0))], 0
        for u in range(1, 101):
            c = hits.count(u)
            if c:
                pts += [(x(u), y(n)), (x(u), y(n + c))]
                n += c
        pts.append((x(100), y(n)))
        out.append(polyline(pts, color))
    out.append(text(right + 6, y(totals['bc0']) + 4, 'coefficient 0: %d' % totals['bc0'], fill=INK))
    out.append(text(right + 6, y(0) - 18, 'coefficient 2: %d' % totals['bc2'], fill=INK))
    out.append(text(right + 6, y(0) - 5, 'coefficient 10: %d' % totals['bc10'], fill=INK))
    # right panel
    left, right = 452, 600
    x, y = scale(10, 100, left, right), scale(0, 0.006, bottom, top)
    out.append(text(left - 44, 15, 'Distance to the expert actions', size=11, fill=INK, weight='600'))
    out.append(text(left - 44, 31, 'imitation loss on the expert data (not logged for coefficient 0)'))
    axes(out, x, y, left, right, top, bottom, (20, 40, 60, 80, 100), (0, 0.002, 0.004, 0.006),
         str, lambda v: ('%.3f' % v) if v else '0', 'PPO update')
    last = {}
    for run, color, name in series[1:]:
        m = [(int(r['update']), float(r['bc_loss'])) for r in rows(run, 'metrics.csv') if int(r['update']) > 10]
        out.append(polyline([(x(u), y(v)) for u, v in m], color))
        last[run] = m[-1][1]
        out.append(text(right + 6, y(m[-1][1]) + 4, '%s: %.4f' % (name.replace('coefficient ', 'coef. '), m[-1][1]), fill=INK))
    return svg(680, 240, out, 'Effect of the behaviour-cloning coefficient during PPO fine-tuning'), totals, last


def fig_gap():
    """Mean minimum gap to the pedestrians at the crosswalk for the checkpoints of the safe2 and safe3 runs."""
    out = []
    left, right, top, bottom = 58, 470, 46, 196
    x, y = scale(0, 100, left, right), scale(0, 8, bottom, top)
    out.append(text(left - 44, 15, 'Stopping margin at the crosswalk', size=11, fill=INK, weight='600'))
    out.append(text(left - 44, 31, 'minimum gap to the pedestrians (m), mean of 8 runs on section 1, no action noise'))
    axes(out, x, y, left, right, top, bottom, GAP_UPDATES, (0, 2, 4, 6, 8),
         lambda v: str(v) if v else '0 (imitation)', str, 'PPO update of the checkpoint')
    out.append(line(left, y(5), right, y(5), '#8a8a8a', 1, '4 3'))
    out.append(text(left + 4, y(5) + 13, '5 m: closer than this counts as a failure'))
    for values, color, name in ((GAP_SAFE2, YELLOW, 'reward safe2'), (GAP_SAFE3, AQUA, 'reward safe3')):
        pts = [(x(u), y(v)) for u, v in zip(GAP_UPDATES, values)]
        out.append(polyline(pts, color))
        for px, py in pts:
            out.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s" stroke="#ffffff" stroke-width="2"/>' % (px, py, color))
        out.append(text(right + 10, pts[-1][1] + 4, '%s: %.1f m' % (name, values[-1]), fill=INK))
    return svg(680, 232, out, 'Minimum gap to the pedestrians per checkpoint, reward safe2 and safe3')


def returns(run, lo, hi):
    v = [float(r['score']) for r in rows(run, 'episodes.csv')
         if r['segment'] == 'full' and r['end_reason'] == 'goal' and lo <= int(r['update']) <= hi]
    return len(v), statistics.mean(v), statistics.stdev(v)


def build():
    f2, learn = fig_learning()
    f3, hits, bc_last = fig_bc()
    f4 = fig_gap()
    scratch = learn['scratch']
    late = [s for steps, s in scratch if steps >= 240000]
    n0, r0, sd0 = returns('bc10', 1, 10)
    n1, r1, sd1 = returns('bc10', 41, 80)
    m10 = rows('bc10', 'metrics.csv')
    facts = {
        'F2': f2, 'F3': f3, 'F4': f4,
        'SCRATCH_N': str(len(scratch)),
        'SCRATCH_GOALS': str(sum(1 for _, s in scratch if s > 1180)),
        'LATE_N': str(len(late)), 'LATE_MAX': '%.0f' % max(late),
        'FT_N': str(len(learn['bc10'])),
        'BC0_HITS': str(hits['bc0']),
        'BC2_LOSS': '%.4f' % bc_last['bc2'], 'BC10_LOSS': '%.4f' % bc_last['bc10'],
        'RET0': '{:,.0f}'.format(r0), 'RET0_N': str(n0), 'RET0_SD': '%.0f' % sd0,
        'RET1': '{:,.0f}'.format(r1), 'RET1_N': str(n1), 'RET1_SD': '%.0f' % sd1,
        'EV1': '%.2f' % float(m10[0]['explained_var']), 'EV10': '%.2f' % float(m10[9]['explained_var']),
        'STD0': '%.3f' % float(m10[0]['std']), 'STD80': '%.3f' % float(m10[79]['std']),
    }
    assert max(float(r['approx_kl']) for r in m10 if int(r['update']) > 10) < 0.009   # "stayed below 0.009"
    doc = with_thead(TEMPLATE)
    for k, v in facts.items():
        doc = doc.replace('{{%s}}' % k, v)
    assert '{{' not in doc, 'unfilled placeholder: ' + doc[doc.index('{{'):][:40]
    path = os.path.join(HERE, 'report.html')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(doc)
    print('wrote', path)
    for k in sorted(facts):
        if not k.startswith('F'):
            print('  %-13s %s' % (k, facts[k]))
    return path


def with_thead(doc):
    """Wrap the leading header rows of every table in <thead> (repeated when a table continues on the next page)."""
    out, state = [], None                  # state: None outside a table, 'head' / 'body' inside
    for ln in doc.split('\n'):
        tag = ln.strip()
        if tag.startswith('<table'):
            out.append(ln)
            state = 'start'
            continue
        if state and tag.startswith('<tr'):
            is_head = '<th' in tag
            if state == 'start':
                out.append('<thead>' if is_head else '<tbody>')
                state = 'head' if is_head else 'body'
            elif state == 'head' and not is_head:
                out.append('</thead><tbody>')
                state = 'body'
        elif state and tag.startswith('</table'):
            out.append('</tbody>' if state == 'body' else '</thead>')
            state = None
        out.append(ln)
    return '\n'.join(out)


def to_pdf(html_path):
    pdf = os.path.join(HERE, PDF_NAME)
    url = 'file:///' + html_path.replace('\\', '/').replace(' ', '%20')
    subprocess.run([CHROME, '--headless', '--disable-gpu', '--no-pdf-header-footer',
                    '--print-to-pdf=' + pdf, url], check=True, timeout=120)
    print('wrote', pdf)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Final Project Report - 20264232</title>
<style>
  @page { size: A4; margin: 15mm 17mm 16mm 17mm;
          @bottom-center { content: counter(page) " / " counter(pages); font: 8.5pt "Segoe UI", Arial, sans-serif; color: #666; } }
  * { box-sizing: border-box; }
  html { font-family: "Segoe UI", Arial, sans-serif; font-size: 10pt; line-height: 1.4; color: #191919; }
  body { margin: 0 auto; max-width: 176mm; }
  h1 { font-size: 19pt; line-height: 1.2; margin: 0 0 4pt; font-weight: 650; }
  h2 { font-size: 13.5pt; margin: 15pt 0 5pt; padding-top: 5pt; border-top: 1.2pt solid #191919; break-after: avoid; }
  h3 { font-size: 11pt; margin: 12pt 0 3pt; break-after: avoid; }
  p { margin: 0 0 6pt; }
  ul, ol { margin: 0 0 6pt; padding-left: 16pt; }
  li { margin-bottom: 2pt; }
  code { font-family: Consolas, "Courier New", monospace; font-size: 9.2pt; }
  .byline { color: #666; margin-bottom: 10pt; }
  .tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6pt; margin: 6pt 0 8pt; }
  .tile { border: 0.8pt solid #c2c2c2; border-radius: 4pt; padding: 5pt 8pt; break-inside: avoid; }
  .tile b { display: block; font-size: 16pt; line-height: 1.15; font-weight: 650; }
  .tile span { display: block; font-size: 8.6pt; color: #666; line-height: 1.3; margin-top: 2pt; }
  table { border-collapse: collapse; width: 100%; margin: 4pt 0 4pt; font-size: 9pt; line-height: 1.32; }
  table.keep { break-inside: avoid; }
  thead { display: table-header-group; break-after: avoid; }
  tr { break-inside: avoid; }
  td.nw { white-space: nowrap; }
  th, td { text-align: left; vertical-align: top; padding: 3pt 5pt; border-bottom: 0.6pt solid #dcdcdc; }
  th { border-bottom: 1pt solid #191919; font-weight: 650; }
  td.n, th.n { text-align: right; white-space: nowrap; }
  tr.sub td { background: #eef5fd; }
  figure { margin: 8pt 0 8pt; break-inside: avoid; }
  figcaption, .cap { font-size: 8.9pt; color: #444; margin: 3pt 0 8pt; line-height: 1.35; }
  figcaption b, .cap b { color: #191919; }
  .flow { display: flex; align-items: stretch; gap: 0; margin: 6pt 0 2pt; }
  .flow .box { flex: 1; border: 0.8pt solid #9a9a9a; border-radius: 4pt; padding: 5pt 6pt; font-size: 8.7pt; line-height: 1.3; }
  .flow .box b { display: block; font-size: 9.4pt; margin-bottom: 2pt; }
  .flow .box.rl { border: 1.4pt solid #257de0; background: #eef5fd; }
  .flow .box.aux { border-style: dashed; }
  .flow .arrow { flex: 0 0 14pt; display: flex; align-items: center; justify-content: center; color: #666; font-size: 12pt; }
  .net { display: grid; grid-template-columns: 1.05fr 14pt 1.5fr 14pt 0.9fr 14pt 1.25fr; align-items: center; gap: 0; margin: 6pt 0 2pt; font-size: 8.7pt; line-height: 1.3; }
  .net .box { border: 0.8pt solid #9a9a9a; border-radius: 4pt; padding: 5pt 6pt; }
  .net .box b { display: block; font-size: 9.4pt; }
  .net .arrow { text-align: center; color: #666; font-size: 12pt; }
  .net .stack { display: grid; gap: 5pt; }
  .eq { margin: 3pt 0 5pt 12pt; font-size: 10pt; line-height: 1.6; }
  .note { border-left: 2.5pt solid #257de0; padding: 2pt 0 2pt 8pt; margin: 6pt 0 8pt; break-inside: avoid; }
  .small { font-size: 9pt; color: #444; }
</style>
</head>
<body>

<h1>End-to-End Driving in CARLA Town05: PPO Fine-Tuning of an Imitation Policy with a Behaviour-Cloning Anchor</h1>
<p class="byline">Final Project Report &nbsp;·&nbsp; Student ID 20264232 &nbsp;·&nbsp; Yeoeun Kim &nbsp;·&nbsp; submission file <code>20264232_yeoeunkim.zip</code></p>

<h2>1. Summary</h2>
<p>The agent drives the fixed 1,185 m course end to end. One convolutional actor-critic network maps a front camera
image, a 2D LiDAR scan and the ego / route state of the <code>sensors</code> dict to two continuous outputs, pedal and steering
angle. It is trained in three stages: behaviour cloning on demonstrations of a rule-based expert (the expert is used
only to collect training data), one DAgger round, and <b>PPO fine-tuning</b> in CARLA. The submitted weights are
checkpoint 80 of the PPO run.</p>

<div class="tiles">
  <div class="tile"><b>100.00</b><span>Driving Score of the submitted model in each of 49 official runs (two PCs)</span></div>
  <div class="tile"><b>17.22</b><span>Driving Score of the baseline, our best PPO trained from scratch</span></div>
  <div class="tile"><b>0 / 100</b><span>failed runs of the submitted model when noise is added to its actions</span></div>
  <div class="tile"><b>0.003 s</b><span>slowest <code>act()</code> call in the final check (CPU)</span></div>
</div>

<p>What is new compared with the baseline, and where the report shows its effect:</p>
<ol>
  <li><b>PPO fine-tuning that does not destroy the imitation policy</b> (Sections 3.2 and 3.3): a behaviour-cloning term inside
      the PPO loss, a critic warm-up, a critic that does not change the shared encoder, and a KL limit. PPO from scratch
      reached 17.22; with this recipe every checkpoint scores 100.00. Without the behaviour-cloning term the same
      fine-tuning falls to 77–84 at three of five checkpoints.</li>
  <li><b>A reward that limits the speed in front of pedestrians</b> (Section 3.4). Under the earlier reward PPO learned to
      steer around waiting pedestrians instead of waiting; the official score did not show this.</li>
  <li><b>Two measurements beyond the Driving Score</b> (Section 3.5), a stopping-margin probe and a noise probe, used to compare
      checkpoints that all score 100 and to choose the submitted one.</li>
  <li><b>Observation and action design</b> (Sections 2.1, 2.2, 3.1): the route progress as a positional encoding, and a
      steering angle instead of a steering rate.</li>
</ol>

<h2>2. Method</h2>

<h3>2.1 Sensors and observation</h3>
<p>Two sensors are mounted on the car: a front RGB camera (160 × 120 pixels, field of view 90°, 1.3 m ahead of the
centre and 2.3 m high, pitched 5° down) and the course's 2D LiDAR (90 beams from −45° to +45°). The policy reads only
the <code>sensors</code> dict; the agent does not import <code>carla</code> or anything of the course code. Pedestrians,
cars and cones are visible to it only through the camera and the LiDAR.</p>
<table class="keep">
  <tr><th>Part</th><th class="n">Size</th><th>Content and preprocessing</th></tr>
  <tr><td>Ego state</td><td class="n">4</td><td>speed, current steering, signed lateral offset to the route, heading error to the route</td></tr>
  <tr><td>Route preview</td><td class="n">5</td><td>heading change of the route 10 to 50 m ahead (as in the skeleton)</td></tr>
  <tr><td>Route progress</td><td class="n">13</td><td><code>route_s</code> as a positional encoding: s / 1200 and sin / cos of 2πs / L for L = 1200, 600, 300, 150, 75, 37.5 m</td></tr>
  <tr><td>2D LiDAR</td><td class="n">90</td><td>ranges clipped to 50 m and scaled to 0–1</td></tr>
  <tr><td>Camera image</td><td class="n">14,400</td><td>every second pixel (60 × 80 × 3), scaled to 0–1</td></tr>
  <tr><td><b>Total</b></td><td class="n"><b>14,512</b></td><td>normalised per element; the mean and standard deviation come from the imitation data and stay fixed</td></tr>
</table>
<p><b>Why the route progress.</b> The course is fixed, and the right behaviour depends on where the car is: which lane
to use before each of the three lane closures in section 3, and where the crosswalk is. The lateral offset alone does not
say which lane is right, because the reference route itself jumps between lanes (at 341 m and 765 m). A single number
s / 1200 changes too slowly for a network to switch behaviour within a few metres, so the progress is also given as
sines and cosines of several wavelengths. The consequence is stated in Section 5: the policy is specific to this course.</p>

<h3>2.2 Action</h3>
<p>The network outputs two numbers in [−1, 1]: a <b>pedal</b> value (positive = throttle, negative = brake) and the
<b>steering angle</b>. <code>to_control()</code> only splits the pedal into throttle and brake and clips the values;
<code>act()</code> is "normalise the observation → network → clip". There is no hand-written rule and no controller
in the agent. In the evaluation the mean of the action distribution is used (deterministic policy).</p>

<h3>2.3 Network</h3>
<div class="net">
  <div class="stack">
    <div class="box"><b>Camera 60 × 80 × 3</b></div>
    <div class="box"><b>Vector, 112</b>ego 4, preview 5, progress 13, LiDAR 90</div>
  </div>
  <div class="arrow">→</div>
  <div class="box"><b>Shared encoder</b>Conv 5×5, 16, stride 2 → Conv 3×3, 32, stride 2 → Conv 3×3, 32, stride 2
      (ReLU) → FC 256 (ReLU). The 112 vector values are appended to the 256 image features.</div>
  <div class="arrow">→</div>
  <div class="box"><b>368 features</b></div>
  <div class="arrow">→</div>
  <div class="stack">
    <div class="box"><b>Actor head</b>FC 256 → FC 256 → 2 (tanh): mean of a Gaussian. Learned log-std, one per output.</div>
    <div class="box"><b>Critic head</b>FC 256 → FC 256 → 1: state value</div>
  </div>
</div>
<p class="cap"><b>Figure 1.</b> The actor-critic network, 729,861 parameters (encoder 408,576, actor head 160,770, critic head 160,513).
The hidden layers of the heads use tanh. The standard deviation of the policy starts at 0.15 (pedal) and 0.04 (steering).</p>

<h3>2.4 Training pipeline</h3>
<div class="flow">
  <div class="box aux"><b>1. Expert data</b>A rule-based driver that reads the simulator drives the course. Recorded: sensors → expert action. Data collection only.</div>
  <div class="arrow">→</div>
  <div class="box"><b>2. Behaviour cloning</b>The network learns the expert's action from the sensors. 31,645 samples.</div>
  <div class="arrow">→</div>
  <div class="box"><b>3. DAgger</b>The network drives with action noise, the expert labels each state. Retrained on 57,764 samples.</div>
  <div class="arrow">→</div>
  <div class="box rl"><b>4. PPO fine-tuning</b>The policy drives in CARLA and is updated with PPO on the reward of Section 2.7, plus a behaviour-cloning term. 204,800 steps.</div>
  <div class="arrow">→</div>
  <div class="box"><b>5. Checkpoint choice</b>Official score, stopping-margin probe, noise probe. Update 80 submitted.</div>
</div>
<p class="cap"><b>Figure 2.</b> The pipeline. Only the network of stage 4 is submitted; the expert of stage 1 is not part of the agent.</p>

<h3>2.5 Imitation learning (stages 1 to 3)</h3>
<p><b>Expert, for data collection only.</b> <code>collect_expert.py</code> contains a rule-based driver: pure pursuit
towards the centre of a planned lane, and a speed rule (cruise at 7 m/s, slower in curves, slower in proportion to the
gap to a pedestrian on the road or to a car ahead, so it stops in front of the crosswalk until the road is empty). It
reads positions from the simulator. The course rules allow a rule-based controller for collecting training data; nothing
of this file is imported by the agent.</p>
<p><b>Behaviour cloning.</b> 30 expert episodes (10 full course, 7 / 5 / 8 on sections 1 / 2 / 3). In 70 % of the
episodes the executed action is disturbed in short bursts while the recorded label stays the undisturbed expert action,
so the data contains recoveries. Loss: squared error between the mean action of the network and the expert action, with the
steering error weighted by 10. Adam, learning rate 10<sup>−3</sup> with cosine decay, batch 256, 50 epochs, 10 % of the
episodes held out (validation loss 0.0017).</p>
<p><b>DAgger.</b> The cloned network drives 22 more episodes with Gaussian noise on its actions (standard deviation 0.2 /
0.05 in 4 episodes, 0.25 / 0.06 in 18 episodes where the expert also takes over 20 % of the time), and the expert labels
every visited state. The network is then trained again on all 52 episodes (35 epochs). This matters for the next stage:
PPO explores with noise, and the DAgger data covers the states that noise leads to.</p>
<p>Both imitation models already score 100.00 in the official evaluation (3 runs each). They contain no RL and are only
the starting point of stage 4.</p>

<h3>2.6 RL algorithm: PPO fine-tuning (stage 4)</h3>
<p>The RL algorithm is PPO with the clipped surrogate objective and GAE, implemented in <code>train_rl.py</code>. The
policy collects rollouts of 2,048 steps in CARLA with its own stochastic actions, and each update minimises</p>
<p class="eq">L = L<sub>clip</sub> + 0.5 · L<sub>value</sub> + c<sub>BC</sub> · L<sub>BC</sub><br>
L<sub>BC</sub> = mean over expert samples of [ (μ<sub>pedal</sub> − a*<sub>pedal</sub>)² + 10 · (μ<sub>steer</sub> − a*<sub>steer</sub>)² ]</p>
<p>where μ is the mean action of the policy and a* the expert label. For every PPO minibatch an equally large minibatch
is drawn from the stored imitation data (57,764 samples); the expert is not queried during PPO. The submitted run uses
c<sub>BC</sub> = 10.</p>
<table>
  <tr><th>Setting</th><th>Value</th><th>Reason</th></tr>
  <tr><td>Rollout, epochs, minibatch</td><td>2,048 steps, up to 10 epochs, 256</td><td>skeleton values</td></tr>
  <tr><td>γ, λ, clip range</td><td>0.99, 0.95, 0.2</td><td>skeleton values</td></tr>
  <tr><td>Learning rate</td><td>3 × 10<sup>−5</sup> (encoder, actor), 3 × 10<sup>−4</sup> (critic head)</td><td>small steps for the pre-trained policy; the new critic has to learn fast</td></tr>
  <tr><td>KL limit</td><td>stop the epochs of an update when the approximate KL exceeds 1.5 × 0.01</td><td>from-scratch runs collapsed with a KL of 0.04–0.16 (Section 3.1)</td></tr>
  <tr><td>Critic warm-up</td><td>first 10 updates train the critic head only</td><td>the imitation model has no trained critic; with random values the first advantages are noise</td></tr>
  <tr><td>Critic and encoder</td><td>the value loss does not update the shared encoder</td><td>the critic's large gradients must not change the features the actor relies on</td></tr>
  <tr><td>Observation normalisation</td><td>frozen</td><td>keep the statistics the imitation model was trained with</td></tr>
  <tr><td>Exploration std</td><td>starts at 0.15 (pedal) / 0.04 (steering), learned</td><td>measured with the imitation model: 0.2 / 0.05 gave 4 of 4 full runs without collision, 0.25 / 0.06 one pedestrian collision in 7</td></tr>
  <tr><td>Episodes</td><td>full course 70 %, section 1 only 30 %</td><td>more practice at the crosswalk, the hardest part</td></tr>
  <tr><td>Other</td><td>entropy coefficient 0, gradient clip 0.5, rewards × 0.1, seed 42</td><td></td></tr>
</table>
<p>The run has 100 updates (204,800 steps, 1.3 hours). During the critic warm-up the explained variance of the critic rose
from {{EV1}} to {{EV10}}. In updates 11 to 100 the actor, the encoder and the critic are all updated by the loss above;
the approximate KL stayed below 0.009. The submitted checkpoint, update 80, has 70 actor updates (143,360 steps
after the warm-up); the mean of its two exploration standard deviations had moved from {{STD0}} to {{STD80}}.</p>

<h3>2.7 Reward</h3>
<p>The reward (variant <code>safe3</code> in <code>training.py</code>) is used only for training and may read the
simulator. One step is 0.1 s.</p>
<table>
  <tr><th>Term</th><th>Value per step</th><th>Purpose</th></tr>
  <tr><td>Progress</td><td>+1.0 per metre of route progress, counted only up to 7 m/s (at most +0.7)</td><td>drive along the route; no gain from driving faster than the expert's cruise speed</td></tr>
  <tr><td>Steering change</td><td>−0.1 × |change of the steering|</td><td>smooth steering</td></tr>
  <tr><td>Lane departure</td><td>−5 per event</td><td>the evaluation's lane infraction</td></tr>
  <tr><td>Standing still</td><td>−0.1 while slower than 1 m/s, except when a moving obstacle is within 15 m in the path or a pedestrian is on the road ahead</td><td>do not stop without a reason, but waiting behind pedestrians and traffic is free</td></tr>
  <tr><td>Time to collision</td><td>−2.0 × (1 − TTC / 3 s) when the TTC to an obstacle in the path is below 3 s</td><td>do not approach obstacles fast</td></tr>
  <tr><td>Speed near pedestrians</td><td>−0.3 per m/s above the allowed speed 0.5 × (gap − 7 m), while a pedestrian is on the road within 30 m ahead</td><td>closer than 7 m any movement loses reward, also when the pedestrian is in another lane (Section 3.4)</td></tr>
  <tr><td>End of episode</td><td>+100 at the goal; −100 for a collision, for less than 5 m of progress in 60 s, or for being 30 m off the route</td><td>a training episode ends at the first collision</td></tr>
</table>

<h3>2.8 Choice of the checkpoint</h3>
<p>Checkpoints were saved every 10 updates. All of them score 100.00 in the official evaluation, so the choice was made with
the two probes of Section 3.5. Update 80 of the run with c<sub>BC</sub> = 10 was chosen because it is the checkpoint with
the most PPO updates that showed no failure in 100 runs with action noise, and it scored 100.00 in 30 further official runs.</p>

<h2>3. Novelty: what changed, why, and the effect</h2>
<p>The baseline is PPO trained from scratch with the skeleton's settings (run D below, Driving Score 17.22). The table
lists the changes; each comparison is between single training runs with seed 42, and the Driving Score is the mean of 3 official runs
unless stated otherwise.</p>
<table>
  <tr><th>Change</th><th>Why</th><th>Effect compared with the run without it</th></tr>
  <tr><td>Steering angle instead of steering rate as action</td><td>noise on a rate adds up to a random walk of the steering wheel</td><td>segment ends reached during 50 updates: 0 → 25; Driving Score 9.26 (the steering-rate run never reached a segment end and was not evaluated)</td></tr>
  <tr><td>KL limit in PPO (together with a penalty for standing still)</td><td>the policy collapsed to standing still after an early peak</td><td>0.00 → <b>17.22</b>; approximate KL 0.04–0.16 → 0.01–0.02, no collapse</td></tr>
  <tr><td>Imitation pre-training, then PPO fine-tuning with the recipe of Section 2.6 (and the route-progress input)</td><td>PPO from scratch did not learn to wait at the crosswalk</td><td>17.22 → <b>100.00</b>; several things changed at once in this step</td></tr>
  <tr><td>Behaviour-cloning term in the PPO loss, c<sub>BC</sub> = 0 / 2 / 10</td><td>keep the fine-tuned policy close to safe behaviour</td><td>update 100: 78.99 → 100.00 → 100.00; pedestrian collisions during training {{BC0_HITS}} → 0 → 0; failures under action noise 10/30 → 4/30 → 1/60</td></tr>
  <tr><td>Reward <code>safe2</code> → <code>safe3</code> (speed limit near pedestrians)</td><td>PPO replaced waiting by steering around the pedestrians</td><td>Driving Score 100.00 → 100.00; minimum gap to the pedestrians at update 100: 4.1 m → 6.7 m</td></tr>
  <tr><td>Stopping-margin and noise probes</td><td>the Driving Score is 100 for every checkpoint and cannot rank them</td><td>found the two problems above, which 15 official runs did not show; used to choose the submitted checkpoint</td></tr>
</table>

<h3>3.1 Baseline: PPO from scratch</h3>
<table>
  <tr><th>Run</th><th>Agent and change</th><th class="n">Steps</th><th class="n">Driving Score</th><th>What happened</th></tr>
  <tr><td>A</td><td>camera + LiDAR, CNN, action [pedal, steering rate], skeleton PPO settings</td><td class="n">1,024,000</td><td class="n">not evaluated</td><td>converged to standing still at the start: after update 51 about 100 % of the episodes ended as "too slow" after 0.3–0.6 m</td></tr>
  <tr><td>B</td><td>LiDAR only, MLP: steering rate → <b>steering angle</b> (two short runs)</td><td class="n">102,400</td><td class="n">9.26</td><td>segment ends reached in training: 0 → 25; mean return of the last 10 episodes −85 → +127</td></tr>
  <tr><td>C</td><td>A with the steering angle</td><td class="n">1,024,000</td><td class="n">0.00</td><td>best return at update 13, then collapse to standing still; approximate KL 0.04–0.16</td></tr>
  <tr><td>D</td><td>C + <b>KL limit 0.02</b> + penalty for standing still</td><td class="n">409,600</td><td class="n"><b>17.22</b></td><td>stable; sections 2 and 3 learned on their own segments, but it does not wait at the crosswalk</td></tr>
  <tr><td>E</td><td>D continued with a first safety reward</td><td class="n">+409,600</td><td class="n">0.00</td><td>the car stopped 20–50 m before the first lane closure, probably because the time-to-collision penalty of that reward also applied to static obstacles</td></tr>
</table>
<p>Run D is the baseline of this report. Its limit is the crosswalk at 207 m (Figure 3, left): of {{SCRATCH_N}} full-course
training episodes {{SCRATCH_GOALS}} reached the goal, and in the last 40 % of the training none of the {{LATE_N}} full-course
episodes got beyond {{LATE_MAX}} m. In the official evaluation every checkpoint hit pedestrians. Waiting there means about 12 s
without any progress reward, and the stochastic policy has to keep the brake on for all of that time, which random exploration
rarely produces. This is our explanation; we did not test it separately.</p>
<p>A small finding from these runs: the skeleton's initial mean pedal of 0.3 is below the throttle that moves the car
(a constant 0.3 gives 0.9 m/s, 0.5 gives 15 m/s), so all later agents start with a mean pedal of 0.5.</p>

<h3>3.2 Imitation pre-training and PPO fine-tuning</h3>
<figure>{{F2}}
<figcaption><b>Figure 3.</b> Learning curves of the baseline and of the submitted run, shown as the route progress at the end of
every full-course training episode (episodes on single sections are not shown). Left: PPO from scratch reaches the goal in
{{SCRATCH_GOALS}} episodes and then settles at the crosswalk. Right: after imitation pre-training all {{FT_N}} full-course
episodes of the PPO run reach the goal, with exploration noise, from the first update on. Besides the pre-training, the two runs also differ in the route-progress input,
the reward and the PPO settings.</figcaption></figure>
<p>Starting PPO from the imitation model removes the exploration problem at the crosswalk: the policy already waits, and PPO
only has to keep and refine this. The Driving Score rises from 17.22 to 100.00. The imitation model alone already scores
100.00, so the question for the RL stage is a different one: does PPO keep the driving intact while it optimises the reward?
With a plain PPO update it does not (Section 3.3). With the recipe of Section 2.6 it does, and the return it optimises
increases: the mean return of full-course training episodes is {{RET0}} during the warm-up (policy = imitation model,
{{RET0_N}} episodes, standard deviation {{RET0_SD}}) and {{RET1}} in updates 41 to 80 ({{RET1_N}} episodes, standard deviation {{RET1_SD}}).</p>

<h3>3.3 Ablation: the behaviour-cloning term in the PPO loss</h3>
<p>Three PPO runs that differ only in c<sub>BC</sub> (same start model, reward <code>safe3</code>, seed and settings).</p>
<table class="keep">
  <tr><th rowspan="2">c<sub>BC</sub></th><th colspan="5">Driving Score at update (3 official runs each)</th><th class="n" rowspan="2">Pedestrian collisions<br>in training</th><th class="n" rowspan="2">Noise-probe failures<br>at update 100</th><th class="n" rowspan="2">L<sub>BC</sub> at<br>update 100</th></tr>
  <tr><th class="n">20</th><th class="n">40</th><th class="n">60</th><th class="n">80</th><th class="n">100</th></tr>
  <tr><td class="nw">0 (plain PPO)</td><td class="n">100.00</td><td class="n">83.66</td><td class="n">100.00</td><td class="n">77.42</td><td class="n">78.99</td><td class="n">{{BC0_HITS}}</td><td class="n">10 / 30</td><td class="n">not logged</td></tr>
  <tr><td>2</td><td class="n">100.00</td><td class="n">100.00</td><td class="n">100.00</td><td class="n">100.00</td><td class="n">100.00</td><td class="n">0</td><td class="n">4 / 30</td><td class="n">{{BC2_LOSS}}</td></tr>
  <tr class="sub"><td class="nw">10 (submitted)</td><td class="n">100.00</td><td class="n">100.00</td><td class="n">100.00</td><td class="n">100.00</td><td class="n">100.00</td><td class="n">0</td><td class="n">1 / 60</td><td class="n">{{BC10_LOSS}}</td></tr>
</table>
<figure>{{F3}}
<figcaption><b>Figure 4.</b> Left: without the behaviour-cloning term the policy starts to hit pedestrians at update 47; all {{BC0_HITS}}
collisions are at the crosswalk (205 m). Right: with c<sub>BC</sub> = 2 the policy still drifts away from the expert actions;
with c<sub>BC</sub> = 10 the imitation loss stays at its starting level.</figcaption></figure>
<p>Without the term, PPO with the same reward, KL limit and warm-up lowers the Driving Score at three of five checkpoints:
the car leaves earlier at the crosswalk (the section-1 episodes become about 4 s shorter) and collides. With the term all
checkpoints score 100.00 and no training episode ends in a collision. The stronger coefficient also reduces the failures in
the noise probe at update 100 (10/30, 4/30, 1/60), although the last two counts are too small to separate them reliably.</p>

<h3>3.4 Reward: a speed limit in front of pedestrians</h3>
<p>The first fine-tuning run used the reward <code>safe2</code>: the terms of Section 2.7 without the speed limit near
pedestrians. Its five checkpoints all scored 100.00 in 15 official runs. The stopping-margin probe showed a different
picture (Figure 5): from update 80 on the car no longer waited reliably. At update 80 it passed the crosswalk while pedestrians were
on the road in 4 of 8 runs, at update 100 it collided in 2 of 8, and it swerved up to 2.2 m to the side before the
crosswalk (imitation model: 0.1 m). The reason is in the reward: passing next to a pedestrian in the other lane earned the
full progress reward and only a collision was punished, so driving around the pedestrians had the higher return.</p>
<figure>{{F4}}
<figcaption><b>Figure 5.</b> Two PPO runs that differ only in the reward (c<sub>BC</sub> = 2 in both). With <code>safe2</code>
the stopping margin collapses after update 60; with <code>safe3</code> it stays at the level of the imitation model, and
all 40 probe runs of its five checkpoints wait until the road is empty.</figcaption></figure>
<p><code>safe3</code> adds the allowed speed 0.5 × (gap − 7 m) in front of any pedestrian on the road and charges three
times the progress reward for every m/s above it. The gain 0.5 is that of the expert's speed rule, and the expert stands
6.6 m from the pedestrians, so standing there is free and creeping forward is not. Moving close to a pedestrian now loses
reward in whichever lane the pedestrian is. The problem of <code>safe2</code> was almost invisible in the score: in one
further run on the official course its update-60 checkpoint hit a pedestrian (score 46.51), after 100.00 in all three
runs of the official evaluation.</p>

<h3>3.5 Measurements beyond the Driving Score</h3>
<p>The official evaluation is close to deterministic and saturates at 100, so it cannot tell a policy that waits with a
6.6 m margin from one that drives past pedestrians on the road without touching them. Two probes were added (<code>margin_probe.py</code>,
both with the official course):</p>
<ul>
  <li><b>Stopping-margin probe.</b> The deterministic policy drives section 1 eight times. Recorded: the minimum gap
      between the front bumper and a pedestrian on the road, whether the car starts before the road is empty, and the
      largest distance from the expert's driving line.</li>
  <li><b>Noise probe.</b> Gaussian noise with standard deviation 0.3 (pedal) and 0.06 (steering) is added to every
      action, more than the exploration noise of the training (0.15 / 0.04). A run fails if the car collides or passes
      the crosswalk closer than 5 m to a pedestrian on the road. 30 runs on section 1, and for the candidates 60 more
      with another seed and 10 runs over the full course.</li>
</ul>
<table class="keep">
  <tr><th>Model</th><th class="n">Actor updates</th><th class="n">Official Driving Score</th><th class="n">Failed noise-probe runs</th></tr>
  <tr><td>Imitation model (start of PPO)</td><td class="n">0</td><td class="n">100.00 (3 runs)</td><td class="n">0 / 40</td></tr>
  <tr><td><code>safe3</code>, c<sub>BC</sub> = 0, update 100</td><td class="n">90</td><td class="n">78.99 (3 runs)</td><td class="n">10 / 30</td></tr>
  <tr><td><code>safe3</code>, c<sub>BC</sub> = 2, update 20</td><td class="n">10</td><td class="n">100.00 (36 runs)</td><td class="n">0 / 100</td></tr>
  <tr><td><code>safe3</code>, c<sub>BC</sub> = 2, update 100</td><td class="n">90</td><td class="n">100.00 (33 runs)</td><td class="n">4 / 30</td></tr>
  <tr class="sub"><td><code>safe3</code>, c<sub>BC</sub> = 10, update 80 (submitted)</td><td class="n">70</td><td class="n">100.00 (49 runs)</td><td class="n">0 / 100</td></tr>
  <tr><td><code>safe3</code>, c<sub>BC</sub> = 10, update 100</td><td class="n">90</td><td class="n">100.00 (3 runs)</td><td class="n">1 / 60</td></tr>
</table>
<p>The probe separates models that the official score treats as equal: with c<sub>BC</sub> = 2 the policy is safe at update 20 but
fails 4 of 30 noisy runs at update 100, although it scored 100.00 in 33 official runs. Over the five checkpoints of the
c<sub>BC</sub> = 10 run there were 2 failures in 180 noisy runs on section 1 (one each at updates 60 and 100, both a pass next to a
pedestrian without a collision).</p>

<h3>3.6 Changes that did not help</h3>
<ul>
  <li><b>A reward for waiting</b> (<code>safe4</code>: +0.7 per step while standing in front of a pedestrian on the road).
      Official score and stopping margin as with <code>safe3</code>; noise-probe failures 2/40 at update 100 and 1/40 at
      update 20, not distinguishable from <code>safe3</code> (4/30 and 0/40). Not used.</li>
  <li><b>A faster expert</b> (cruise speed 9 instead of 7 m/s, all stages repeated). The run time fell from about 194 s to
      165 s with the same Driving Score of 100.00, but the time is not scored, and the noise-probe failures rose from 0/30
      to 13/30 at update 20 (11 of them collisions). Not used. It shows that the stopping margin, not the score, is what
      a faster policy gives up first.</li>
</ul>

<h2>4. Results of the submitted model</h2>
<table class="keep">
  <tr><th>Measurement</th><th class="n">Runs</th><th>Result</th></tr>
  <tr><td>Official evaluation (<code>evaluate.py</code>), development PC</td><td class="n">33</td><td>Driving Score 100.00 in every run; route completion 100, no collision, no lane departure; 194–196 s per run</td></tr>
  <tr><td>Final check (<code>make_submission.py</code>), development PC</td><td class="n">3</td><td>100.00 in every run (194–195 s); slowest <code>act()</code> 0.003 s; <code>RESULT: READY TO SUBMIT</code>, no warnings</td></tr>
  <tr><td>Official evaluation on a second PC with a different GPU (RTX 4070)</td><td class="n">13</td><td>100.00 in every run; 194–195 s per run</td></tr>
  <tr><td>Stopping-margin probe, section 1</td><td class="n">8</td><td>waits in all runs; minimum gap to the pedestrians at least 6.4 m</td></tr>
  <tr><td>Noise probe, section 1</td><td class="n">90</td><td>no collision and no pass closer than 5 m. In one run the car started just before the last pedestrian had left the road (minimum gap 5.4 m)</td></tr>
  <tr><td>Noise probe, full course</td><td class="n">10</td><td>all runs reach the goal without a collision; smallest gap to the car ahead 46.8 m; at most 0.87 m from the expert's driving line</td></tr>
</table>
<p>The run time of about 195 s is far below the limit of 600 s. The policy drives at the expert's cruise speed of 7 m/s and does not
catch up with the slow traffic of section 2.</p>

<h2>5. Limitations</h2>
<ul>
  <li><b>The effect of the RL stage on the score is neutral.</b> The imitation model already scores 100.00 on this course, and
      the PPO stage keeps this score. What the PPO stage changes measurably is the training return (Section 3.2). Most of
      the design work went into making PPO safe to run on this policy, not into raising the score with it.</li>
  <li><b>One seed per run.</b> Every comparison is between single training runs. The large effects (17.22 → 100.00; c<sub>BC</sub> = 0
      against 2 and 10; <code>safe2</code> against <code>safe3</code>) are clear, the small ones (4/30 against 1/60) are not.</li>
  <li><b>Rare failures remain possible.</b> 0 failures in 100 noisy runs is compatible with a true failure rate of up to about
      3 %. The noise probes were run on one PC only.</li>
  <li><b>Not ablated separately:</b> the route-progress encoding, the critic warm-up, the separated critic and the frozen
      normalisation were introduced together with the imitation pre-training.</li>
  <li><b>Why failures remain with c<sub>BC</sub> = 10 is not known.</b> One possible reason is the discount: with γ = 0.99, waiting
      12 s (120 steps) reduces the value of everything after the crosswalk to 30 %, which favours leaving early.</li>
  <li><b>The policy is specific to this course,</b> because the route progress is an input.</li>
</ul>

<h2>6. Files</h2>
<p><code>agent/training/</code> in the zip contains the code of every stage (<code>collect_expert.py</code>,
<code>train_il.py</code>, <code>train_rl.py</code>, <code>training.py</code>, <code>margin_probe.py</code>,
<code>promote_model.py</code>), the recorded settings of the three training runs (<code>configs/</code>) and a
<code>README.md</code> with the exact commands. The submitted <code>model.pth</code> is checkpoint
<code>update_80</code> of the PPO run <code>20261212-1805_local_csteer-s-il-ppo-safe3-bc10</code>.</p>

</body>
</html>
"""


if __name__ == '__main__':
    html_path = build()
    if '--no-pdf' not in sys.argv:
        to_pdf(html_path)
