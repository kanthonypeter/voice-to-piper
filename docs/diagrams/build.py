"""Builds voice-to-piper flow diagrams: one HTML page and one PNG per drawing (rendered with headless Edge)."""
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
body{font-family:'Segoe UI',system-ui,sans-serif;color:#2C2C2C;background:#fff;margin:0;padding:24px 32px;max-width:900px}
h1{font-size:24px;font-weight:600;margin:0 0 6px} h2{font-size:19px;font-weight:600;margin:32px 0 8px}
p,li{font-size:15px;line-height:1.6} .muted{color:#5E5E5E} .tag{font-size:12px;border-radius:4px;padding:1px 6px;margin-left:4px}
.built{background:#E1F5EE;color:#085041} .todo{background:#FAEEDA;color:#633806} .decide{background:#EEEDFE;color:#3C3489}
svg{display:block;width:680px;max-width:100%;margin:8px 0}
.t,.th{font:14px 'Segoe UI',sans-serif;fill:#2C2C2C} .th{font-weight:600} .ts{font:12px 'Segoe UI',sans-serif;fill:#5E5E5E}
.box{fill:#F7F6F2;stroke:#B3B3B3}
.arr{stroke:#5E5E5E;stroke-width:1.5;fill:none} .leader{stroke:#878787;stroke-width:1;stroke-dasharray:4 3;fill:none}
.c-purple>rect,rect.c-purple{fill:#EEEDFE;stroke:#534AB7} .c-purple>.th{fill:#3C3489} .c-purple>.ts{fill:#534AB7}
.c-teal>rect{fill:#E1F5EE;stroke:#0F6E56} .c-teal>.th{fill:#085041} .c-teal>.ts{fill:#0F6E56}
.c-coral>rect{fill:#FAECE7;stroke:#993C1D} .c-coral>.th{fill:#712B13} .c-coral>.ts{fill:#993C1D}
.c-amber>rect{fill:#FAEEDA;stroke:#854F0B} .c-amber>.th{fill:#633806} .c-amber>.ts{fill:#854F0B}
.c-gray>rect{fill:#FAFAFA;stroke:#878787} .c-gray>.th{fill:#2C2C2C} .c-gray>.ts{fill:#5E5E5E}
"""
DEFS = ('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M1 1 L9 5 L1 9" fill="none" stroke="#5E5E5E" stroke-width="1.5"/></marker></defs>')


def box(x, y, w, title, sub=None, cls="box", h=None):
    h = h or (56 if sub else 44)
    cx = x + w / 2
    if cls == "box":
        g = f'<g><rect class="box" x="{x}" y="{y}" width="{w}" height="{h}" rx="8" stroke-width="0.8"/>'
    else:
        g = f'<g class="{cls}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" stroke-width="0.8"/>'
    if sub:
        g += (f'<text class="th" x="{cx}" y="{y+18}" text-anchor="middle" dominant-baseline="central">{title}</text>'
              f'<text class="ts" x="{cx}" y="{y+38}" text-anchor="middle" dominant-baseline="central">{sub}</text>')
    else:
        g += f'<text class="th" x="{cx}" y="{y+h/2}" text-anchor="middle" dominant-baseline="central">{title}</text>'
    return g + "</g>"


def line(x1, y1, x2, y2, cls="arr", head=True):
    m = ' marker-end="url(#arrow)"' if head else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{cls}"{m}/>'


def path(d):
    return f'<path d="{d}" class="arr" marker-end="url(#arrow)"/>'


def svg(h, body):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 {h}">{DEFS}{body}</svg>'


P, T, A, C = "c-purple", "c-teal", "c-amber", "c-coral"


def row3(y, items, cls):
    return "".join(box(40 + i * 210, y, 180, t, s, cls) for i, (t, s) in enumerate(items))


def drops(y1, y2, xs=(130, 340, 550)):
    return "".join(line(x, y1, x, y2) for x in xs)


flow = svg(890, "".join([
    box(220, 40, 240, "Your voices", "Open one, or New voice"),
    line(340, 96, 340, 134),
    box(170, 136, 340, "Name it, pick how, tick the box", "Start stays grey until consent is ticked", A),
    line(340, 192, 340, 230),
    box(220, 232, 240, "How is it made?", None, h=44),
    path("M340 276 L340 294 L200 294 L200 314"), path("M340 294 L480 294 L480 314"),
    box(80, 316, 240, "Use my own recordings", "One long recording or a .zip", T),
    box(360, 316, 240, "Clone from a short sample", "Record about 30 s; quality checked", P),
    line(200, 372, 200, 410), line(480, 372, 480, 410),
    box(80, 412, 240, "Cut it into sentences", "Whisper; fix unsure clips (not .zip)", T),
    box(360, 412, 240, "Preview and approve", "Hear 3 sentences in your voice", P),
    line(480, 468, 480, 506),
    box(360, 508, 240, "Speak and check sentences", "Quick 300 · Standard 800 · Best 1300", P),
    path("M200 468 L200 584 L330 584 L330 602"), path("M480 564 L480 584 L350 584 L350 602"),
    box(200, 604, 280, "Train the Piper voice", "Pause and resume any time", C),
    line(340, 660, 340, 698),
    box(200, 700, 280, "Export and test", "Makes the .onnx file"),
    line(340, 756, 340, 794),
    box(200, 796, 280, "Your voice is ready", "Listen, try a line, download"),
]))

parts = [
    '<g class="c-gray"><rect x="40" y="40" width="250" height="400" rx="16" stroke-width="0.8"/>'
    '<text class="th" x="60" y="68">Your voices</text><text class="ts" x="60" y="86">One trains, the rest wait in line</text></g>',
    box(60, 104, 210, "New voice", None),
    box(60, 180, 210, "My voice", "Training · at most 40 min left", C),
    box(60, 256, 210, "Story voice", "Waiting to train (next)", A),
    box(60, 332, 210, "Test voice", "Ready to download", T),
    line(270, 208, 318, 208),
    '<g class="c-gray"><rect x="320" y="40" width="320" height="400" rx="16" stroke-width="0.8"/>'
    '<text class="th" x="340" y="68">Inside one voice</text><text class="ts" x="340" y="86">Refreshed every few seconds</text></g>',
    box(340, 104, 280, "Sentences: 142 of 300", "Cloning only, before training", C),
    box(340, 180, 280, "Pass 120 of at most 497", "Then training, with time left", C),
    box(340, 256, 280, "Pause / Resume", "Saves and frees the computer"),
    box(340, 332, 280, "Voice folder", "Recordings, clips, saves, voice"),
    '<text class="ts" x="340" y="480" text-anchor="middle">Coral = working now; amber = waiting; teal = finished</text>',
]
projects = svg(510, "".join(parts))

stages = [("1. Check the install", "Packages, a small device test"), ("2. Check the clips", "At least 50; 10 GB free disk"),
          ("3. Plan", "GPU: time settings; size the run"), ("4. Train", "Saves every 10 minutes"),
          ("5. Export", "Checkpoint to .onnx, on the CPU"), ("6. Smoke test", "Speaks 4 lines, checks the sound"),
          ("7. Model card", "MODEL_CARD.md and build.json")]
parts = []
for i, (t, s_) in enumerate(stages):
    y = 40 + i * 86
    parts.append(box(160, y, 300, t, s_, C if i == 3 else P))
    parts.append(line(460, y + 28, 478, y + 28, "leader", False))
    if i < 6:
        parts.append(line(310, y + 56, 310, y + 84))
parts += [line(478, 68, 478, 584, "leader", False),
          box(500, 126, 140, "progress.json", "Stage and pass, for the app"), line(478, 154, 498, 154, "leader", False),
          box(20, 126, 120, "Clips", "From the app"), line(140, 154, 158, 154),
          box(500, 298, 140, "Pause file", "Save, exit code 3"), line(498, 326, 480, 326),
          box(20, 298, 120, "LJSpeech", "Base voice"), line(140, 326, 158, 326),
          '<text class="ts" x="310" y="648" text-anchor="middle">Coral = the long stage; grey = files and inputs beside it</text>']
engine = svg(680, "".join(parts))

cols = [(48, "Whisper check", "Words, on the CPU", T), (192, "Speaker check", "Match score, CPU", T),
        (336, "Training engine", "Piper + LJSpeech", C), (480, "Cloning app", "Voicebox/VoiceStudio", "c-gray")]
parts = ['<g class="c-gray"><rect x="40" y="40" width="600" height="550" rx="20" stroke-width="0.8"/>'
         '<text class="th" x="60" y="68">The user\'s computer</text><text class="ts" x="60" y="86">Linux; works offline after the install</text></g>',
         box(200, 104, 240, "Web page", "Browser, port 3920", P), line(320, 160, 320, 190),
         box(180, 192, 280, "voice-to-piper app", "Voices, consent, waiting line", P),
         line(460, 220, 488, 220), box(490, 192, 130, "Voices folder", "One per voice")]
for x, t, s_, c in cols:
    cx = x + 68
    parts.append(path(f"M320 248 L320 268 L{cx} 268 L{cx} 290"))
    parts.append(box(x, 292, 136, t, s_, c))
parts += ['<text class="ts" x="188" y="370" text-anchor="middle">Installed with the app</text>',
          '<text class="ts" x="548" y="370" text-anchor="middle">Separate install,</text>',
          '<text class="ts" x="548" y="388" text-anchor="middle">clone mode only</text>',
          line(404, 348, 404, 408),
          box(284, 410, 240, "PyTorch", "Built for this GPU or the CPU"),
          line(404, 504, 404, 468),
          box(284, 506, 240, "install.sh", "Packages and models; no drivers", A)]
components = svg(630, "".join(parts))

PAGE = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>voice-to-piper: how it works</title><style>{CSS}</style></head><body>
<h1>voice-to-piper: how it works</h1>
<p class="muted">Goal: a voice in, a Piper voice file (.onnx + .onnx.json) out, running offline.
Names and timings in the illustrations are examples.</p>

<h2>1. The user's path</h2>
<p class="muted">Amber = the consent tick box; teal = the person's real voice; purple = a cloning model makes the clips; coral = the long stage.</p>
{flow}
<ol>
<li><b>Your voices.</b> Shown once you have a voice: open one, or press New voice. Each keeps its recordings and training. <span class="tag built">built</span></li>
<li><b>The first screen.</b> Name the voice, choose how it is made, see the time this computer will take, and tick the box "I confirm this is my voice, or the person whose voice it is has agreed to it being made." Start stays greyed out until it is ticked, the server refuses a voice without it, and nothing is recorded or stored before it. The checkbox records permission without verifying the speaker’s identity. <span class="tag built">built</span></li>
<li><b>How is it made?</b>
<ul><li><b>Use my own recordings</b> (closest to the real voice): one long recording (it must give at least 50 sentences, so about 5 minutes at the least; 25 minutes or more is best), which the app cuts into sentences and writes down with Whisper, listing the clips it was unsure of to correct or leave out. At least 50 must be left. A .zip with <code>metadata.csv</code> and the clips skips this and is ready to train. Nothing is cloned, so there is no preview. <span class="tag built">built</span></li>
<li><b>Clone from a short sample</b> (least effort): record or upload about 30 seconds; a sample that fails the quality check must be recorded again. Hear three preview sentences in the copied voice and approve them. On the training screen pick Quick, Standard or Best (300, 800 or 1300 sentences; Best only on a GPU). After Start training the cloning app speaks them and Whisper drops any that don't say their words or are cut off or too long; if fewer than half pass, it stops and asks for a cleaner sample. Then training begins. Needs a cloning app; a graphics card is recommended. <span class="tag built">built</span></li></ul></li>
<li><b>Train the Piper voice.</b> Starts from the LJSpeech voice (public domain). Pause saves and frees the computer; Resume continues from the last save (a speed measurement that was running starts over, and choosing a different size starts training again). It also saves about every 10 minutes (built; not yet tested in a long run). <span class="tag built">Pause and Resume built and tested</span></li>
<li><b>Export and test.</b> The <code>.onnx</code> + <code>.onnx.json</code>, proven by speaking a sentence in plain Piper. <span class="tag built">built and tested</span></li>
<li><b>Your voice is ready.</b> Listen to it, type a line to hear it speak, then download one zip: the voice, <code>MODEL_CARD.md</code>, <code>README.txt</code>, a test sentence, and your own line as <code>my-sentence.wav</code> if you tried one. "Delete my recordings" keeps the voice. <span class="tag built">built</span></li>
</ol>

<h2>2. Your voices and live progress</h2>
{projects}
<ul>
<li><b>Many voices, one at a time.</b> Make as many voices as you like. The GPU or CPU does one heavy job well, so one voice trains and the others wait in line ("Waiting to train (next)") and start by themselves; "Take out of the line" removes a waiting voice. A preview can't start while another voice is training or making its preview, and training can't start while another voice makes its preview. Cutting a long recording into sentences is not held back by this rule.</li>
<li><b>Each voice is a folder</b> with its recordings, clips, training saves, log and finished voice. Training that was running or waiting picks up again when the app restarts; cutting a recording or making a preview has to be started again.</li>
<li><b>Live numbers</b>, refreshed every few seconds: the current step, sentences spoken and checked (cloning, before training), then the training pass and the time left, an estimate based on the server’s speed.</li>
<li><b>Pause</b> saves and frees the computer; Resume continues from the last save. You can close the page.</li>
</ul>

<h2>3. Inside the training engine (<code>pvb.py build</code>)</h2>
<p class="muted">The same for both ways of making a voice, numbered as in the engine's README. The app runs it as a separate program and talks to it through two small files.</p>
{engine}
<ol>
<li><b>Check the install:</b> imports every package and runs a small calculation on the chosen GPU or CPU, compared with a CPU result.</li>
<li><b>Check the clips:</b> every clip in <code>metadata.csv</code> reads; at least 50. The build also needs 10 GB of free disk and the LJSpeech base voice.</li>
<li><b>Plan:</b> on a GPU, times precision and batch sizes on your data (5&ndash;10 minutes) and keeps the fastest that stays stable. Then sizes the run so each stretch of audio is heard about 75 times when fine-tuning from LJSpeech; that is usually several hundred passes over the clips.</li>
<li><b>Train:</b> fine-tunes the LJSpeech voice (public domain). Saves every 5 passes and every 10 minutes. When the app's pause file appears it saves and exits with code 3.</li>
<li><b>Export:</b> the checkpoint becomes the <code>.onnx</code> + <code>.onnx.json</code>, on the CPU.</li>
<li><b>Smoke test:</b> speaks four lines and fails on silence, clipping or a wrong sample rate. A pass means it speaks, not that it sounds right.</li>
<li><b>Model card:</b> writes <code>MODEL_CARD.md</code> and <code>build.json</code>. The app then speaks three sentences with the finished voice and scores how close they are to your sample.</li>
</ol>
<p class="muted"><code>progress.json</code> is rewritten as each main stage starts and after every training pass; the page reads it every few seconds.</p>

<h2>4. What runs where</h2>
{components}
<ul>
<li><b>Web page and app:</b> the app keeps the voices, the consent rule and the waiting line. It listens on port 3920 on this computer only, unless you change <code>C2P_HOST</code>.</li>
<li><b>Whisper check</b> (faster-whisper <code>base.en</code>, on the CPU): writes down what a recording says and drops cloned sentences that don't say their words.</li>
<li><b>Speaker check</b> (SpeechBrain ECAPA, on the CPU): compares the finished voice with your sample for the match score.</li>
<li><b>Training engine</b> (piper-voice-builder): Piper's trainer and the LJSpeech base voice (846 MB), on the GPU or CPU you chose.</li>
<li><b>Cloning app:</b> only for "Clone from a short sample". Voicebox or VoiceStudio, installed separately and running on this computer. Not needed for your own recordings.</li>
<li><b>install.sh</b> (Linux) installs the app's packages, the LJSpeech base voice, Whisper and the speaker model, and asks which cloning app you run. It asks GPU or CPU, finds the card (NVIDIA, AMD, Intel or Apple silicon), checks the driver and installs the matching PyTorch build. It never installs drivers or a cloning app: it says what to run and stops. Tested on Intel Arc Pro B70, a Tesla T4 and CPU; AMD and Apple are written but not tested.</li>
</ul>
</body></html>"""


def render(name, svg_text, height):
    html = HERE / f"{name}.svg.html"
    html.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS} body{{padding:0;margin:0}} svg{{width:680px;margin:0}}</style></head><body>{svg_text}</body></html>', encoding="utf-8")
    out = HERE / f"{name}.png"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size=680,{height}", f"--screenshot={out}", html.as_uri()], check=True, capture_output=True, timeout=60)
    html.unlink()
    return out


if __name__ == "__main__":
    (HERE / "voice-to-piper-flow.html").write_text(PAGE, encoding="utf-8")
    for n, s, h in (("1-user-path", flow, 890), ("2-projects", projects, 510), ("3-training-engine", engine, 680), ("4-what-runs-where", components, 630)):
        print(render(n, s, h))
    sys.exit(0)
