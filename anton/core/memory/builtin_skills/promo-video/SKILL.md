---
name: promo-video
description: 'Recall to make a promotional, product, launch or social video from a website
  URL, or to change one made before (a time-anchored edit, insert a clip, restyle, new
  aspect or language). Research the site, storyboard, film it in a headless browser, add
  generated images and clips, captions and music, check, and deliver MP4s.'
metadata:
  display_name: Promotional videos from a website
  provenance: builtin
---
Someone gives you a URL and asks for a promotional video. Get what you need from the site itself, style the video the way they want (the site's brand by default), show a storyboard, then produce, check and deliver. No video editor: Python in one scratchpad, a headless browser, NumPy, Pillow and ffmpeg. The recipes below are tested starting points: copy them into cells and adapt them to the video.

## Rules

- Rights: film only a site the person owns or may promote. If that is unclear (a competitor, a site they only use), ask once. Respect the site's terms: don't sign in to accounts that aren't theirs, don't scrape behind logins, don't get past paywalls or bot checks.
- Privacy: the brief, assets, screenshots and footage stay in this project. Send nothing anywhere except to the image or video model the person configured, and only what a shot needs. Never type real personal data into a form: use made-up values (Ada Example, ada@example.com). Never submit anything that sends mail, pays or posts.
- Audio: you cannot hear. Report the measured loudness and ask the person to listen. Never call the music or mix good, catchy or balanced. If they want a voice-over or licensed music and nothing here can make it, say so and leave a clean bed they can replace.
- Models: `generate_image()` and `generate_video()` use the person's configured models. Never name or pick a model yourself.
- Cells: a cell is killed at its time limit (900 s at most). Film one shot per cell, with `estimated_execution_time_seconds` at most 450, sized for 3 to 5 frames a second in the cloud (Chromium runs about 3× slower there). Never put several shots plus an encode in one cell. Run each generated clip in its own cell (estimate about 300).
- If a site blocks headless Chromium, use the shared browser's screenshots as stills, or tell the person.

## The flow

1. **Set up** one named scratchpad for the whole job ("Recipe: setup"). Work in `promo/<site-name>/` under the project, and put frame folders in a temporary directory you delete at the end.
2. **Research the site into brief.json** ("Recipe: research"). Read it, look at the screenshots with `read_image`, then fill in what only you can judge: `message` (the one thing the video says), `features` (3 to 5, in the site's words), `flows` (the actions worth filming) and `tone`.
3. **Style.** Follow what they asked for: a look, length, platform, music mood. Whatever they leave open, take from the brief: brand colours, the brand font when Fontsource has it, 30 s, and the aspect from the platform (YouTube 16:9 1920×1080; TikTok, Reels and Shorts 9:16 1080×1920; LinkedIn 1:1 1080×1080; Instagram feed 4:5 1080×1350). Start from a preset ("Style presets"). Ask at most one or two short questions, and only when the answer changes the whole video. Otherwise pick, and say what you picked.
4. **Storyboard first, in one message.** Show a table with scene, what is on screen, on-screen text, duration and source (filmed, generated image, generated clip, site asset). Add the style, length, aspects, music, and how many images or clips you will generate. Open with the hook and end on the name and the site's own call to action. Then produce, unless they asked to approve the plan first. Later feedback edits the plan; it never restarts it.
5. **Produce.** Film each scene as its own clip, turn stills into clips, cut them into a silent base with timeline.json, render caption frames, write the soundtrack, then compose.
6. **Check.** Look at a contact sheet of the result with `read_image`. Captions must be inside the frame and readable, with nothing cut off, no blank or frozen scene, and cards where the storyboard put them. Measure loudness. Fix and re-render what is wrong.
7. **Deliver.** Register an artifact with `create_artifact(type="mixed")`, primary the main MP4. In its folder put each variant's MP4 and its `-web.mp4`, a poster JPEG and a `.video.json` sidecar beside every MP4 ("Recipe: sidecar"), and the contact sheet. Keep `work/` (brief, edit list as JSON, captions, style, timeline) so later changes don't start over. In the reply: what you made (length, aspects, languages, style), where it is, the loudness numbers and that they should listen, and what you assumed.

Variants (other aspects or languages) reuse the footage and images with another edit list and caption folder; never regenerate images for one.

## Style presets

| Preset | Type | Captions | Cuts | Shot length | Music | Image style line |
|---|---|---|---|---|---|---|
| clean | Inter 700/400 | lower third on a box, fade up | 0.4 s crossfade | ~3.2 s | warm pad, 96 bpm, whooshes | clean modern product illustration, soft lighting, generous negative space |
| bold | Montserrat 800, uppercase | big centre, pop in | hard cuts | ~1.6 s | four-on-the-floor beat, 122 bpm, impacts and risers | bold high-contrast graphic style, saturated colours, punchy composition |
| cinematic | Playfair Display 700 | centre, slow fade | 0.9 s fades, 10% letterbox | ~4.5 s | low drone and swells, 72 bpm, riser into the end card | cinematic still, dramatic lighting, shallow depth of field, film grain |
| retro | Press Start 2P, uppercase | bottom, typewriter with blips | hard cuts | ~2.4 s | chiptune (square lead, triangle bass), 140 bpm | 16-bit pixel art, limited palette, crisp pixels |
| minimal | Inter 600/400 | centre, fade | 0.6 s fades | ~3.5 s | soft plucks, 84 bpm, no effects | minimal, airy, monochrome with one accent colour |

Take the brand's background, text and accent colours unless the person asks otherwise. The retro preset keeps its pixel font. Text sits on whichever of #111 or #fff reads on the background.

## Recipe: setup

The first cell passes `packages=["numpy", "pillow", "playwright", "imageio-ffmpeg"]`. Then:

```python
import json, math, re, shutil, subprocess, sys, tempfile, urllib.request
from pathlib import Path

def ffmpeg_exe():
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    import imageio_ffmpeg                       # a static ffmpeg build, no ffprobe needed
    return imageio_ffmpeg.get_ffmpeg_exe()

FF = ffmpeg_exe()

def ff(*args, timeout=None):
    p = subprocess.run([FF, "-hide_banner", "-y", *map(str, args)], capture_output=True, text=True, timeout=timeout)
    if p.returncode:
        raise RuntimeError(p.stderr[-1500:])
    return p.stderr

def probe(path):                                # duration, size, fps, audio: from `ffmpeg -i`
    err = subprocess.run([FF, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err); v = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", err)
    fps = re.search(r"([\d.]+) fps", err)
    return {"duration": int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3]) if d else None,
            "size": (int(v[1]), int(v[2])) if v else None, "fps": float(fps[1]) if fps else None,
            "audio": "Audio:" in err}

# A headless Chromium for Playwright (about 100 MB, once per machine).
subprocess.run([sys.executable, "-m", "playwright", "install", "chromium-headless-shell"], check=True)

def font(family="Inter", weight=400, subset="latin"):
    """One weight of an open-licence font from Fontsource, cached. CJK subsets are about 2 MB."""
    fid = re.sub(r"[^a-z0-9]+", "-", family.lower()).strip("-")
    path = Path(tempfile.gettempdir()) / "fonts" / f"{fid}-{subset}-{weight}.ttf"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://cdn.jsdelivr.net/fontsource/fonts/{fid}@latest/{subset}-{weight}-normal.ttf"
        path.write_bytes(urllib.request.urlopen(url, timeout=30).read())
    return path
```

Fonts by language (family/subset): ja Noto Sans JP/japanese, ko Noto Sans KR/korean, zh Noto Sans SC/chinese-simplified, zh-TW Noto Sans TC/chinese-traditional, ar Noto Sans Arabic/arabic, he Noto Sans Hebrew/hebrew, hi Noto Sans Devanagari/devanagari, th Noto Sans Thai/thai, ru Noto Sans/cyrillic; Latin languages use the style font (latin-ext for Polish, Czech, Turkish). If a site's text films as boxes, copy the font into `~/.local/share/fonts`, run `fc-cache -f` and film again. Call `progress()` in long loops.

## Recipe: research

```python
from playwright.sync_api import sync_playwright

EXTRACT = r"""() => {
  const q = s => [...document.querySelectorAll(s)], t = e => (e.innerText || '').replace(/\s+/g, ' ').trim();
  const vis = e => { const r = e.getBoundingClientRect(), s = getComputedStyle(e);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && +s.opacity > 0.05; };
  const meta = n => (document.querySelector(`meta[name="${n}"],meta[property="${n}"]`) || {}).content || '';
  const colors = {}, add = (c, w) => { if (c && !/rgba\(.*, 0\)|transparent/.test(c)) colors[c] = (colors[c] || 0) + w; };
  for (const e of q('body *').filter(vis).slice(0, 2500)) { const s = getComputedStyle(e), r = e.getBoundingClientRect();
    add(s.backgroundColor, Math.min(r.width * r.height, 4e5)); if (e.children.length === 0 && t(e)) add(s.color, 2e4); }
  const fonts = []; document.fonts.forEach(f => { if (f.status === 'loaded') fonts.push(f.family.replace(/["']/g, '')); });
  return {url: location.href, title: document.title, lang: document.documentElement.lang,
    description: meta('description') || meta('og:description'), site_name: meta('og:site_name'), og_image: meta('og:image'),
    theme_color: meta('theme-color'),
    page_background: [document.body, document.documentElement].map(e => getComputedStyle(e).backgroundColor)
      .find(c => !/rgba\(0, 0, 0, 0\)|transparent/.test(c)) || '',
    headings: q('h1,h2,h3').filter(vis).map(e => [e.tagName, t(e).slice(0, 140)]).slice(0, 40),
    nav: q('header a,nav a').filter(vis).map(a => [t(a).slice(0, 40), a.href]).filter(a => a[0]).slice(0, 30),
    ctas: q('a,button').filter(vis).filter(e => !/rgba\(0, 0, 0, 0\)|transparent/.test(getComputedStyle(e).backgroundColor))
      .map(t).filter(Boolean).slice(0, 12),
    copy: q('p').filter(vis).map(t).filter(x => x.length > 40).slice(0, 25),
    colors: Object.entries(colors).sort((a, b) => b[1] - a[1]).slice(0, 30),
    fonts: {headings: getComputedStyle(document.querySelector('h1,h2') || document.body).fontFamily,
            body: getComputedStyle(document.body).fontFamily, loaded: [...new Set(fonts)]},
    logo: (q('header img,nav img,img[alt*="logo" i],img[src*="logo" i]').map(i => i.currentSrc)[0]) || '',
    favicon: (q('link[rel~="icon"]').map(l => l.href)[0]) || '',
    images: q('img').filter(vis).map(i => i.currentSrc).filter(s => s && !s.startsWith('data:')).slice(0, 20),
    languages: q('link[rel="alternate"][hreflang]').map(l => l.hreflang)};
}"""

def research(url, work):
    work = Path(work); (work / "screens").mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--hide-scrollbars", "--force-color-profile=srgb"])
        for tag, vw, vh in (("desktop", 1440, 900), ("mobile", 390, 844)):
            page = browser.new_page(viewport={"width": vw, "height": vh}, is_mobile=vw < 700, device_scale_factor=1)
            page.goto(url, wait_until="load", timeout=60_000)
            try: page.wait_for_load_state("networkidle", timeout=8_000)
            except Exception: pass                  # pages that poll never go idle
            page.screenshot(path=str(work / "screens" / f"home-{tag}.png"), full_page=True)
            if tag == "desktop":
                brief = page.evaluate(EXTRACT)
            page.close()
        browser.close()
    brief.update(message="", features=[], flows=[], tone="")   # yours to fill in
    (work / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False))
    return brief
```

Visit a nav page or two the same way when they hold the features, and download the logo, favicon and og:image into `work/assets`. Brand colours: background is `page_background` (else the heaviest colour), text the heaviest neutral that contrasts with it, accent the heaviest saturated colour that is not the background.

## Recipe: film

Install Playwright's fake clock before the page loads, then step it 1/fps s per screenshot. Timers, `requestAnimationFrame` and CSS animations then advance exactly one frame each shot, so motion is smooth however slow the machine.

```python
STEP_ANIMATIONS = "dt => { for (const a of document.getAnimations()) { try { a.pause(); a.currentTime = (a.currentTime || 0) + dt; } catch (e) {} } }"

def ease(x):                                    # smoothstep, 0..1 -> 0..1
    x = min(1, max(0, x)); return x * x * (3 - 2 * x)

def film(url, out, seconds, act=None, width=1280, height=720, fps=30, mobile=False):
    """Film `url` into an H.264 clip. act(page, t) scrolls, hovers, types or clicks at shot time t."""
    enc = subprocess.Popen([FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", str(fps),
                            "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(fps), str(out)],
                           stdin=subprocess.PIPE)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--hide-scrollbars", "--force-color-profile=srgb", "--mute-audio"])
        page = browser.new_page(viewport={"width": width, "height": height}, is_mobile=mobile, has_touch=mobile)
        page.clock.install()
        page.goto(url, wait_until="load", timeout=60_000)
        elapsed = 0
        for i in range(round(seconds * fps)):
            if act:
                act(page, i / fps)
            enc.stdin.write(page.screenshot(type="png"))
            target = round((i + 1) * 1000 / fps)
            page.clock.run_for(target - elapsed)
            page.evaluate(STEP_ANIMATIONS, target - elapsed)
            elapsed = target
        browser.close()
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("ffmpeg failed")
    return Path(out)

def scroll(y0, y1, start, length):              # an act: eased scroll between two positions
    return lambda page, t: page.evaluate("y => window.scrollTo(0, y)", y0 + (y1 - y0) * ease((t - start) / length))

film("https://example.com", work / "hero.mp4", 4, act=scroll(0, 900, 0.3, 3.5))
```

One-off actions: `if t >= 0.8 and "hover" not in done: done.add("hover"); page.hover("text=Start free")`. Film a viewport near the output aspect (a 9:16 ad: the mobile layout, 390×844, `mobile=True`).

## Recipe: stills

A still (a generated image, a screenshot, a logo) becomes a clip with motion. Frames are drawn with Pillow at sub-pixel precision and piped to ffmpeg.

```python
from PIL import Image

def still_clip(image, out, seconds, width, height, motion="zoom_in", zoom=1.12, fps=30):
    """zoom_in / zoom_out (Ken Burns), pan_left / pan_right, or slide_up (slides in, then holds)."""
    src = Image.open(image).convert("RGB")
    sw, sh = src.size; aspect = width / height
    cw, ch = (sh * aspect, sh) if sw / sh > aspect else (sw, sw / aspect)    # the largest crop of the frame's shape
    enc = subprocess.Popen([FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{width}x{height}", "-framerate", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "18",
                            "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    n = round(seconds * fps)
    for i in range(n):
        p = ease(i / max(1, n - 1))
        if motion == "slide_up":
            frame = Image.new("RGB", (width, height)); fitted = src.resize((width, height))
            frame.paste(fitted, (0, round(height * (1 - ease(min(1, i / (0.6 * fps)))))))
        else:
            z = {"zoom_in": 1 + (zoom - 1) * p, "zoom_out": zoom - (zoom - 1) * p}.get(motion, zoom)
            w, h = cw / z, ch / z
            x = {"pan_left": (sw - w) * (1 - p), "pan_right": (sw - w) * p}.get(motion, (sw - w) / 2)
            frame = src.resize((width, height), Image.LANCZOS, box=(x, (sh - h) / 2, x + w, (sh + h) / 2))
        enc.stdin.write(frame.tobytes())
    enc.stdin.close(); enc.wait()
    return Path(out)
```

For parallax, paste a cut-out PNG (RGBA) over the background each frame, moving it more than the background. For a sticker, ask the image model for the subject "on a plain solid white background", then turn near-white pixels transparent: `alpha = ImageOps.invert(ImageOps.grayscale(ImageChops.difference(img, Image.new("RGB", img.size, "white")).point(lambda v: 255 if v > 24 else 0)))`, then invert that back into the alpha channel. Title and end cards: Pillow on a brand-colour gradient (fill one column, then resize it), with the logo and `ImageFont.truetype(str(font("Inter", 700)), size)`.

## Recipe: edit list

An edit list is clips with in and out points, speed and transitions. It becomes one ffmpeg command, plus timeline.json saying when each scene starts.

```python
def render_edit(cuts, out, width, height, fps=30, transition="fade", fade=0.4):
    """cuts: [{"clip", "start", "end", "speed"?, "label"}]. Returns the scenes; writes timeline.json beside out."""
    inputs, chains, scenes, t = [], [], [], 0.0
    for i, c in enumerate(cuts):
        speed = c.get("speed", 1)
        length = math.floor((c["end"] - c["start"]) / speed * fps + 1e-6) / fps   # whole frames
        inputs += ["-i", c["clip"]]
        chains.append(f"[{i}:v]trim=start={c['start']}:end={c['end']},setpts=(PTS-STARTPTS)/{speed},"
                      f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},"
                      f"fps={fps},setsar=1,format=yuv420p,trim=end_frame={round(length * fps)},setpts=PTS-STARTPTS,"
                      f"settb=AVTB[v{i}]")
        d = 0 if i == 0 or transition == "cut" else math.floor(min(fade, length / 3, scenes[-1]["length"] / 3) * fps + 1e-6) / fps
        start = round(t - d, 4)
        scenes.append({"id": f"s{i + 1}", "label": c["label"], "start": start, "end": round(start + length, 4), "length": length})
        if i:
            prev = "v0" if i == 1 else f"j{i - 1}"
            chains.append(f"[{prev}][v{i}]" + (f"xfade=transition={transition}:duration={d}:offset={start}" if d
                                              else "concat=n=2:v=1:a=0") + f"[j{i}]")
        t = start + length
    ff(*inputs, "-filter_complex", ";".join(chains), "-map", f"[j{len(cuts) - 1}]" if len(cuts) > 1 else "[v0]",
       "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-r", fps, out)
    Path(out).with_name("timeline.json").write_text(json.dumps(
        {"fps": fps, "width": width, "height": height, "duration": scenes[-1]["end"], "scenes": scenes}, indent=2))
    return scenes
```

Save `cuts` as JSON in `work/`: later edits change it and re-render. Transitions are ffmpeg's xfade names (fade, fadeblack, wipeleft, slideup, circleopen, ...).

## Recipe: captions

Captions are a transparent PNG per frame, laid over the base when composing. The HTML way uses the site's own fonts and CSS effects, and CJK text works with the right font. Write a page whose `window.draw(t)` shows time `t`, then screenshot it per frame with a transparent background:

```python
import base64

def html_overlay(html, out_dir, seconds, width, height, fps=30):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": height})
        page.set_content(html); page.evaluate("document.fonts.ready.then(() => true)")
        for i in range(round(seconds * fps)):
            page.evaluate("t => window.draw(t)", i / fps)
            page.screenshot(path=str(out_dir / f"frame_{i:05d}.png"), omit_background=True)
        browser.close()

face = base64.b64encode(font("Inter", 700).read_bytes()).decode()
caps = [{"text": "Plan your week", "start": 0.3, "end": 2.3}, {"text": "Start free", "start": 7.2, "end": 9.5}]
html = f"""<style>@font-face {{font-family: Brand; src: url(data:font/ttf;base64,{face});}}
html, body {{margin: 0; background: transparent;}}
#c {{position: absolute; left: 6%; bottom: 10%; padding: .3em .6em; font: 700 64px Brand; color: #fff;
     background: rgba(17, 17, 17, .72); border-radius: 12px; opacity: 0;}}</style><div id="c"></div>
<script>const caps = {json.dumps(caps)}; const c = document.getElementById('c');
window.draw = t => {{ const k = caps.find(x => t >= x.start && t < x.end);
  if (!k) {{ c.style.opacity = 0; return; }}
  const a = Math.min(1, (t - k.start) / .35, (k.end - t) / .35); c.textContent = k.text;
  c.style.opacity = a; c.style.transform = `translateY(${{(1 - a) * 24}}px)`; }};</script>"""
html_overlay(html, tmp / "overlay-en", 10, 1920, 1080)
```

Animate per style in `draw`: fade up, scale pop, slow fade, or `text.slice(0, n)` typewriter. Captions: about 6 words, at least 1.5 s, inside a 5% safe margin, larger for 9:16. Plain text is faster with Pillow (`ImageDraw` on a transparent RGBA frame; reuse one empty PNG for frames with no caption). Wrap Chinese and Japanese by character.

## Recipe: sound

A small NumPy synth. Write the bed and the cues into one buffer, level it, and save it as WAV.

```python
import numpy as np, wave

SR = 44100
def tone(f, dur, wave_="sine", vol=0.2, attack=0.01, release=0.1, f_end=None):
    t = np.arange(int(dur * SR)) / SR
    f = f * (f_end / f) ** (t / dur) if f_end else np.full_like(t, f)
    ph = np.cumsum(f) / SR
    sig = {"sine": np.sin(2 * np.pi * ph), "saw": 2 * (ph % 1) - 1, "square": np.sign(np.sin(2 * np.pi * ph)),
           "triangle": 4 * np.abs(ph % 1 - .5) - 1}[wave_]
    env = np.minimum(1, np.minimum(t / max(attack, 1e-4), (dur - t) / max(release, 1e-4)))
    return vol * sig * np.clip(env, 0, 1)

def noise(dur, vol=0.2, decay=8.0):
    t = np.arange(int(dur * SR)) / SR
    return vol * np.random.default_rng(1).uniform(-1, 1, t.size) * np.exp(-decay * t)

def lowpass(sig, cutoff):                         # gentle FFT low-pass, no SciPy
    spec = np.fft.rfft(sig); fr = np.fft.rfftfreq(sig.size, 1 / SR)
    return np.fft.irfft(spec / np.sqrt(1 + (fr / cutoff) ** 4), sig.size)

def put(buf, at, sig):
    i = max(0, int(at * SR)); buf[i:i + sig.size] += sig[: max(0, buf.size - i)]

def hz(semitones_from_a4): return 440 * 2 ** (semitones_from_a4 / 12)

def bed(duration, bpm=96, kind="pad", key=-9):    # key: semitones from A4 (-9 = C4)
    buf = np.zeros(int(duration * SR)); beat = 60 / bpm; bar = 4 * beat
    prog = [(0, (0, 4, 7)), (7, (0, 4, 7)), (9, (0, 3, 7)), (5, (0, 4, 7))]     # I-V-vi-IV
    for b in range(int(duration / bar) + 1):
        root, chord = prog[b % 4]
        for st in chord:                         # detuned saw pad, low-passed
            for det in (-0.004, 0.004):
                put(buf, b * bar, lowpass(tone(hz(key + root + st) * (1 + det), bar, "saw", .035, .4, .6), 1800))
        if kind in ("beat", "chiptune"):
            for k in range(4):
                put(buf, b * bar + k * beat, tone(150, .25, "sine", .5, .002, .2, f_end=45))      # kick
                put(buf, b * bar + (k + .5) * beat, lowpass(noise(.05, .12, 60), 9000))            # hat
    return buf

def whoosh(dur=0.6): return lowpass(noise(dur, .25, 1.5), 2500) * np.sin(np.linspace(0, np.pi, int(dur * SR)))
def riser(dur=2.0): return tone(200, dur, "saw", .08, dur, .05, f_end=1200)
def impact():
    s = tone(80, 1.2, "sine", .6, .002, 1.0, f_end=35); n = noise(.4, .3, 12); s[:n.size] += n; return s
def blip(): return tone(1200, .03, "square", .05, .001, .02)

def write_wav(path, buf, level_db=-16.0):
    buf = buf / (np.sqrt(np.mean(buf ** 2)) + 1e-9) * 10 ** (level_db / 20)    # RMS level
    buf = np.tanh(buf / .89) * .89                                              # soft limit near -1 dBFS
    pcm = (np.repeat(buf[:, None], 2, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())

music = bed(scenes[-1]["end"], bpm=96)
for s in scenes[1:]:
    put(music, max(0, s["start"] - .3), whoosh())
put(music, scenes[-1]["start"] - 2, riser()); put(music, scenes[-1]["start"], impact())
write_wav(work / "music.wav", music)
```

Other beds from the same parts: cinematic, a low saw drone with long attacks and swells; soft, triangle plucks; chiptune, a square arpeggio over a triangle bass. Typing blips: `put(music, t + i * .06, blip())` per typed character. Fade the bed out over the last 1.5 s.

## Recipe: compose

One ffmpeg run per variant lays the caption frames over the base and adds the soundtrack, padded with silence and cut at the video's end. A smaller web copy and a poster frame follow.

```python
def compose(base, out, overlay_dir=None, audio=None, fps=30):
    args, filt, n = ["-i", base], [], 1
    if overlay_dir:
        args += ["-framerate", fps, "-i", Path(overlay_dir) / "frame_%05d.png"]
        filt.append("[0:v][1:v]overlay=0:0:eof_action=pass,format=yuv420p[v]"); n = 2
    if audio:
        args += ["-i", audio]; filt.append(f"[{n}:a]apad[a]")
    ff(*args, *(["-filter_complex", ";".join(filt)] if filt else []), "-map", "[v]" if overlay_dir else "0:v",
       *(["-map", "[a]", "-c:a", "aac", "-b:a", "192k", "-shortest"] if audio else ["-an"]),
       "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-r", fps, "-movflags", "+faststart", out)
    out = Path(out)
    web = out.with_name(out.stem + "-web.mp4")
    ff("-i", out, "-vf", "scale='if(gte(iw,ih),min(1280,iw),-2)':'if(gte(iw,ih),-2,min(1280,ih))'",
       "-c:v", "libx264", "-preset", "slow", "-crf", "27", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", web)
    poster = out.with_name(out.stem + ".poster.jpg")    # a frame a third of the way in, past any fade from black
    ff("-ss", probe(out)["duration"] / 3, "-i", out, "-frames:v", "1", "-vf", "format=yuvj420p", "-q:v", "3", poster)
    return {"master": out, "web": web, "poster": poster}

out = compose(work / "base.mp4", work / "acme-16x9-en.mp4", tmp / "overlay-en", work / "music.wav")
```

Letterbox (cinematic): add `drawbox=y=0:h=ih*0.1:color=black:t=fill,drawbox=y=ih*0.9:h=ih*0.1:color=black:t=fill` after the overlay.

## Recipe: check

```python
def contact_sheet(video, out, count=12, cols=4, thumb=320):
    dur = probe(video)["duration"]; thumbs = []
    with tempfile.TemporaryDirectory() as d:
        for i in range(count):
            t = dur * (i + .5) / count; f = Path(d) / f"{i}.png"
            ff("-ss", f"{t:.2f}", "-i", video, "-frames:v", "1", "-vf", f"scale={thumb}:-2", f)
            thumbs.append((t, Image.open(f).convert("RGB")))
    th = thumbs[0][1].height; sheet = Image.new("RGB", (cols * thumb, -(-count // cols) * (th + 18)), (24, 24, 24))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(sheet)
    for i, (t, im) in enumerate(thumbs):
        x, y = i % cols * thumb, i // cols * (th + 18)
        sheet.paste(im, (x, y + 18)); draw.text((x + 4, y + 3), f"{t:5.1f}s", fill=(230, 230, 230))
    sheet.save(out); return out

def loudness(video):
    err = ff("-i", video, "-vn", "-af", "ebur128=peak=true,volumedetect", "-f", "null", "-")
    grab = lambda pat: (re.findall(pat, err) or [None])[-1]
    return {"integrated_lufs": grab(r"I:\s+(-?[\d.]+) LUFS"), "true_peak_dbfs": grab(r"Peak:\s+(-?[\d.]+) dBFS"),
            "max_volume_db": grab(r"max_volume: (-?[\d.]+) dB")}
```

Web video usually sits near -14 LUFS with true peak under -1 dBFS. Silence shows a max volume below -50 dB. Check that the duration matches timeline.json and the size matches the aspect.

## Recipe: sidecar

Write `<name>.video.json` beside every MP4. A preview reads it, and later turns use it to find scenes:

```python
def write_sidecar(mp4, scenes, sources, fps, width, height, aspect, style, languages, variants):
    mp4 = Path(mp4)
    data = {"version": 1, "duration": scenes[-1]["end"], "fps": fps, "size": [width, height], "aspect": aspect,
            "scenes": [{"id": s["id"], "start": s["start"], "end": s["end"], "label": s["label"], "source": src}
                       for s, src in zip(scenes, sources)],                 # source: filmed | asset | generated
            "style": style, "languages": languages,
            "variants": variants,       # [{"name": "16x9-en", "file": "acme-16x9-en.mp4", "aspect": "16:9", "language": "en"}]
            "poster": mp4.stem + ".poster.jpg"}
    for a, b in zip(data["scenes"], data["scenes"][1:]):   # crossfades overlap: split them mid-transition
        if b["start"] < a["end"]:
            a["end"] = b["start"] = round((a["end"] + b["start"]) / 2, 3)
    mp4.with_name(mp4.stem + ".video.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
```

Scene ids (s1, s2, ...) must stay the same across re-renders, so a preview's marks and comments keep their scene. A new scene gets a new id. `poster` is optional: omit it when there is no poster file.

## Changing a video later

Read the video's `.video.json`, timeline.json and the saved edit list, captions and style first.

- **Time anchor.** A request can carry one, `{"kind": "time", "start": 12.4, "end": 15.0}` (`end` optional), maybe with the `scenes` it covers, or it can start "At 0:12–0:15 (scene: Features)". It applies only there. A range covers every scene it overlaps (`s.start < end and s.end > start`); a single time covers the scene playing then. Change only those scenes' cuts, captions and music cues. Keep each changed scene's length on screen (the new cut's `end = start + old_length * speed`), so every other scene keeps its time. Re-render, then rewrite the sidecar with the same ids.
- **No anchor** means the whole video: change the style or edit list and re-render from the saved footage.
- **"Use this clip for 0:12–0:15"** replaces that range. Split the cuts around it at those times and trim the new clip to 3 s; nothing else moves.
- **Finding the clip:** a message names it as `.anton/artifacts/<slug>/<file>`; open it at `Path(os.environ.get("ANTON_SCRATCHPAD_ARTIFACTS_ROOT", ".anton/artifacts")) / "<slug>/<file>"` (in the cloud, artifacts live outside the working folder).
- **"Insert this clip at 0:12"** splits the scene playing at 0:12 around the clip. Everything after moves later by the clip's length: shift those captions and music cues too, and say what moved.
- **Conform before cutting in.** A generated clip is 24 fps 720p, so first run `ff("-i", src, "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},setsar=1", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-an", out)`.

## Generated images and clips

`generate_image()` uses the person's image model and shares the turn's image allowance. `generate_video()` uses their video model and the turn's video allowance (clips and seconds). Each exists only when configured.

- Plan the count in the storyboard: which shots need an image (title and end cards, backgrounds, things the site can't show, stickers, the thumbnail, fill behind a 9:16 crop), and which, if any, need a clip. Generate those once and reuse them across variants and languages. Text goes in captions.
- Use one style line for everything: the preset's image style line plus the brand colours and tone, word for word in every prompt, so the shots match. Ask for the target shape (`size="1536x1024"` for 16:9, `"1024x1536"` for 9:16) and save into the work folder (`path=str(work / "img" / "title-bg.png")`).
- Clips: `generate_video(prompt, seconds=6, ratio="16:9", reference_images=[...], path=str(work / "gen" / "hero.mp4"))`. Length, ratio and moderation left out take the person's video settings. They are for shots no filming or still can make. They cost by the second: plan few and short, and tell the person first. Tag references in the prompt as @Image1, @Video1, @Audio1. Continue a clip with `mode="continue", previous_video=...`, then join the parts with ffmpeg's concat. References are sent as given: conform videos first (recipe below) to 24 fps at the clip's size, each ≥4 s and ≤30 s in all; mp4 and png/jpg/webp only.
- If either helper is missing, says no model is set, or the allowance runs out, say so in one line and fall back to drawn cards, gradients, filmed footage and site assets. Don't retry past a refusal.
