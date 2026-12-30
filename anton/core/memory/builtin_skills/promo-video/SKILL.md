---
name: promo-video
description: 'Recall to make a promotional, product, launch or social video from a website
  URL, or to change one made before (a time-anchored edit, insert a clip, restyle, new
  aspect or language). Research the site, storyboard, film it in a headless browser, add
  generated images and clips, captions, music, voice-over and sound effects, check, and
  deliver MP4s; later change the sound alone.'
metadata:
  display_name: Promotional videos from a website
  provenance: builtin
---
From a URL to a promotional video: learn from the site, style it their way (the site's brand by default), storyboard, produce, check and deliver, with Python in one scratchpad (a headless browser, NumPy, Pillow, ffmpeg). The recipes are tested starting points: copy and adapt them.

## Rules

- Rights: film only a site the person owns or may promote; if unclear, ask once. Respect its terms: no others' accounts, nothing behind logins, paywalls or bot checks.
- Privacy: the brief, assets and footage stay in this project. Send nothing anywhere except what a shot needs to the person's configured models. Never type real personal data into a form: use made-up values (Ada Example, ada@example.com). Never submit anything that sends mail, pays or posts.
- Audio: you cannot hear. Report the measured loudness, ask them to listen, and never call the mix good or catchy. Never name an artist or a song in a music prompt.
- Models: `generate_image()`, `generate_video()`, `generate_music()`, `generate_sfx()` and `speak()` use the person's configured models, exist only when configured, and spend the turn's allowance. Never name or pick a model.
- Cells die at their time limit (900 s at most). One shot per cell, `estimated_execution_time_seconds` at most 450, sized for 3 to 5 frames a second in the cloud; never several shots plus an encode. Each generated clip or music track gets its own cell (estimate about 300).
- If a site blocks headless Chromium, use the shared browser's screenshots as stills, or tell the person.

## The flow

1. **Ask once, before anything else**, with one `ask_user` card ("Intake card"), unless they said "just do it" or already gave everything: then state your picks and go on.
2. **Set up** one named scratchpad for the job ("Recipe: setup"). Work in `promo/<site-name>/`; frame folders go in a temporary directory you delete at the end.
3. **Research the site into brief.json** ("Recipe: research"), look at the screenshots with `read_image`, then fill in `message` (the one thing the video says), `features` (3 to 5, in the site's words), `flows` (actions worth filming) and `tone`.
4. **Style** from their answer and the brief: brand colours, the brand font when Fontsource has it, a preset ("Style presets"). Sizes: 16:9 1920×1080, 9:16 1080×1920, 1:1 1080×1080.
5. **Storyboard first, in one message.** A table: scene, on screen, on-screen text, voice-over line, duration, source (filmed, generated image or clip, site asset), plus how many images or clips you will generate. Open with the hook; end on the name and call to action. Then produce, unless they asked to approve first. Feedback edits the plan, never restarts it. With a voice-over, then ask for the voice ("Voices").
6. **Produce.** Film each scene as its own clip, turn stills into clips, cut them into a silent base with timeline.json, render caption frames, make the sound ("Sound"), then compose.
7. **Check** a contact sheet with `read_image`: captions inside the frame and readable, nothing cut off, no blank or frozen scene, cards where planned. Measure loudness. Fix and re-render what is wrong.
8. **Deliver.** `create_artifact(type="mixed")`, primary the main MP4. Beside every MP4: its `-web.mp4`, a poster JPEG, the sound stems and a `.video.json` sidecar ("Recipe: sidecar"); plus the contact sheet. Keep `work/` (brief, edit list, captions, style, timeline) for later changes. Reply with what you made, where, the loudness, that they should listen, and what you assumed.

Variants (other aspects or languages) reuse the footage and images with another edit list and caption folder; never regenerate images for one.

## Intake card

One card of rows: each value is `row:choice`, the first of each row the default, so one click proceeds. Cowork draws rows; older clients a list. Put what the person said first in its row; leave out rows they decided. Language and ending come from the site later.

```json
{"question": "How should the Acme video be?",
 "options": [
  {"value": "length:30", "label": "30 s"}, {"value": "length:15", "label": "15 s"},
  {"value": "length:45", "label": "45 s"}, {"value": "length:60", "label": "60 s"},
  {"value": "look:brand", "label": "Acme's style"}, {"value": "look:clean", "label": "Clean"},
  {"value": "look:bold", "label": "Bold"}, {"value": "look:cinematic", "label": "Cinematic"},
  {"value": "look:retro", "label": "Retro"}, {"value": "look:minimal", "label": "Minimal"},
  {"value": "shape:16:9", "label": "16:9"}, {"value": "shape:9:16", "label": "9:16"}, {"value": "shape:1:1", "label": "1:1"},
  {"value": "sound:music", "label": "Music"}, {"value": "sound:voiceover", "label": "Voice-over"},
  {"value": "sound:sfx", "label": "Sound effects"},
  {"value": "music:generated", "label": "Generated"}, {"value": "music:simple", "label": "Simple tune"}],
 "select": "many", "allow_custom": true}
```

Keep the `music:` row only when `generate_music()` exists. Read picks by row (split at the first colon): an empty row takes its first option; `shape` and `sound` keep every pick (shapes become variants), other rows their first. Custom text is the rest (language, ending). If RUNTIME IDENTITY names MindsHub Air as the serving model, the question's second line is: "Tip: video quality depends a lot on the model; a stronger one than MindsHub Air gives a noticeably better result." Say nothing about other models. On cancel or timeout, end the turn.

## Voices

Once the storyboard stands, ask one card, `select: "one"`: 3 voices from `list_voices()` that fit the style and the script's language, the remembered one (`speak()`'s default) first, as `{"value": "voice:<id>", "label": "Rachel", "detail": "American · warm, confident"}` (exactly that prefix and `select: "one"`, or cowork shows a plain list without samples). Keep the picked id and name for the sidecar.

## Style presets

| Preset | Type | Captions | Cuts | Shot length | Music | Image style line |
|---|---|---|---|---|---|---|
| clean | Inter 700/400 | lower third on a box, fade up | 0.4 s crossfade | ~3.2 s | warm pad, 96 bpm, whooshes | clean modern product illustration, soft light, negative space |
| bold | Montserrat 800, uppercase | big centre, pop in | hard cuts | ~1.6 s | four-on-the-floor beat, 122 bpm, impacts and risers | bold high-contrast graphic style, saturated colours, punchy composition |
| cinematic | Playfair Display 700 | centre, slow fade | 0.9 s fades, 10% letterbox | ~4.5 s | low drone and swells, 72 bpm, riser into the end card | cinematic still, dramatic lighting, shallow depth of field, film grain |
| retro | Press Start 2P, uppercase | bottom, typewriter | hard cuts | ~2.4 s | chiptune (square lead, triangle bass), 140 bpm | 16-bit pixel art, limited palette, crisp pixels |
| minimal | Inter 600/400 | centre, fade | 0.6 s fades | ~3.5 s | soft plucks, 84 bpm, no effects | minimal, airy, monochrome with one accent colour |

Use the brand's colours unless asked otherwise; retro keeps its pixel font; text is #111 or #fff, whichever reads.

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

Fonts by language: Noto Sans JP/japanese, KR/korean, SC/chinese-simplified, TC/chinese-traditional, Arabic/arabic, Hebrew/hebrew, Devanagari/devanagari, Thai/thai, and Noto Sans/cyrillic; Latin languages use the style font (latin-ext for Polish, Czech, Turkish). Text filmed as boxes: copy the font into `~/.local/share/fonts`, `fc-cache -f`, film again. Call `progress()` in long loops.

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
    images: q('img').filter(vis).map(i => i.currentSrc).filter(s => s && !s.startsWith('data:')).slice(0, 20)};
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

Visit a nav page or two the same way when they hold the features, and download the logo and og:image into `work/assets`. Brand colours: background is `page_background` (else the heaviest colour), text the heaviest neutral that contrasts with it, accent the heaviest saturated colour that is not the background.

## Recipe: film

Install Playwright's fake clock before the page loads and step it 1/fps s per screenshot: timers, `requestAnimationFrame` and CSS animations advance one frame per shot, smooth however slow the machine.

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
    """zoom_in / zoom_out (Ken Burns) or pan_left / pan_right."""
    src = Image.open(image).convert("RGB")
    sw, sh = src.size; aspect = width / height
    cw, ch = (sh * aspect, sh) if sw / sh > aspect else (sw, sw / aspect)    # the largest crop of the frame's shape
    enc = subprocess.Popen([FF, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{width}x{height}", "-framerate", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "18",
                            "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    n = round(seconds * fps)
    for i in range(n):
        p = ease(i / max(1, n - 1))
        z = {"zoom_in": 1 + (zoom - 1) * p, "zoom_out": zoom - (zoom - 1) * p}.get(motion, zoom)
        w, h = cw / z, ch / z
        x = {"pan_left": (sw - w) * (1 - p), "pan_right": (sw - w) * p}.get(motion, (sw - w) / 2)
        enc.stdin.write(src.resize((width, height), Image.LANCZOS, box=(x, (sh - h) / 2, x + w, (sh + h) / 2)).tobytes())
    enc.stdin.close(); enc.wait()
    return Path(out)
```

Parallax: paste a cut-out PNG over the background, moving it more. Stickers: ask for the subject "on a plain solid white background", then `img.putalpha(ImageChops.difference(img, Image.new("RGB", img.size, "white")).convert("L").point(lambda v: 255 if v > 24 else 0))`. Cards: Pillow text (`ImageFont.truetype(str(font("Inter", 700)), size)`) and the logo on a brand gradient.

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

Save `cuts` as JSON in `work/` for later edits. Transitions are ffmpeg xfade names (fade, fadeblack, wipeleft, slideup, ...).

## Recipe: captions

Captions are a transparent PNG per frame, laid over the base. HTML gives the site's fonts, CSS effects and CJK: a page whose `window.draw(t)` shows time `t`, screenshotted per frame:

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

Animate per style in `draw` (fade up, pop, slow fade, `text.slice(0, n)` typewriter). Captions: about 6 words, 1.5 s or more, inside a 5% margin, larger for 9:16; wrap Chinese and Japanese by character. Pillow is faster for plain text.

## Sound

Make what the intake picked, as stems in `work/audio/`. On a missing helper, a refusal or a used-up allowance, say so once and use the synth; never retry a refusal. If `speak()` fails, tell the person the video has no voice-over and why, before delivering: never ship it silently without one.

- **Generated music:** one instrumental track as long as the video (90 s at most), `generate_music(prompt, duration, path=str(work / "audio" / "music.mp3"))`, prompted from the preset's music column and the brand's tone. "Simple tune" is the synth.
- **Voice-over:** one `speak()` per script line, its own file, 0.3 s into its scene. A line too long for its scene gets fewer words, not more speed (at most 1.15). Keep `lines` as `[{start, end, text, file}]`, `end` from `probe(file)["duration"]`.
- **Effects:** subtle: one soft whoosh (`generate_sfx("soft airy whoosh", 1)` or the synth's) reused at each cut, a click on filmed clicks, a closing hit on the end card.

`lay()` places clips on silence as one stem; `mix()` levels each stem, keeps the voice about 10 dB over the music, ducks the music under it and makes the soundtrack:

```python
def lay(clips, out, duration):                    # clips: [(start_s, file)]
    args, filt = [], []
    for i, (t, f) in enumerate(clips):
        args += ["-i", f]; filt.append(f"[{i}:a]aresample=44100,aformat=channel_layouts=stereo,adelay={int(t * 1000)}:all=1[a{i}]")
    ff(*args, "-filter_complex", ";".join(filt) + ";" + "".join(f"[a{i}]" for i in range(len(clips)))
       + f"amix=inputs={len(clips)}:normalize=0,apad,atrim=0:{duration}[o]", "-map", "[o]", out)

def mix(out, duration, stems, volume=None):       # stems and volume keyed like the sidecar: music, voiceover, sfx
    volume = {"music": 0.8, "voiceover": 1.0, "sfx": 0.5, **(volume or {})}; args, filt, names = [], [], list(stems)
    level = {"music": -26 if "voiceover" in stems else -16, "voiceover": -16, "sfx": -24}    # LUFS before volume
    for i, k in enumerate(names):
        args += ["-i", stems[k]]
        filt.append(f"[{i}:a]loudnorm=I={level[k]}:TP=-2,aresample=44100,aformat=channel_layouts=stereo,"
                    f"apad,atrim=0:{duration},volume={volume[k]}[{k}]")
    if "music" in stems and "voiceover" in stems:   # duck the music a further ~8 dB while the voice speaks
        filt.append("[voiceover]asplit[v0][key];[music][key]sidechaincompress=threshold=0.02:ratio=8:attack=10:release=350[m0]")
        names = [{"music": "m0", "voiceover": "v0"}.get(k, k) for k in names]
    filt.append("".join(f"[{k}]" for k in names) + f"amix=inputs={len(names)}:normalize=0,loudnorm=I=-14:TP=-2[a]")
    ff(*args, "-filter_complex", ";".join(filt), "-map", "[a]", "-ar", 44100, out)
```

The soundtrack is `mix(work / "audio" / "mix.wav", duration, {"music": ..., "voiceover": work / "audio" / "voice.wav", "sfx": ...})` with the stems the video has; compose with it.

The synth: write the bed and the cues into one buffer, level it, and save it as WAV.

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

Other beds: cinematic, a low saw drone with swells; soft, triangle plucks; chiptune, a square arpeggio over triangle bass. Fade out over the last 1.5 s. Whooshes and the impact alone make a synth `sfx` stem.

## Recipe: compose

One ffmpeg run per variant lays the captions over the base and adds the soundtrack, padded and cut to the video. Then a web copy and a poster.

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

out = compose(work / "base.mp4", work / "acme-16x9-en.mp4", tmp / "overlay-en", work / "audio" / "mix.wav")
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

Web video sits near -14 LUFS, true peak under -1 dBFS; a max volume below -50 dB is silence. Duration should match timeline.json.

## Recipe: sidecar

Write `<name>.video.json` beside every MP4. A preview reads it, and later turns use it to find scenes:

```python
def write_sidecar(mp4, scenes, sources, fps, width, height, aspect, style, languages, variants, audio=None):
    mp4 = Path(mp4)
    data = {"version": 1, "duration": scenes[-1]["end"], "fps": fps, "size": {"width": width, "height": height}, "aspect": aspect,
            "scenes": [{"id": s["id"], "start": s["start"], "end": s["end"], "label": s["label"], "source": src}
                       for s, src in zip(scenes, sources)],                 # source: filmed | asset | generated
            "style": style, "languages": languages,
            "variants": variants,       # [{"name": "16x9-en", "file": "acme-16x9-en.mp4", "aspect": "16:9", "language": "en"}]
            "poster": mp4.stem + ".poster.jpg"}
    if audio:                    # stem files from work/audio/ are copied beside the MP4 under bare names
        data["audio"] = audio = json.loads(json.dumps(audio, default=str))
        for track, t in audio.items():
            for item, tag in [(t, track)] + [(l, f"{track}-{i + 1}") for i, l in enumerate(t.get("lines", []))]:
                src = Path(item["file"]); src = src if src.exists() else mp4.parent / src   # a bare name: beside it
                name = f"{mp4.stem}.{tag}{src.suffix}"
                if src.resolve() != (mp4.parent / name).resolve():
                    shutil.copyfile(src, mp4.parent / name)
                item["file"] = name
    for a, b in zip(data["scenes"], data["scenes"][1:]):   # crossfades overlap: split them mid-transition
        if b["start"] < a["end"]:
            a["end"] = b["start"] = round((a["end"] + b["start"]) / 2, 3)
    mp4.with_name(mp4.stem + ".video.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
```

Keep scene ids across re-renders so marks and comments keep their scene; a new scene gets a new id. Omit `poster` without one. `audio` lists the video's tracks; pass each `file` as its stem's path and the stems land beside the MP4 under the bare names the preview plays:

```json
{"music": {"file": "work/audio/music.mp3", "source": "generated", "prompt": "...", "on": true, "volume": 0.8},
 "voiceover": {"file": "work/audio/voice.wav", "voice": {"id": "...", "name": "Rachel"}, "on": true, "volume": 1.0,
               "speed": 1.0, "lines": [{"start": 0.3, "end": 2.6, "text": "Meet Acme.", "file": "work/audio/line1.mp3"}]},
 "sfx": {"file": "work/audio/sfx.wav", "on": true, "volume": 0.5}}
```

That writes `acme.music.mp3`, `acme.voiceover.wav`, `acme.voiceover-1.mp3` and `acme.sfx.wav` beside `acme.mp4`. `source` is `generated` or `synth`.

## Changing a video later

Read the `.video.json`, timeline.json and saved edit list, captions and style first. A message names a file as `.anton/artifacts/<slug>/<file>`: open it at `Path(os.environ.get("ANTON_SCRATCHPAD_ARTIFACTS_ROOT", ".anton/artifacts")) / "<slug>/<file>"` (in the cloud, artifacts live outside the working folder).

- **Time anchor.** `{"kind": "time", "start": 12.4, "end": 15.0}` (`end` optional, maybe with `scenes`), or "At 0:12–0:15 (scene: Features)". It covers every scene it overlaps. Change only their cuts, captions and sound cues, keeping each one's length (`end = start + old_length * speed`) so other scenes keep their time; re-render and rewrite the sidecar with the same ids. No anchor: the whole video.
- **"Use this clip for 0:12–0:15"** splits the cuts there and trims the clip to fit. **"Insert this clip at 0:12"** splits the scene playing then; everything after (captions, sound cues) moves later by its length: say what moved.
- **Conform before cutting in.** A generated clip is 24 fps 720p: `ff("-i", src, "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={fps},setsar=1", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-an", out)`.

**Sound alone** (an anchor with `track` `music`, `voice` or `sfx`, the whole track without `end`; or "Apply"): change only that stem (in the range, if any), `mix()` the sidecar's stems that are `on` at their `volume`, and copy the picture: `ff("-i", mp4, "-i", mix_wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", new_mp4)`. Then redo the `-web.mp4`, replace the MP4 (the artifact's new version) and rewrite the sidecar with `write_sidecar()`, passing the changed stem's new path, so the stems beside the MP4 match it.

- Re-speak a line: `speak()` it with the same voice and `lay()` the voice stem again; a new voice re-speaks every line. A new music track: `generate_music()` with the old prompt and the mood asked for. Volume or on/off: the sidecar only, then remix.
## Generated images and clips

- Plan the count in the storyboard (cards, backgrounds, what the site can't show, stickers, the thumbnail), generate once, reuse across variants. Text goes in captions.
- One style line, word for word in every prompt: the preset's plus the brand colours and tone. Ask for the target shape (`size="1536x1024"` for 16:9, `"1024x1536"` for 9:16) and save into the work folder (`path=str(work / "img" / "title-bg.png")`).
- Clips: `generate_video(prompt, seconds=6, ratio="16:9", reference_images=[...], path=str(work / "gen" / "hero.mp4"))`; left out, the provider's defaults apply (10 s, 16:9, 720p). They cost by the second: only for shots filming or stills can't make, few and short, told first. Tag references in the prompt as @Image1, @Video1, @Audio1. Continue one with `mode="continue", previous_video=...` and concat the parts. References go as given: conform videos first to 24 fps at the clip's size, each ≥4 s, ≤30 s in all; mp4 and png/jpg/webp only.
- If a helper is missing or refuses, or the allowance runs out, say so in one line and fall back to drawn cards, gradients, footage and site assets.
