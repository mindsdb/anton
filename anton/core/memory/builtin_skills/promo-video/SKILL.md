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
Someone gives you a URL and asks for a promotional video. Get what you need from the site itself, style the video the way they want (the site's brand by default), show a storyboard, then produce, check and deliver. No video editor: Python in one scratchpad, a headless browser, ffmpeg, and the helpers in `anton.core.video`:

```python
from anton.core import video as vt
```

## Before you start

- Rights: film only a site the person owns or may promote. If that is unclear (a competitor, a site they only use), ask once. Respect a site's terms: no signing in to accounts that aren't theirs, no scraping behind logins, no getting past paywalls or bot checks.
- Privacy: their brief, assets, screenshots and footage stay in this project. Never upload them anywhere except the image or video model the person configured, and only what a shot needs.
- One named scratchpad for the whole job, with `packages=list(vt.PACKAGES)` (numpy, pillow, playwright, imageio-ffmpeg) on its first cell. Then run `vt.check_environment()` and follow its `next_steps`: usually `vt.ensure_chromium()` once (downloads a headless Chromium, about 100 MB). Work in a folder under the project such as `promo/<site-name>/`; frame folders go in a temporary directory you delete when done.
- Long cells: pass `estimated_execution_time_seconds` and `on_progress=progress` to the helpers that take it.
- If no browser can run here, say so and use the shared browser's `screenshot` for stills of each page, then animate them with `vt.still_to_clip`. That is a fallback; say the video uses stills.

## 1. URL in: research the site into a brief

```python
work = Path("promo/acme"); brief = vt.research_site("https://example.com", work)
```

It writes `work/brief.json`: name, tagline (the H1), description, headings, nav, calls to action, a sample of the copy, brand colours (page background, text, accent, palette, CSS variables), fonts (the families the page uses and loads), logo, favicon and og:image (downloaded to `work/assets`), the site's images and videos, languages offered (`lang`, hreflang), and full-page screenshots at desktop (1440×900) and mobile (390×844) in `work/screens`, plus up to two more pages from its own navigation.

Read brief.json and look at the screenshots (`read_image`). Then fill in, in brief.json, what only you can judge: `message` (the one thing the video says), `features` (3 to 5, in the site's words), `flows` (the actions worth filming: sign-up, the core action, the result), and `tone` (from the copy). Every later step reads this file.

## 2. Style: the person's words first, the brand by default

Follow what they asked for: a look ("sleek and corporate", "playful", "cinematic", "retro pixel", "minimal"), length, platform, music mood, voice or no voice. Whatever they leave open, derive from the brief and choose sensible defaults:

- Length: 30 s unless they said otherwise (15, 30, 46 or 60 s are common). Platform sets the aspect: `vt.size_for("youtube")` 16:9, `"tiktok"`/`"reels"`/`"shorts"` 9:16, `"linkedin"` 1:1, `"instagram"` 4:5. Several platforms mean variants from one edit.
- Languages: the person's, or the ones the site offers if they ask for localised versions.
- Style: `style = vt.style_for(preset, brief, **overrides)`. Presets in `vt.PRESETS`: `clean` (corporate, lower-thirds, crossfades, warm pad), `bold` (social ads: big pop-in type, hard cuts, a beat), `cinematic` (letterbox, slow fades, drone and risers), `retro` (pixel type, typewriter captions, chiptune), `minimal` (few words, lots of space, soft plucks). `style_for` takes the brand's colours and its font when Fontsource has it. Override anything: `font=`, `accent=`, `music=`, `bpm=`, `transition=`, `caption_layout=`, `caption_anim=`.
- Ask at most one or two short questions, and only when the answer changes the whole video (length, aspect). Otherwise pick, and say what you picked in the storyboard message.

## 3. Storyboard first, in one message

Before filming, write a scene-by-scene plan and show it to the person in one message, as a table: scene, what is on screen, on-screen text, duration, and source (filmed on the site, generated image, generated clip, or site asset). Add the style you chose, the length and aspects, the music, and how many images or clips you will generate. Keep scenes about `style.shot_seconds` long; open with the hook, end on the name and a call to action (the site's own CTA text). Then produce, unless they asked to approve the plan first. Feedback later changes the edit list, captions or style: never start over.

## 4. Produce

Work at the final size, or `vt.size_for(aspect, scale=0.5)` for a quick draft first. `fps = 30`.

Film the site. Each scene is its own clip:

```python
w, h = vt.size_for("16:9")
with vt.open_site(brief["url"], width=1280, height=720) as page:   # fake clock: frame-exact
    vt.film_clip(page, work / "hero.mp4", seconds=4, act=vt.scroll_act(0, 900, 3.5, start=0.3))
with vt.open_site(brief["url"] + "/pricing", width=390, height=844, mobile=True) as page:
    vt.film_clip(page, work / "pricing-mobile.mp4", seconds=3,
                 act=vt.sequence((0.8, lambda p: p.hover("text=Start free")), (1.6, lambda p: p.click("text=Monthly"))))
```

`open_site` freezes the page clock, and `film_clip` steps it and the CSS animations 1/fps s per screenshot, so motion is smooth however slow the machine. `act(page, t)` acts the scene out (scroll, hover, type, click, key presses). Film a viewport near the output aspect (a 9:16 ad: the mobile layout). If the site's own text shows as boxes (a CJK page where the machine lacks the fonts), run `vt.install_browser_font("ja")` and film again. Never type real personal data into a form; use made-up values (Ada Example, ada@example.com) and never submit anything that sends mail, pays or posts.

Stills become footage: `vt.still_to_clip(png, out, duration=3, width=w, height=h, motion=style.still_motion)` (`zoom_in`, `zoom_out`, `pan_*`, `slide_*`), `vt.parallax_clip([{"image": bg, "depth": 0.3}, {"image": cutout_png, "depth": 1, "fit": 0.5}], ...)` for a 2.5D move, and `vt.title_card(...)` draws a card from the brand colours and logo.

Generated images and clips are first-class shots (see the section below): title and end cards, backgrounds, scenes the site can't show, stickers, the thumbnail.

Cut: an edit list is clips with in/out seconds and speed. It writes timeline.json (when each scene starts):

```python
cuts = [vt.Cut(work / "title.mp4", 0, 2.5, label="Title"),
        vt.Cut(work / "hero.mp4", 0.2, 4.0, speed=1.25, label="Hero"),
        vt.Cut(work / "pricing-mobile.mp4", 0, 3, label="Pricing")]
scenes = vt.render_edit_list(cuts, work / "base.mp4", width=w, height=h, fps=fps,
                             transition=style.transition, transition_seconds=style.transition_seconds)
```

Captions and stickers, timed from `scenes`, in the style:

```python
caps = [vt.Caption("Plan your week", 0.3, 2.3, sub="in five minutes"), vt.Caption("Start free", 7.2, 9.5)]
vt.render_captions(caps, work / "overlay-en", duration=scenes[-1]["end"], width=w, height=h, style=style,
                   stickers=[vt.Sticker(work / "star.png", 3.0, 5.0)], on_progress=progress)
```

Keep captions short (about 6 words) and on screen at least 1.5 s. For the site's own web font, CSS effects or anything easier in HTML, write a page with `window.draw(t)` and `vt.render_html_overlay(html, out_dir, ...)`; embed fonts with `vt.font_face_css(...)`. Localised versions only swap caption text: pass `language="ja"` on each Caption (fonts for CJK, Arabic, Hebrew, Devanagari, Thai, Cyrillic are fetched on demand) and render one overlay folder per language.

Sound: `music = vt.score(scenes, style, captions=caps); music.write(work / "music.wav")` lays the style's bed under the edit with its cues (whooshes on cuts, a riser and impact into the end card, typing blips under typewriter captions). Add your own on top before writing: `music.whoosh(t)`, `impact(t)`, `riser(t_end)`, `chime(t)`, `typing(t, text)`, `laser(t)`, `fanfare(t)`, `slide_whistle(t)`, or a different bed with `vt.music_bed("soft", duration, bpm=84, key="Am")`. If the person wants a voice-over or licensed music and this environment has no such capability, say so and leave a clean bed they can replace; never claim a voice you can't produce.

Compose, one ffmpeg run per variant:

```python
out = vt.compose(work / "base.mp4", work / "acme-16x9-en.mp4", overlay_dir=work / "overlay-en",
                 audio=work / "music.wav", fps=fps)   # master, a smaller "-web" copy, <stem>.poster.jpg
```

Variants (9:16, 1:1, other languages) are another edit list (or the same one at another size) and another overlay folder, from the same footage and images: never regenerate images for a variant.

## 5. Check before you deliver

```python
report = vt.review(out["master"], work, frames=12)   # contact sheet + probe + loudness
```

Look at the contact sheet with `read_image`: captions inside the frame and readable, nothing cut off, no blank or frozen scene, cards where the storyboard says. Fix and re-render what is wrong. You cannot hear audio: report the measured loudness (web video usually sits near -14 LUFS, true peak under -1 dBFS) and its notes, and ask the person to listen. Never call the music or mix good, catchy or balanced.

## 6. Deliver

Register an artifact with `create_artifact(type="mixed")`, primary the main MP4, and write into its folder: each variant's MP4 and `-web.mp4`, its `.video.json` sidecar, its poster frame (`<stem>.poster.jpg`: `compose` writes it; for any other MP4 call `vt.poster_frame(mp4)`, `at=` seconds to pick a better frame), and the contact sheet. Write the sidecar beside every MP4 (it names the poster beside it as `poster`):

```python
vt.write_video_json(mp4, scenes=[{**s, "id": f"s{i+1}", "source": src} for i, (s, src) in enumerate(zip(scenes, sources))],
                    fps=fps, width=w, height=h, style=style.to_dict(), languages=["en"],
                    variants=[{"name": "16x9-en", "file": "acme-16x9-en.mp4", "aspect": "16:9", "language": "en"}])
```

`source` is `filmed`, `asset` or `generated`. Scene ids (s1, s2, ...) must stay the same across re-renders, so the preview's marks and comments keep their scene. Keep `work/` (brief, edit list as JSON, captions, style, timeline) so later changes don't start over. Delete temporary frame folders. In the reply: what you made (length, aspects, languages, style), where it is, the loudness numbers and that they should listen, and what you assumed.

## Changing a video later

Read the video's `.video.json`, its timeline.json and the saved edit list, captions and style first.

- A request with a time anchor (`{"kind": "time", "start": 12.4, "end": 15.0}`, `end` optional, maybe with the `scenes` it covers, or a line such as "At 0:12–0:15 (scene: Features)") applies only there: `vt.scenes_for_anchor(sidecar, anchor)` gives the scenes it covers. Change only those scenes' cuts, captions and music cues. Keep each changed scene's length (`vt.replace_cut(cuts, i, new_cut)` keeps it) so every other scene keeps its time, re-render, and rewrite the sidecar with the same scene ids.
- A request with no anchor is for the whole video (a restyle, a new length, another language): change the style or edit list and re-render everything from the saved footage.
- "Insert this clip at 0:12" or "use this clip for 0:12–0:15": `cuts, shift = vt.splice_clip(cuts, scenes, clip, start=12.0, end=15.0)` replaces the range (shift 0, nothing else moves); without `end` it inserts (pass `clip_length`) and later scenes move by `shift`: move their captions and cues with `vt.shift_after(caps, 12.0, shift)`. A generated clip is 24 fps: conform it first with `vt.conform_clip(src, out, fps=fps, width=w, height=h)`. Re-render, rewrite the sidecar (the inserted scene gets a new id; the others keep theirs), and say what moved.

## Generated images and clips

`generate_image()` in the scratchpad uses the image model from the person's settings and shares the turn's image allowance; `generate_video()` uses their video model and the turn's video allowance (clips and seconds). Both exist only when configured: never name or pick a model yourself.

- Plan the count in the storyboard: which shots need an image (title and end cards, backgrounds, scene illustrations for things the site can't show, stickers and characters, the thumbnail, backgrounds behind a 9:16 crop) and which, if any, need a generated clip. Generate only those, once, and reuse them across variants and languages (put text in captions, not in generated pixels).
- One style line for everything: `style.image_prompt` plus the brand colours (and the brief's tone), reused word for word in every prompt, so the shots match. Ask for the target aspect: `size=vt.image_size_for("9:16")`. Save into the work folder: `generate_image(prompt, size=..., path=str(work / "img" / "title-bg.png"))`.
- Stickers: ask for the subject "on a plain solid white background", then `vt.knock_out_background(png, out_png)` makes a cut-out for `Sticker` or a parallax layer.
- Clips (`generate_video(prompt, seconds=6, ratio="16:9", reference_images=[...])`; length, ratio and moderation left out take the person's video settings) are for shots no filming or still can make; they take 1 to 4 minutes each and cost by the second, so plan few and short, tell the person before making them, and keep to the allowance. Continue a clip with `mode="continue", previous_video=...` and join the parts with `vt.join_clips`. Tag references in the prompt as @Image1, @Video1, @Audio1.
- If `generate_image` or `generate_video` is not defined, raises that no model is set, or the allowance runs out: say so in one line, and fall back to drawn graphics (`vt.title_card`, `vt.gradient`, filmed footage and site assets). Don't retry past a refusal.
