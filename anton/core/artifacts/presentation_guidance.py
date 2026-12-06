"""How a slide presentation should look and read, for the frontend builders.

A presentation is an html-app (ENG-5106): one page, one slide per view. The
design rules around this block are written for apps and dashboards (dark
theme, system font, cards); a deck is a different medium, so this block says
what replaces them when the request is a presentation, and is skipped
otherwise.

The rules distil two open design skills, restated in our own words:
taste-skill (https://github.com/Leonxlnx/taste-skill, MIT, (c) 2026
Leonxlnx), from which the palette values below are taken, and impeccable
(https://github.com/pbakaus/impeccable, Apache-2.0). Fonts are system stacks
because a published page may not load a web font (PREVIEW POLICY).
"""

PRESENTATION_GUIDANCE = """\
- SLIDE PRESENTATIONS (only when the request is a presentation, deck, slides,
  pitch or talk; skip this whole item otherwise). A deck is not an app: these
  rules replace the dark theme, system font and card styling above, and the
  SCOPE rule still holds (no invented content).
  MECHANICS: one slide per view, 16:9, scaled to fit any window without
  scrolling or clipping. Next and previous with the arrow keys, Page Up and
  Page Down, space, a click on the right or left half, and small on-screen
  buttons; a quiet counter ("3 / 12"); a full-screen button; the slide in the
  URL hash so a reload or link lands on it. Print and Save as PDF give exactly
  one slide per page at 16:9 (`@page { size: 1920px 1080px; margin: 0 }`),
  with every slide visible and no controls. Speaker notes, when the brief has
  them, stay hidden until the presenter presses N, and never print.
  DIRECTION FIRST: before any markup, fix the deck's direction from the
  audience and setting: light for a lit room or a shared screen, dark for a
  stage or a dim room. Pick ONE palette and ONE type pairing below; never
  improvise colours or mix palettes. Name the look this kind of deck always
  gets (blue-purple gradient pitch, dashboard cards) and stay away from it.
  PALETTES (background / surface / ink / muted / accent / text on accent):
    Sheet and biro       #ffffff #f4f4f4 #111111 #6b6b6b #1a4be0 / #ffffff
    Frost and slate      #f7f9fa #ecf0f2 #1f3038 #5d6b72 #0d7480 / #ffffff
    Stone and blueprint  #dfdedb #d3d2ce #26251e #5f5d55 #2456d6 / #ffffff
    Oxblood and grey     #e2e2e2 #d6d6d6 #7d0c14 #7a4a4e #7d0c14 / #ffffff
    Charcoal and sage    #1c1c1c #262626 #f1f1ef #9a9b96 #8fa68e / #1c1c1c
    Graphite and orange  #18191b #222427 #eff0f1 #9c9ea3 #ff4a1f / #18191b
  A brand, template or colours the user gives win over these. The slide is
  90-95% neutral; the one accent marks the key number, the key data series
  and progress, nothing decorative. Ink is never pure #000. Section-divider
  slides may invert (ink as background).
  TYPE PAIRINGS (system stacks; display / text):
    Editorial  `Charter, 'Bitstream Charter', 'Sitka Text', Cambria, serif` /
               `Seravek, 'Gill Sans Nova', Ubuntu, Calibri, 'DejaVu Sans', sans-serif`
    Classic    `'Iowan Old Style', 'Palatino Linotype', 'URW Palladio L', P052, serif` /
               the same serif for text
    Modern     `Avenir, 'Avenir Next', Corbel, 'URW Gothic', sans-serif` / the same
    Bold       `Bahnschrift, 'DIN Alternate', 'Franklin Gothic Medium', 'Nimbus Sans Narrow', sans-serif` /
               `Seravek, 'Gill Sans Nova', Ubuntu, Calibri, 'DejaVu Sans', sans-serif`
    Data       `ui-monospace, 'Cascadia Code', Menlo, Consolas, monospace` only for
               figures and code, beside one of the above
  At most two families. Sizes at 1920x1080: title slide 120-150px, slide
  title 64-80px, lead 36-44px, body 28-32px, labels and sources 20-22px;
  never under 20px. Each level at least 1.3x the next. Headlines weight
  400-600, never 800-900, letter-spacing -0.01em to -0.03em (never below
  -0.04em); body line-height 1.4-1.6; lines at most ~60 characters;
  `text-wrap: balance` on titles and `pretty` on body; sentence case; no
  all-caps paragraphs, no justified text; tabular numerals for figures.
  LAYOUT: one idea per slide, its title saying that idea as a claim in 2-9
  words ("Churn halved after onboarding changed", not "Churn"). A slide
  holds about 40 words at most; split a fuller one, never shrink its type.
  One 12-column grid with wide, equal margins (at least 96px at 1920px)
  on every slide; spacing from one scale (8 16 24 32 48 64 96 128); more space
  above a block than inside it. Vary the slide layouts with the content
  (statement, big number, two columns, image with caption, chart, quote,
  timeline, comparison) instead of one bullet template repeated. Group by
  space before adding boxes; never nest cards; one radius, one hairline.
  VISUALS: a chart when the point is a number, built with ECharts as above
  but in the deck's palette and type, labelled directly, highlighted in the
  accent, never colour-only; a diagram when the point is how things connect,
  at most one per slide. Real logos in their own colours. One icon style,
  sparingly; never emoji as icons.
  MOTION: slide changes instant or a 300-450ms fade/slide with an ease-out
  curve such as `cubic-bezier(.22,1,.36,1)`; at most one staged build where
  the order means something. No bounce, parallax, tilt, glow, pulsing dots or
  typing effects. Honour `prefers-reduced-motion`. Nothing is hidden at rest:
  every slide reads fully in print and without animation.
  WORDS: titles and bullets from the facts given only; no invented figures,
  quotes, names, logos or testimonials. Avoid filler and its shapes:
  "unlock", "empower", "seamless", "leverage", "elevate", "revolutionary",
  "game-changer", "cutting-edge", "In today's fast-paced world", "It's not
  just X, it's Y", rhetorical "The result?" reveals, exclamation marks, emoji
  bullets, every bullet the same length.
  AVOID (the tells of a generated deck): purple-blue or violet gradients,
  gradient text, glassmorphism, neon or coloured glows, radial spotlight
  backgrounds, decorative grid or dot backgrounds, a small pill or eyebrow
  label above every title, "01/02/03" numbering that means nothing, rows of
  icon-tile cards, a coloured stripe down one side of every card, stock
  clip-art SVG scenes, text over busy images, placeholders left in.
  BEFORE YOU FINISH, check every slide: one idea and a claim title; nothing
  overflows or overlaps at 16:9, in a narrow window or in print; one palette,
  one pairing, one accent; contrast at least 4.5:1 for body text and 3:1 for
  large text; navigation, counter, full screen, hash and print all work.
"""
