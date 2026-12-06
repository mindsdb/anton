"""How a web artifact should look and read, for the page builders (ENG-5106).

Two blocks, read after the stack rules (theme, Tailwind, ECharts):

- `CRAFT_GUIDANCE`, for every page: type, colour, layout, motion, words, the
  tells of a generated page, and what keeps the page fast.
- `PRESENTATION_GUIDANCE`, only when the request is a slide presentation (an
  html-app too): the deck's mechanics, palettes and type, which replace the
  app defaults.

The rules distil two open design skills, restated in our own words:
taste-skill (https://github.com/Leonxlnx/taste-skill, MIT, (c) 2026
Leonxlnx), from which the deck palette values are taken, and impeccable
(https://github.com/pbakaus/impeccable, Apache-2.0). Fonts are system stacks
because a published page may not load a web font (PREVIEW POLICY), which also
keeps pages fast.
"""

CRAFT_GUIDANCE = """\
- CRAFT (every page): the page should look designed, not generated, and stay fast.
  TYPE: at most two families from system stacks (no web fonts): text in the
  system sans; for a reading page or a title, a serif display stack such as
  `Charter, 'Bitstream Charter', 'Sitka Text', Cambria, serif`. One size
  scale, each level about 1.25-1.33x the next (for example 13/15/18/24/32/40px);
  nothing under 12px. Headings weight 600, letter-spacing -0.01em to -0.02em,
  `text-wrap: balance`; body line-height 1.5, prose at most ~72 characters a
  line. Sentence case; no all-caps sentences, no justified text. Figures in
  tables, KPIs and axes use `font-variant-numeric: tabular-nums`.
  COLOUR: define roles once as CSS variables (background, surface, ink, muted,
  line, accent, and status colours only where status is shown) and use only
  those. ONE accent, for the primary action, the key number or series, focus
  and links; everything else neutral. Body text contrast at least 4.5:1,
  large text and UI at least 3:1. Chart series: the key series in the accent,
  the rest in muted tones; never colour as the only signal.
  LAYOUT: one spacing scale (4 8 12 16 24 32 48 64), one content width, equal
  side margins, everything aligned to a grid. More space between groups than
  inside them; group with space and headings before adding boxes. Never nest
  cards. One radius, and a border OR a shadow, not both. The most important
  thing on the page is the biggest and comes first; a KPI row only when the
  numbers are the point.
  MOTION: only feedback and state changes, 150-250ms, ease-out
  (`cubic-bezier(.2,.8,.2,1)`), transform and opacity only, and none when the
  reader prefers reduced motion. No entrance animation on every element, no
  bounce, parallax, pulsing, glow or typing effects.
  WORDS: labels and headings say what the thing is, in plain words ("Revenue
  by region", not "Unlock regional insights"). No filler ("seamless",
  "powerful", "unlock", "leverage", "elevate"), no exclamation marks, no
  emoji as icons or bullets.
  AVOID (the tells of a generated page): purple-blue or violet gradients,
  gradient text, glassmorphism and `backdrop-filter`, neon or coloured glows,
  radial spotlight or dot-grid backgrounds, a pill label above every heading,
  rows of identical icon-tile cards, a coloured stripe down one side of every
  card, decorative SVG scenes, placeholder text.
  FAST: no library beyond the ones these rules name, no web font, images
  embedded at the size shown, no `backdrop-filter`, large blur or many layered
  shadows, no infinite animation or requestAnimationFrame loop unless the
  request asks for motion, and charts created once and resized, not rebuilt.
"""

PRESENTATION_GUIDANCE = """\
- SLIDE PRESENTATIONS (only when the request is a presentation, deck, slides,
  pitch or talk; skip this whole item otherwise). A deck is not an app: these
  rules replace the app defaults (the dark theme, the system sans, cards),
  and their sizes and timings replace CRAFT's screen scale and motion; the
  rest of CRAFT and SCOPE still hold. Charts: `echarts.init(dom)` without the
  'dark' theme on a light deck, with a transparent background.
  MECHANICS: one slide per view, 16:9, scaled to fit any window without
  scrolling or clipping. Next and previous with the arrow keys, Page Up and
  Page Down, space, a click on the right or left half, and small on-screen
  buttons; a quiet counter ("3 / 12"); a full-screen button; the slide in the
  URL hash so a reload or link lands on it. Print and Save as PDF give exactly
  one slide per page at 16:9 (`@page { size: 1920px 1080px; margin: 0 }`),
  with every slide visible and no controls. Speaker notes, when the request
  has them, stay hidden until the presenter presses N, and never print.
  DIRECTION FIRST: light for a lit room or a shared screen, dark for a stage
  or a dim room. Pick ONE palette and ONE type pairing below; never improvise
  colours or mix palettes. A brand, template or colours the user gives win.
  PALETTES (background / surface / ink / muted / accent / text on accent):
    Sheet and biro       #ffffff #f4f4f4 #111111 #6b6b6b #1a4be0 / #ffffff
    Frost and slate      #f7f9fa #ecf0f2 #1f3038 #5d6b72 #0d7480 / #ffffff
    Stone and blueprint  #dfdedb #d3d2ce #26251e #5f5d55 #2456d6 / #ffffff
    Oxblood and grey     #e2e2e2 #d6d6d6 #7d0c14 #7a4a4e #7d0c14 / #ffffff
    Charcoal and sage    #1c1c1c #262626 #f1f1ef #9a9b96 #8fa68e / #1c1c1c
    Graphite and orange  #18191b #222427 #eff0f1 #9c9ea3 #ff4a1f / #18191b
  Section-divider slides may invert (ink as background).
  TYPE PAIRINGS (display / text):
    Editorial  `Charter, 'Bitstream Charter', 'Sitka Text', Cambria, serif` /
               `Seravek, 'Gill Sans Nova', Ubuntu, Calibri, 'DejaVu Sans', sans-serif`
    Classic    `'Iowan Old Style', 'Palatino Linotype', 'URW Palladio L', P052, serif` /
               the same serif for text
    Modern     `Avenir, 'Avenir Next', Corbel, 'URW Gothic', sans-serif` / the same
    Bold       `Bahnschrift, 'DIN Alternate', 'Franklin Gothic Medium', 'Nimbus Sans Narrow', sans-serif` /
               `Seravek, 'Gill Sans Nova', Ubuntu, Calibri, 'DejaVu Sans', sans-serif`
  Sizes at 1920x1080: title slide 120-150px, slide title 64-80px, lead
  36-44px, body 28-32px, labels and sources 20-22px; never under 20px.
  Headlines weight 400-600.
  SLIDES: one idea per slide, its title saying that idea as a claim in 2-9
  words ("Churn halved after onboarding changed", not "Churn"); about 40
  words at most, so split a fuller slide rather than shrink its type. Margins
  at least 96px. Vary the layout with the content (statement, big number, two
  columns, image, chart, quote, timeline, comparison) instead of one bullet
  template repeated. Charts in the deck's palette and type, labelled
  directly; a diagram when the point is how things connect, one per slide.
  Slide changes instant or a 300-450ms ease-out fade; at most one staged
  build where the order means something. Nothing is hidden at rest: every
  slide reads fully in print. No invented figures, quotes, names or logos.
  BEFORE YOU FINISH, check every slide: one idea and a claim title; nothing
  overflows or overlaps at 16:9, in a narrow window or in print; one palette,
  one pairing, one accent; navigation, counter, full screen, hash and print
  all work.
"""
