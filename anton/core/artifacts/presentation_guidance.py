"""How a web artifact should look and read, for the page builders (ENG-5106).

Two blocks, read after the stack rules (theme, Tailwind, ECharts):

- `CRAFT_GUIDANCE`, inside every page's design rules: type, colour, layout,
  motion and the tells of a generated page. Hosts and web fonts are left to
  the design rules and the browser check.
- `PRESENTATION_GUIDANCE`, added after the shared prefix only to a deck's
  build (`is_presentation_request`): the deck's mechanics, palettes and type,
  which replace the app defaults.

The rules distil two open design skills, restated in our own words:
taste-skill (https://github.com/Leonxlnx/taste-skill, MIT, (c) 2026
Leonxlnx), from which the deck palette values are taken, and impeccable
(https://github.com/pbakaus/impeccable, Apache-2.0). Fonts are system stacks
because a published page may not load a web font (PREVIEW POLICY), which also
keeps pages fast.
"""

import re


CRAFT_GUIDANCE = """\
- CRAFT: at most two font families from system stacks (a serif display stack
  such as `Charter, 'Bitstream Charter', Cambria, serif` may title a reading
  page); one size scale, each step about 1.25x, nothing under 12px; headings
  weight 600, letter-spacing -0.01em, `text-wrap: balance`; prose at most ~72
  characters a line at line-height 1.5; `font-variant-numeric: tabular-nums`
  on figures. Colours as CSS variables per role, with ONE accent for the key
  number or series, actions and focus; body text contrast at least 4.5:1; the
  key chart series in the accent, the rest muted, never colour alone. One
  spacing scale (4 8 12 16 24 32 48 64), equal margins, group with space
  before boxes, no nested cards, one radius, a border or a shadow (not both).
  Motion only for feedback: 150-250ms ease-out, transform and opacity, none
  under `prefers-reduced-motion`. Avoid the tells of a generated page:
  purple-blue gradients, gradient text, glass panels (`backdrop-filter`),
  glows, a pill label over every heading, rows of identical icon cards,
  side-stripe cards, a small all-caps label (eyebrow) above headings, emoji
  icons, filler words ("seamless", "unlock"). Sentence case. Cite sources by
  publisher and readable date ("Yahoo Finance, Dec 6"), never by library,
  API or field name.
"""

PRESENTATION_GUIDANCE = """\
- SLIDE PRESENTATION (this request is one). A deck is not an app: these
  rules replace the app defaults (the dark theme, the system sans, cards),
  and their sizes and timings replace CRAFT's screen scale and motion; the
  rest of CRAFT and SCOPE still hold. Charts: `echarts.init(dom)` without the
  'dark' theme on a light deck, with a transparent background.
  MECHANICS: one slide per view, 16:9, scaled to fit any window without
  scrolling or clipping: the whole slide is always on screen, so nobody
  scrolls up or down to read one. Build each slide on a fixed 1920x1080
  stage, scale that stage with `transform: scale(min(innerWidth / 1920,
  innerHeight / 1080))` on load and resize, and centre it; `html` and `body`
  take the full window with `overflow: hidden`. Never let a slide's height
  follow its content: what doesn't fit at 1920x1080 goes on another slide. Next and previous with the arrow keys, Page Up and
  Page Down, space, a click on the right or left half, and small on-screen
  buttons; a quiet counter ("3 / 12"); a full-screen button; the slide in the
  URL hash so a reload or link lands on it. Controls sit in a corner clear
  of slide content and fade when idle. Print and Save as PDF give exactly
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
  A deck's numbers are a snapshot: it never polls or calls a data service,
  and never says it is live or "always on"; label them "as of <time> from
  <source>".
  BEFORE YOU FINISH, check every slide: one idea and a claim title; the
  whole slide shows without scrolling in a short wide window and a tall
  narrow one; nothing overflows or overlaps at 16:9, in a narrow window or
  in print; one palette,
  one pairing, one accent; navigation, counter, full screen, hash and print
  all work.
"""


# A deck asked for in any of the UI languages. Read on the request and the
# agent's understanding, as fast_static reads geography: the deck block goes
# only into a deck's build, and a deck skips the component writer.
_PRESENTATION_REQUEST_RE = re.compile(
    r"\b(?:presentations?|slides?|slide ?decks?|decks?|pitch(?:es)?|keynotes?|"
    r"presentaci[oó]n(?:es)?|diapositivas?|apresenta[cç](?:[aã]o|[oõ]es)|"
    r"pr[äa]sentation(?:en)?|pr[ée]sentations?|presentazion[ei]|diapositive)\b"
    r"|プレゼン|スライド|프레젠테이션|슬라이드|演示文稿|幻灯片",
    re.I,
)


def is_presentation_request(*texts: str | None) -> bool:
    """Whether the request asks for a slide presentation."""
    return bool(_PRESENTATION_REQUEST_RE.search(" ".join(t or "" for t in texts)))
