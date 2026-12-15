"""How a web artifact should look and read, for the page builders (ENG-5106).

Two blocks, read after the stack rules (theme, Tailwind, ECharts):

- `CRAFT_GUIDANCE`, inside every page's design rules: type, colour, layout,
  motion and the tells of a generated page. Hosts and web fonts are left to
  the design rules and the browser check.
- `PRESENTATION_GUIDANCE`, added after the shared prefix only to a deck's
  build (`is_presentation_request`): the deck's fixed mechanics, then a
  starting kit of palettes, type pairings and ideas that replace the app
  defaults and leave the model room to compose.

The rules distil two open design skills, restated in our own words:
taste-skill (https://github.com/Leonxlnx/taste-skill, MIT, (c) 2026
Leonxlnx), from which the deck palette values are taken, and impeccable
(https://github.com/pbakaus/impeccable, Apache-2.0). Pages use system stacks
by default; a deck may load the web fonts `web_fonts` lists (ENG-5497), each
named here with a system stack after it, so a page that can't load it still
sets well.
"""

import re


CRAFT_GUIDANCE = """\
- CRAFT: at most two font families, system stacks or WEB FONTS (a serif
  display stack such as `Charter, 'Bitstream Charter', Cambria, serif` may
  title a reading page); one size scale, each step about 1.25x, nothing under 12px; headings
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
  It is also a web page: HTML, CSS, SVG and JS can do what slide software
  cannot. Everything below is a starting kit, not a cage: pick from it,
  combine it, go past it when the content asks. Only MECHANICS and the
  checks at the end are fixed.
  MECHANICS: one slide per view, 16:9, scaled to fit any window without
  scrolling or clipping: the whole slide is always on screen, so nobody
  scrolls up or down to read one. Build every slide inside ONE fixed
  1920x1080 stage element (`width: 1920px; height: 1080px`) marked
  `data-deck-stage`. The host adds a script (`<script data-anton-deck-fit>`)
  that scales and centres that stage to the window on load and resize:
  write no scale, zoom or centring code of your own, set no transform on
  the stage or its parents, and leave that script as it is when editing.
  Never let a slide's height
  follow its content: what doesn't fit at 1920x1080 goes on another slide.
  Lay text out in flex or grid regions, never in absolute boxes, and give a
  title that may wrap the room for its second line. Next and previous with
  the arrow keys, Page Up and Page Down, space, a click on the right or
  left half, and small on-screen buttons; a quiet counter ("3 / 12"); a
  full-screen button that calls `document.documentElement.requestFullscreen()`
  (the whole page, never the stage: the browser's full-screen styles would
  undo its scale); the slide in the URL hash so a reload or link lands on
  it. Controls sit in a corner clear
  of slide content and fade when idle: outside the stage, or in a corner
  every slide keeps empty, never over a footer, source line or title. A
  control outside the stage is `position: fixed` with a `z-index` of 1 or
  more: the stage is pinned at `z-index: 0` and covers anything in normal
  flow. Print
  and Save as PDF give exactly one slide per page at 16:9 (`@page { size:
  1920px 1080px; margin: 0 }`), every slide in its final state, no
  controls. Speaker notes, when the request has them, stay hidden until the
  presenter presses N, and never print.
  DIRECTION FIRST: what should the room feel? Light for a lit room or a
  shared screen, dark for a stage. A brand, template or colours the user
  gives win. Otherwise take ONE palette and ONE pairing below as the base
  and keep to them across the deck; tint or extend them, never mix two.
  PALETTES (background / surface / ink / muted / accent / text on accent):
    Sheet and biro       #ffffff #f4f4f4 #111111 #6b6b6b #1a4be0 / #ffffff
    Paper and vermilion  #f6f1e7 #ece4d3 #1d1a16 #6e655a #c63b20 / #ffffff
    Frost and slate      #f7f9fa #ecf0f2 #1f3038 #5d6b72 #0d7480 / #ffffff
    Blush and plum       #fbeff0 #f3dfe2 #2a1424 #7a5a6c #8e2a63 / #ffffff
    Stone and blueprint  #dfdedb #d3d2ce #26251e #5f5d55 #2456d6 / #ffffff
    Oxblood and grey     #e2e2e2 #d6d6d6 #7d0c14 #7a4a4e #7d0c14 / #ffffff
    Charcoal and sage    #1c1c1c #262626 #f1f1ef #9a9b96 #8fa68e / #1c1c1c
    Forest and brass     #13251e #1c3329 #eef2ea #9fb3a6 #d6a85c / #13251e
    Midnight and coral   #0f1424 #182038 #eef0f7 #9aa3bd #ff6b5a / #0f1424
    Ink and acid         #0e0f0c #1a1c17 #f2f3ea #9a9d8f #d4ff3a / #0e0f0c
    Graphite and orange  #18191b #222427 #eff0f1 #9c9ea3 #ff4a1f / #18191b
  Section-divider slides may invert (ink as background, or the accent as a
  full-bleed field).
  TYPE PAIRINGS (display / text), system stacks only:
    Editorial  `Charter, 'Bitstream Charter', 'Sitka Text', Cambria, serif` /
               `Seravek, 'Gill Sans Nova', Ubuntu, Calibri, 'DejaVu Sans', sans-serif`
    Classic    `'Iowan Old Style', 'Palatino Linotype', 'URW Palladio L', P052, serif` /
               the same serif for text
    Modern     `Avenir, 'Avenir Next', Corbel, 'URW Gothic', sans-serif` / the same
    Fashion    `Didot, 'Bodoni 72', 'Bodoni MT', 'Noto Serif Display', serif` /
               `'Avenir Next', Avenir, 'Segoe UI', sans-serif`
    Swiss      `'Helvetica Neue', Helvetica, Arial, sans-serif` at 700, tight
               tracking / the same at 400
    Geometric  `Futura, 'Century Gothic', 'URW Gothic', sans-serif` /
               `'Avenir Next', Avenir, 'Segoe UI', sans-serif`
    Slab       `Rockwell, 'Roboto Slab', 'Courier New', serif` /
               `'Gill Sans', 'Gill Sans MT', Calibri, sans-serif`
    Technical  `'Avenir Next', 'Segoe UI', sans-serif` / labels and figures in
               `'SF Mono', Menlo, Consolas, 'DejaVu Sans Mono', monospace`
    Bold       `Bahnschrift, 'DIN Alternate', 'Franklin Gothic Medium', 'Nimbus Sans Narrow', sans-serif` /
               `Seravek, 'Gill Sans Nova', Ubuntu, Calibri, 'DejaVu Sans', sans-serif`
  WEB FONT PAIRINGS (display / text) from WEB FONTS, one `<link>` per family,
  each with the system pairing it falls back to:
    Fraunces Variable / Inter Variable, after Editorial: warm, literary
    Instrument Serif / DM Sans Variable, after Fashion: quiet luxury
    Playfair Display Variable / Source Sans 3 Variable, after Classic
    DM Serif Display / Manrope Variable, after Editorial: confident report
    Bricolage Grotesque Variable / Inter Variable, after Modern: product launch
    Syne Variable / Manrope Variable, after Geometric: studio, culture
    Space Grotesk Variable / JetBrains Mono Variable, after Technical
  Write the stack whole: `font-family: 'Fraunces Variable', Charter, 'Bitstream
  Charter', Cambria, serif`.
  Sizes at 1920x1080: slide title 64-96px, lead 36-44px, body 28-32px,
  labels and sources 20-22px, never under 20px; a title slide, a section
  number or one key figure may go to 160-320px. Mix weight and italic
  inside a headline to stress the word that matters.
  IDEAS THAT LIFT A DECK:
  - Composition: asymmetric grids (7/5, 8/4), colour fields and images
    that bleed off the edge, a giant numeral or word as the slide's image,
    hairline rules and section numbers, generous empty space.
  - A slide that responds when that teaches: a scenario toggle, a slider
    for an assumption, hover to read a point; its default state reads alone.
  - Texture with restraint: a grain from an inline SVG `feTurbulence`, a
    duotone image through `mix-blend-mode`, an oversized quotation mark.
  TRANSITIONS AND ANIMATION: motion says what changed and where to look.
  Use the Web Animations API (`el.animate(...)`), CSS and the View
  Transitions API; animate only `transform`, `opacity`, `clip-path` and
  `filter`, never layout. Easing `cubic-bezier(.2,.8,.2,1)` to arrive,
  `cubic-bezier(.7,0,.84,0)` to leave; 300-700ms, a slide's elements
  staggered 40-80ms in reading order. Pick one family per deck:
  - Morph: `document.startViewTransition` with a shared
    `view-transition-name`, so a number, chart or shape flies and
    resizes from one slide into its place on the next (a big figure
    becomes the bar it belongs to; a section number grows into the
    divider slide).
  - Wipe and reveal: `clip-path: inset()` or `circle()` growing from the
    click or the accent; masked headline lines rising out of their own
    line box; a full-bleed colour panel sweeping across between sections.
  - Depth: the stage in `perspective`, the outgoing slide sliding back
    and dimming while the next arrives from slightly forward;
    foreground, text and background moving at different speeds.
  - Kinetic type: words or letters entering on a stagger, a key word
    that changes weight or colour as the sentence lands, a number that
    counts up to its value with tabular figures.
  - Draw-on: SVG paths, arrows and outlines drawing in with
    `stroke-dashoffset`; a diagram's nodes appearing in the order the
    story walks through them.
  Builds: the next key first reveals the slide's next step (a series, a
  bullet, a highlight), then moves on; back undoes them in order. Motion
  starts when a slide shows and ends; no endless loop unless the user
  asks for motion, and then it pauses on hidden slides and never sits
  behind text. Under `prefers-reduced-motion` and in print, everything
  shows in its final state at once.
  VISUALIZATION: a chart on a slide shows one finding, big, and moves
  to make it.
  - ECharts with motion: `universalTransition` to morph one chart into
    the next across a build (bars splitting into a stacked area, a pie
    regrouping into bars by `groupId`); `animationDelay` by index for
    bars rising in sequence; `animationDurationUpdate` around 800ms so
    a changed value glides; a line racing along time with its end label
    following (`endLabel`); `markArea` and `markLine` fading in on the
    build that names them.
  - Unit and scale: one dot per thing (a 10x10 grid where the share
    fills in), a person icon row, an object drawn at true relative size
    (the small country beside the big one, the cost as a stack that
    keeps growing past the slide's edge).
  - Flows and change: a sankey whose links grow from source to target, a
    slope chart for before and after, a bump chart for rank changes, a
    waterfall that builds step by step to the total.
  - Space: `globe.gl` with arcs flying between places and the globe
    turning to each one as the story moves; a map whose regions fill as
    the numbers arrive.
  - Drawn in the page with SVG, CSS or canvas: flows and timelines
    labelled directly, a particle field where each particle is one record
    and they gather into groups, a radial timeline, a treemap that zooms
    into the part being discussed, a force layout that settles.
  Every chart keeps direct labels, the deck's type and palette, an
  accent for the one series that matters, and a readable final frame.
  SLIDES: one idea per slide, its title saying that idea as a claim in 2-9
  words ("Churn halved after onboarding changed", not "Churn"); about 40
  words at most, so split a fuller slide rather than shrink its type.
  Margins at least 96px. Change the layout with the content (statement,
  big number, two columns, image, chart, quote, timeline, comparison) and
  alternate dense and sparse slides; never one bullet template repeated.
  No invented figures, quotes, names or logos. A deck's numbers are a
  snapshot: it never polls or calls a data service, and never says it is
  live or "always on"; label them "as of <time> from <source>".
  BEFORE YOU FINISH, check every slide: one idea and a claim title; the
  whole slide shows without scrolling in a short wide window and a tall
  narrow one; nothing overflows or overlaps at 16:9, in a narrow window or
  in print, and no text touches other text or the controls; every
  animation ends in a still final frame that prints; one palette,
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
