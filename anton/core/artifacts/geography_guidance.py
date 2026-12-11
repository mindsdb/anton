"""Shared geography requirements for artifact planning, generation and repair."""

GEOGRAPHY_GUIDANCE = """\
- MAPS AND GLOBES (Earth geography only): for geographic maps or Earth globes, render \
real coastlines and country geometry. Never invent or hand-transcribe coastlines, outlines, \
SVG paths, or coordinate arrays; never substitute a blank sphere, blobs, or a schematic. \
SVG itself is allowed when drawn from authentic geographic data with a projection. \
Authentic user-supplied GeoJSON or other supplied geographic data is allowed; preserve \
and use it. This does not turn a non-geographic map (mind map, network, floor plan) or an \
explicitly requested schematic into an Earth map.
If authentic geographic data is not supplied, Load the atlas in the page's JavaScript, \
not in Python or a scratchpad (not a data-gathering step). ECharts ships no world outline. \
Pin exact versions:
`<script src="https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"></script>`
`<script src="https://cdn.jsdelivr.net/npm/topojson-client@3.1.0/dist/topojson-client.min.js"></script>`
`const WORLD_ATLAS = 'https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/countries-110m.json';`
`async function loadCountries() { const world = await d3.json(WORLD_ATLAS); return topojson.feature(world, world.objects.countries); }`
Keep both inside the view's async setup and await `loadCountries()`. Await or return \
every promise the setup starts so failures surface. Render `countries` via:
- d3 into an `<svg>`: `d3.geoNaturalEarth1().fitSize([w, h], countries)` + `d3.geoPath`;
- ECharts 5.5.1 (`<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"></script>`): `echarts.registerMap('world', countries)` + `map: 'world'` series;
- globe: `globe.gl@2.34.2` (`<script src="https://cdn.jsdelivr.net/npm/globe.gl@2.34.2/dist/globe.gl.min.js"></script>`) with `.polygonsData(countries.features)` (heavy; browser check may time out).
Never use Leaflet, raster map tiles, MapLibre (needs web worker), or echarts-gl (needs `eval`).
When repairing a map/globe, preserve its real geography, requested views and interactions; \
fix the failure instead of deleting geography or replacing it with hand-drawn shapes or a \
blank sphere (applies during repairs without recalling a skill).
Keep library names, CDN URLs, and loading steps out of the user-facing brief.\
"""

# Concise single-line geography rules for surfaces that do not author raw HTML <script> tags.
GEOGRAPHY_MAIN_CHAT_RULE = (
    "- MAPS & GLOBES (Earth geography only): render real coastlines/country geometry (never hand-draw "
    "outlines or blank spheres; keep supplied GeoJSON; non-geographic/schematic maps stay as asked). "
    "Never pre-fetch atlases or geocode in scratchpad — delegate to `generate_artifact`/`edit_artifact`."
)

GEOGRAPHY_DISCOVERY_RULE = (
    "- MAPS & GLOBES (Earth geography only): real coastlines/country geometry load in the page's "
    "JavaScript, never in Python or scratchpad (preserve authentic user-supplied GeoJSON; "
    "non-geographic maps and requested schematics stay as asked). Keep library names, CDN URLs, "
    "and loading steps out of the user-facing brief."
)

GEOGRAPHY_COMPONENT_RULE = (
    "- MAPS & GLOBES (Earth geography only): satisfy geography through `CoworkPage` `map`/`globe` "
    "sections — the runtime owns atlas loading and real coastlines/country geometry (never invent "
    "coordinates, hand-draw outlines, or add script tags, imports, custom HTML, or library setup; "
    "preserve authentic supplied GeoJSON and real geography on repairs). Return `USE_HTML_WRITER` "
    "only if a required geographic feature cannot be expressed by this API, or for any slide deck."
)
