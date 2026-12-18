/* Self-contained presentation primitives. Data, scope and conclusions come from the caller. */
(() => {
  const library = new Map();
  const urls = {
    echarts: 'https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js',
    d3: 'https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js',
    topojson: 'https://cdn.jsdelivr.net/npm/topojson-client@3.1.0/dist/topojson-client.min.js',
    globe: 'https://cdn.jsdelivr.net/npm/globe.gl@2.34.2/dist/globe.gl.min.js',
  };
  const atlas = 'https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/countries-110m.json';
  const allWords = {en: 'All', es: 'Todos', fr: 'Tous', de: 'Alle', pt: 'Todos', it: 'Tutti'};
  const focusWords = {en: 'Focus', es: 'Enfocar', fr: 'Cibler', de: 'Fokus', pt: 'Focar', it: 'Evidenzia'};
  const nextNodeWords = {en: 'Next node', es: 'Siguiente nodo', fr: 'Nœud suivant', de: 'Nächster Knoten', pt: 'Próximo nó', it: 'Nodo successivo'};
  const resetWords = {en: 'Reset', es: 'Restablecer', fr: 'Réinitialiser', de: 'Zurücksetzen', pt: 'Redefinir', it: 'Ripristina'};
  const yesNoWords = {en: ['Yes', 'No'], es: ['Sí', 'No'], fr: ['Oui', 'Non'], de: ['Ja', 'Nein'], pt: ['Sim', 'Não'], it: ['Sì', 'No']};
  const cleanFloatNoise = text => {
    if (typeof text !== 'string') return text;
    let out = text;
    if (out.includes('.')) {
      // Clean accidental IEEE-754 float artifacts (e.g. 123.40000000000001) and raw 6+ decimal display
      // floats without altering versions, IDs, dates, tiny <0.01 decimals, or labeled coordinates.
      out = out.replace(/(?<![\w.-])(-?(?:[1-9]\d*\.\d{6,}|0\.\d*(?:00000+|99999+)\d+|0\.[1-9]\d{6,}))(?![\w.])/g, (match, _g, offset, full) => {
        const before = full.slice(Math.max(0, offset - 20), offset);
        if (/\b(?:lat|lon|lng|coord|latitude|longitude)\s*[:=]?\s*$/i.test(before)) return match;
        const n = Number(match);
        if (!Number.isFinite(n)) return match;
        return String(Number(n.toFixed(2)));
      });
    }
    // Collapse accidental doubled unit words after numbers (e.g. "42 units units" -> "42 units").
    return out.replace(/(\d[\d,.\u00a0]*\s+([A-Za-z\u00c0-\u00ff]{2,24}))\s+\2\b/gi, '$1');
  };
  window.CoworkCleanText = cleanFloatNoise;
  const formatRouteDisplay = r => {
    if (!r || typeof r !== 'object') return '';
    let text = r.label != null ? String(r.label).trim() : '';
    const unit = typeof r.unit === 'string' ? r.unit.trim() : '';
    if (text && unit) {
      const esc = unit.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      if (!new RegExp(`(?:^|\\s)${esc}$`, 'i').test(text)) text = `${text} ${unit}`;
    }
    return cleanFloatNoise(text);
  };
  function load(name) {
    if (!library.has(name)) {
      const pending = new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = urls[name]; script.onload = resolve;
        script.onerror = () => {script.remove(); reject(new Error('Could not load ' + name));};
        document.head.append(script);
      });
      library.set(name, pending.catch(error => {library.delete(name); throw error;}));
    }
    return library.get(name);
  }
  function el(tag, text, className) {
    const node = document.createElement(tag);
    text = CoworkText(text);
    if (text !== undefined && text !== null) node.textContent = cleanFloatNoise(String(text));
    if (className) node.className = className;
    return node;
  }
  function tone(node, value) {
    if (['warning', 'danger', 'good'].includes(value)) node.classList.add('tone-' + value);
  }
  window.CoworkNumber = (value, unit = '', lang = document.documentElement.lang || 'en') => {
    if (value === null || value === undefined || typeof value === 'number' && !Number.isFinite(value)) return '—';
    if (typeof value !== 'number') {CoworkText(value);return cleanFloatNoise(String(value));}
    // Keep cards readable while preserving small nonzero measurements.
    const precision = value && Math.abs(value) < .01 ? {maximumSignificantDigits: 2} : {maximumFractionDigits: 2};
    if (/^[A-Z]{3}$/.test(unit)) return new Intl.NumberFormat(lang, {style: 'currency', currency: unit, ...precision}).format(value);
    return new Intl.NumberFormat(lang, precision).format(value) + (unit ? (unit === '%' ? '' : ' ') + unit : '');
  };
  const escape = text => String(text ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  function isDarkColor(color) {
    if (typeof color !== 'string') return false;
    const s = color.trim().toLowerCase();
    if (['black', '#000', '#000000', '#111', '#222', '#333', 'navy', 'midnightblue'].includes(s)) return true;
    let r, g, b;
    const hex = s.match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/);
    if (hex) {
      const h = hex[1].length === 3 ? hex[1].replace(/./g, ch => ch + ch) : hex[1];
      r = parseInt(h.slice(0, 2), 16); g = parseInt(h.slice(2, 4), 16); b = parseInt(h.slice(4, 6), 16);
    } else {
      const rgb = s.match(/^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/);
      if (!rgb) return false;
      r = +rgb[1]; g = +rgb[2]; b = +rgb[3];
    }
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255 < 0.28;
  }
  let countries;
  async function geography() {
    await Promise.all([load('d3'), load('topojson')]);
    if (!countries) countries = d3.json(atlas).then(world => topojson.feature(world, world.objects.countries))
      .catch(error => {countries = undefined; throw error;});
    return countries;
  }
  function coordinate(pair) {
    if (!Array.isArray(pair) || pair.length !== 2 || !pair.every(v => typeof v === 'number' && Number.isFinite(v)) || Math.abs(pair[0]) > 180 || Math.abs(pair[1]) > 90) throw new Error('A geographic coordinate must be a real [longitude, latitude] pair.');
    return pair;
  }
  window.CoworkMapProjection = (section, land, w, h) => {
    const compact = w < 600, worldPad = compact ? 16 : 12;
    const projection = d3.geoNaturalEarth1().fitExtent([[worldPad, worldPad], [w - worldPad, h - worldPad]], land);
    const worldScale = projection.scale();
    const dataCoords = [
      ...(section.points || []).map(p => [p.lon, p.lat]),
      ...(section.routes || []).flatMap(r => [r.from, r.to]),
    ];
    const coordinates = dataCoords.length ? dataCoords : (section.center ? [section.center] : []);
    if (!coordinates.length) return projection;
    const longitude = coordinates.map(pair => pair[0]), latitude = coordinates.map(pair => pair[1]);
    const west = Math.min(...longitude), east = Math.max(...longitude);
    const south = Math.min(...latitude), north = Math.max(...latitude);
    if (east - west > 80 || north - south > 50) return projection;
    const isTightRegion = (east - west) <= 25 && (north - south) <= 15;
    const lonPad = Math.max(1.5, (east - west) * (compact ? .28 : isTightRegion ? .22 : .16));
    const latPad = Math.max(1.5, (north - south) * (compact ? .30 : isTightRegion ? .26 : .16));
    const focus = {type: 'MultiPoint', coordinates: [
      [Math.max(-180, west - lonPad), Math.max(-85, south - latPad)],
      [Math.min(180, east + lonPad), Math.min(85, north + latPad)],
    ]};
    const padX = compact ? Math.round(Math.min(48, Math.max(28, w * .12))) : (isTightRegion ? 42 : 28);
    const padY = compact ? Math.round(Math.min(42, Math.max(26, h * .11))) : (isTightRegion ? 36 : 24);
    projection.fitExtent([[padX, padY], [w - padX, h - padY]], focus);
    if (projection.scale() > worldScale * 24) {
      projection.scale(worldScale * 24);
      const center = [(west + east) / 2, (south + north) / 2], point = projection(center), shift = projection.translate();
      projection.translate([shift[0] + w / 2 - point[0], shift[1] + h / 2 - point[1]]);
    }
    return projection;
  };
  function prepareD3Routes(routes, projection) {
    const groups = new Map();
    const pairKey = r => {
      const a = r.from[0].toFixed(3) + ',' + r.from[1].toFixed(3);
      const b = r.to[0].toFixed(3) + ',' + r.to[1].toFixed(3);
      return a < b ? a + '|' + b : b + '|' + a;
    };
    for (const r of routes) {
      const key = pairKey(r);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(r);
    }
    return routes.map(r => {
      const siblings = groups.get(pairKey(r));
      if (siblings.length <= 1) return {...r};
      // A route over the antimeridian keeps the clipped geographic path: a flat curve would cross the whole map.
      if (Math.abs(r.to[0] - r.from[0]) > 180) return {...r};
      const rank = siblings.indexOf(r);
      const p1 = projection(r.from), p2 = projection(r.to);
      if (!p1 || !p2) return {...r};
      const dx = p2[0] - p1[0], dy = p2[1] - p1[1], len = Math.hypot(dx, dy);
      if (len < 6) return {...r};
      const dir = (r.from[0] < r.to[0] || (r.from[0] === r.to[0] && r.from[1] <= r.to[1])) ? 1 : -1;
      const nx = (-dy / len) * dir, ny = (dx / len) * dir;
      const offset = (rank - (siblings.length - 1) / 2) * Math.min(26, Math.max(14, len * .22));
      const ctrl = [(p1[0] + p2[0]) / 2 + nx * offset, (p1[1] + p2[1]) / 2 + ny * offset];
      const mid = [.25 * p1[0] + .5 * ctrl[0] + .25 * p2[0], .25 * p1[1] + .5 * ctrl[1] + .25 * p2[1]];
      return {...r, _curve: {p1, ctrl, p2, mid, normal: [nx, ny]}};
    });
  }
  async function drawGeography(node, section, cleanup) {
    const land = await geography();
    const points = section.points || [], routes = section.routes || [];
    for (const p of points) coordinate([p.lon, p.lat]);
    for (const r of routes) { coordinate(r.from); coordinate(r.to); }
    if (!node.isConnected) return;
    if (section.type === 'globe') {
      await load('globe'); if (!node.isConnected) return;
      node.replaceChildren();
      const globe = Globe({animateIn: false})(node).width(node.clientWidth).height(node.clientHeight)
        .backgroundColor('#101923').showAtmosphere(false).globeImageUrl(null).bumpImageUrl(null)
        .polygonsData(land.features).polygonCapColor(() => '#29445a').polygonSideColor(() => '#182b3b')
        .polygonStrokeColor(() => '#6d8b9f').polygonAltitude(.002)
        .pointsData(points).pointLat(p => p.lat).pointLng(p => p.lon).pointRadius(.7).pointAltitude(.02)
        .pointColor(p => p.color || '#f0bc62').pointLabel(p => escape(p.label || p.name))
        .labelsData([])
        .arcsData(routes).arcStartLat(r => r.from[1]).arcStartLng(r => r.from[0])
        .arcEndLat(r => r.to[1]).arcEndLng(r => r.to[0]).arcColor(r => r.color || '#83b6f5')
        .arcStroke(.45).arcLabel(r => escape(r.label || ''));
      const focus=points.length?points:routes.flatMap(route=>[route.from,route.to].map(pair=>({lon:pair[0],lat:pair[1]})));
      const center=section.center||window.CoworkGeoCenter?.(focus);
      if (center) { coordinate(center); globe.pointOfView({lng: center[0], lat: center[1], altitude: 2.2}, 0); }
      const observer = new ResizeObserver(() => globe.width(node.clientWidth).height(node.clientHeight));
      observer.observe(node); cleanup.push(() => {observer.disconnect(); globe._destructor();});
      CoworkGlobeLabels(node,globe,points,cleanup,routes);
      CoworkGeoMotion(node,section,globe);
    } else if (section.library === 'echarts') {
      await load('echarts'); if (!node.isConnected) return;
      echarts.registerMap('cowork-world', land);
      await drawChart(node, {option: {geo: {map: 'cowork-world', roam: true, itemStyle: {areaColor:'#233b50',borderColor:'#728a9b'}, label:{show:false}},
        tooltip: {formatter: p => escape(p.data?.displayLabel || (typeof p.data?.label==='string'?p.data.label:p.name) || '')}, series: [
          {type:'scatter',coordinateSystem:'geo',data:points.map(p=>({name:p.name,displayLabel:p.label,value:[p.lon,p.lat],
            itemStyle:{color:p.color||'#f0bc62'},label:{show:!!p.label,formatter:()=>cleanFloatNoise(String(p.label)),position:'right',color:'#e6edf3',textBorderColor:'#101923',textBorderWidth:3}})),
            symbolSize:9,labelLayout:{hideOverlap:true}},
          {type:'lines',coordinateSystem:'geo',data:routes.map(r=>{const lbl=formatRouteDisplay(r);return {coords:[r.from,r.to],displayLabel:lbl,lineStyle:{color:r.color||'#83b6f5'},
            ...(lbl?{label:{show:true,formatter:()=>lbl,position:'middle',color:'#d8ecff',fontSize:10,textBorderColor:'#101923',textBorderWidth:3}}:{})};}),
            labelLayout:{hideOverlap:true},lineStyle:{color:'#83b6f5',width:2,opacity:.85},
            effect:{show:!!section.routeMotion&&!matchMedia('(prefers-reduced-motion: reduce)').matches,
              constantSpeed:24,symbol:'circle',symbolSize:5}}
        ]}}, cleanup);
    } else {
      node.replaceChildren();
      const w = node.clientWidth, h = node.clientHeight;
      const projection = CoworkMapProjection(section, land, w, h);
      const path = d3.geoPath(projection), svg = d3.select(node).append('svg').attr('viewBox', `0 0 ${w} ${h}`).attr('aria-label', section.title || '');
      const group = svg.append('g');
      const d3Routes = prepareD3Routes(routes, projection);
      group.selectAll('path.land').data(land.features).join('path').attr('class','land').attr('d',path).attr('fill','#233b50').attr('stroke','#647f93').attr('stroke-width',.55);
      group.selectAll('path.route').data(d3Routes).join('path').attr('class','route').attr('d',r=>r._curve
        ?`M${r._curve.p1[0]},${r._curve.p1[1]}Q${r._curve.ctrl[0]},${r._curve.ctrl[1]} ${r._curve.p2[0]},${r._curve.p2[1]}`
        :path({type:'LineString',coordinates:[r.from,r.to]})).attr('fill','none').attr('stroke',r=>r.color||'#83b6f5').attr('stroke-opacity',.9).attr('stroke-width',r=>typeof r.width==='number'&&Number.isFinite(r.width)?Math.max(1.5,Math.min(8,r.width)):(w<520?1.9:2.3)).append('title').text(r=>formatRouteDisplay(r));
      group.selectAll('circle').data(points).join('circle').attr('cx',p=>projection([p.lon,p.lat])[0]).attr('cy',p=>projection([p.lon,p.lat])[1]).attr('r',4).attr('fill',p=>p.color||'#f0bc62').append('title').text(p=>p.label||p.name||'');
      CoworkMapLabels(group,points,projection,w,h,d3Routes);
      svg.call(d3.zoom().filter(event=>event.type!=='wheel'||event.ctrlKey).scaleExtent([1,8]).on('zoom',event=>group.attr('transform',event.transform)));
      CoworkGeoMotion(node,section);
    }
  }
  async function drawChart(node, section, cleanup) {
    await load('echarts'); if (!node.isConnected) return;
    const given = section.option || {};
    const seriesList = Array.isArray(given.series) ? given.series : given.series ? [given.series] : [];
    const geos = given.geo ? (Array.isArray(given.geo) ? given.geo : [given.geo]) : [];
    const geographicMaps = [...new Set([...geos.map(g => g.map), ...seriesList.filter(s => s.type === 'map').map(s => s.map)].filter(Boolean))];
    for (const name of geographicMaps) {
      if (echarts.getMap(name)) continue;
      if (!['world', 'world-map', 'cowork-world'].includes(name)) throw new Error('Unregistered map geometry ' + name + '. Use the map component or provide actual supported geography.');
      echarts.registerMap(name, await geography());
    }
    if (!node.isConnected) return;
    const compact = node.clientWidth < 600;
    const axisType = a => a?.type || (Array.isArray(a?.data) ? 'category' : 'value');
    const xAxes = given.xAxis ? (Array.isArray(given.xAxis) ? given.xAxis : [given.xAxis]) : [];
    const yAxes = given.yAxis ? (Array.isArray(given.yAxis) ? given.yAxis : [given.yAxis]) : [];
    const yCatCount = Math.max(0, ...yAxes.map(a => axisType(a) === 'category' && Array.isArray(a?.data) ? a.data.length : 0));
    const maxYLabelLen = Math.max(0, ...yAxes.flatMap(a => axisType(a) === 'category' && Array.isArray(a?.data)
      ? a.data.map(v => String(v && typeof v === 'object' ? (v.value ?? '') : (v ?? '')).length) : []));
    const hasRowSeries = seriesList.some(s => ['bar', 'heatmap', 'custom', 'pictorialBar'].includes(s?.type));
    const hasGraphOrSankey = seriesList.some(s => ['graph', 'sankey'].includes(s?.type));
    const curHeight = node.clientHeight || (compact ? 310 : 370);
    if (yCatCount > 0 && hasRowSeries) {
      const stacks = new Set(); let unstacked = 0;
      for (const s of seriesList) if (s?.type === 'bar') {if (s.stack) stacks.add(s.stack); else unstacked++;}
      const barsPerCat = Math.max(1, unstacked + stacks.size);
      const wrapMin = maxYLabelLen > (compact ? 14 : 24) ? (compact ? 38 : 34) : (compact ? 30 : 28);
      const rowPitch = Math.min(50, Math.max(wrapMin, (compact ? 16 : 14) + barsPerCat * 12));
      const neededH = Math.min(920, Math.round(yCatCount * rowPitch + (compact ? 140 : 130)));
      if (neededH > curHeight) node.style.height = neededH + 'px';
    } else if (hasGraphOrSankey) {
      const maxNodes = Math.max(0, ...seriesList.filter(s => ['graph', 'sankey'].includes(s?.type)).map(s => (s.data || s.nodes || []).length));
      if (maxNodes >= 8) {
        const neededH = Math.min(720, Math.max(compact ? 420 : 480, maxNodes * (compact ? 28 : 32) + 110));
        if (neededH > curHeight) node.style.height = neededH + 'px';
      }
    }
    node.replaceChildren();
    const chart = echarts.init(node, 'dark');
    const observer = new ResizeObserver(() => chart.resize()); observer.observe(node);
    cleanup.push(() => {observer.disconnect(); chart.dispose();});
    const base = {
      backgroundColor: 'transparent',
      color: ['#83b6f5', '#efbd67', '#86cdb5', '#cf9ada', '#ed8b8b', '#7ad1e6', '#f29f6d', '#a8d582'],
      animationDuration: 250,
      textStyle: {fontFamily: 'system-ui', color: '#d4dfe9'},
      legend: {type: 'scroll', bottom: 0, itemWidth: 12, itemHeight: 10, textStyle: {color: '#c9d6e3', fontSize: 12}, pageTextStyle: {color: '#9fb0c0'}},
    };
    const pureGraphOrSankey = seriesList.length > 0 && seriesList.every(s => (s?.type === 'graph' || s?.type === 'sankey') && s.coordinateSystem !== 'cartesian2d');
    const hasCartesian = !pureGraphOrSankey && (xAxes.length > 0 || yAxes.length > 0);
    const hasCatX = xAxes.some(a => axisType(a) === 'category');
    const hasBarSeries = seriesList.some(s => s?.type === 'bar');
    const defaultTrigger = hasCatX && !hasGraphOrSankey && !seriesList.some(s => ['custom', 'scatter', 'effectScatter', 'pie', 'heatmap'].includes(s?.type))
      ? 'axis' : 'item';
    const baseTooltip = {
      trigger: defaultTrigger,
      confine: true,
      backgroundColor: 'rgba(16, 25, 35, 0.96)',
      borderColor: '#3d4b5a',
      borderWidth: 1,
      textStyle: {color: '#e6edf3', fontSize: 12},
      ...(defaultTrigger === 'axis' ? {axisPointer: {type: hasBarSeries ? 'shadow' : 'line'}} : {}),
    };
    const givenLegend = given.legend;
    const namedSeriesCount = seriesList.filter(s => s?.name && !String(s.name).startsWith('series\u0000')).length;
    const hasPieOrFunnel = seriesList.some(s => ['pie', 'funnel'].includes(s?.type));
    const legendExplicitOff = givenLegend === false || (givenLegend && !Array.isArray(givenLegend) && givenLegend.show === false);
    const autoLegend = givenLegend == null && (namedSeriesCount > 1 || hasPieOrFunnel);
    const legendItems = (!Array.isArray(givenLegend) && Array.isArray(givenLegend?.data))
      ? givenLegend.data.length
      : namedSeriesCount;
    const hasLegend = !legendExplicitOff && (autoLegend || (givenLegend != null && (legendItems > 0 || Array.isArray(givenLegend) || givenLegend.show === true)));
    const legendAtBottom = hasLegend && !hasGraphOrSankey && (compact || (!Array.isArray(givenLegend) && givenLegend?.top == null));
    const hasXName = xAxes.some(a => typeof a?.name === 'string' && a.name.trim());
    const hasYName = yAxes.some(a => typeof a?.name === 'string' && a.name.trim());
    const hasTimeX = xAxes.some(a => axisType(a) === 'time');
    const maxXRotate = Math.max(0, ...xAxes.map(a => Math.abs(Number(a?.axisLabel?.rotate) || 0)));
    const maxXLabelLen = Math.max(0, ...xAxes.flatMap(a => Array.isArray(a?.data) ? a.data.map(v => String(v ?? '').length) : []));
    const hasRightBarLabel = yCatCount > 0 && seriesList.some(s => s?.type === 'bar' && s.label?.show && !['inside', 'insideLeft', 'insideRight'].includes(s.label.position));
    const effXLen = maxXLabelLen || 10;
    const xNameGap = maxXRotate >= 20
      ? Math.max(effXLen >= 8 ? 64 : 50, Math.round(32 + Math.min(48, Math.min(18, Math.max(6, effXLen)) * 5.6 * Math.sin((Math.min(90, maxXRotate) * Math.PI) / 180))))
      : 30;
    const minBottom = hasXName && legendAtBottom
      ? (maxXRotate >= 20 ? Math.max(114, xNameGap + 50) : (compact && legendItems >= 2 ? 96 : 84))
      : hasXName ? (maxXRotate >= 20 ? Math.max(84, xNameGap + 22) : 56)
      : legendAtBottom ? (compact && legendItems >= 2 ? 64 : 52) : 42;
    const minTop = hasYName ? 46 : (hasLegend && !legendAtBottom ? 44 : 30);
    const minRight = hasRightBarLabel ? (compact ? 56 : 64)
      : (hasTimeX || maxXLabelLen >= 8) ? (compact ? 42 : 48)
      : (compact ? 24 : 28);
    const axis = (a, vertical = false) => {
      if (!a) return a;
      const isCat = axisType(a) === 'category';
      const verticalWrap = vertical && isCat
        ? (compact
          ? {width: Math.max(108, Math.min(148, Math.round(node.clientWidth * .40))), overflow: 'break', lineHeight: 13, fontSize: 10, margin: 8, ...(yCatCount <= 18 ? {interval: 0} : {})}
          : (maxYLabelLen > 20
            ? {width: Math.min(260, Math.round(node.clientWidth * .28)), overflow: 'break', lineHeight: 14, margin: 10, ...(yCatCount <= 24 ? {interval: 0} : {})}
            : {margin: 10}))
        : {};
      return {
        ...a,
        nameLocation: vertical ? (a.inverse ? 'start' : 'end') : 'middle',
        nameGap: vertical ? Math.max(a.nameGap ?? 0, 12) : Math.max(a.nameGap ?? 0, xNameGap),
        ...(vertical ? {nameRotate: 0} : {}),
        nameTextStyle: {
          color: '#c9d6e3',
          fontSize: 11,
          ...a.nameTextStyle,
          ...(vertical ? {align: 'left', width: Math.max(120, node.clientWidth * .8), overflow: 'break', lineHeight: 14} : {}),
        },
        ...(compact && (axisType(a) === 'value' || axisType(a) === 'time') ? {splitNumber: 3} : {}),
        axisLabel: {color: '#b8c7d6', fontSize: 11, hideOverlap: true, ...a.axisLabel, ...verticalWrap},
        axisLine: {show: isCat || !vertical, ...a.axisLine, lineStyle: {color: '#3d4b5a', ...(a.axisLine?.lineStyle || {})}},
        axisTick: {...a.axisTick, lineStyle: {color: '#3d4b5a', ...(a.axisTick?.lineStyle || {})}},
        ...(!isCat ? {splitLine: {show: true, ...a.splitLine, lineStyle: {color: 'rgba(148,163,184,0.16)', type: 'dashed', ...(a.splitLine?.lineStyle || {})}}} : {}),
      };
    };
    const enhanceLabel = (lbl, isSankey = false) => {
      const next = {...lbl};
      if (!next.backgroundColor && next.position !== 'inside') {
        if (!next.color || isDarkColor(next.color)) next.color = '#e6edf3';
        if (next.textBorderColor === undefined) next.textBorderColor = '#0d1117';
        if (next.textBorderWidth === undefined) next.textBorderWidth = 2;
      }
      if (compact && next.width == null && next.overflow == null) {
        next.width = isSankey ? 88 : 96; next.overflow = 'truncate'; next.ellipsis = '…';
      }
      return next;
    };
    const enhanceSeries = s => {
      if (!s || typeof s !== 'object') return s;
      const out = {...s};
      // Never auto-hide explicit node or edge labels on graph/sankey diagrams: ECharts hideOverlap
      // silently drops node titles and edge flow quantities when paths cross.
      if (['bar', 'line', 'scatter', 'effectScatter', 'custom', 'lines'].includes(s.type) && out.labelLayout === undefined) {
        out.labelLayout = {hideOverlap: true};
      }
      if (s.type === 'bar' && out.barMaxWidth === undefined) out.barMaxWidth = 44;
      if (s.type === 'custom' && out.encode == null && Array.isArray(out.data) && out.data.length && (hasTimeX || xAxes.some(a => axisType(a) === 'value'))) {
        const d0 = out.data[0];
        const arr = Array.isArray(d0) ? d0 : (d0 && Array.isArray(d0.value) ? d0.value : null);
        if (arr && arr.length >= 3 && typeof arr[0] === 'number' && typeof arr[1] === 'number' && arr[1] > arr[0]) {
          out.encode = {x: [0, 1], y: 2};
        }
      }
      if (s.type === 'graph' || s.type === 'sankey') {
        const isSankey = s.type === 'sankey';
        if (!out.emphasis) out.emphasis = {focus: 'adjacency'};
        else if (out.emphasis.focus === undefined) out.emphasis = {...out.emphasis, focus: 'adjacency'};
        if (!out.blur) out.blur = {itemStyle: {opacity: .2}, lineStyle: {opacity: .1}, label: {opacity: .25}, edgeLabel: {opacity: .1}};
        out.label = enhanceLabel(out.label, isSankey);
        if (!isSankey) {
          const isRectSym = sym => sym === 'rect' || sym === 'roundRect';
          // Compute geometry-safe symbol bounds for fixed-layout multi-tier graphs so phone/narrow
          // viewports never balloon node boxes into overlapping columns or stretch circles into ovals.
          const rawNodes = Array.isArray(out.data) ? out.data : Array.isArray(out.nodes) ? out.nodes : [];
          const xs = rawNodes.map(n => n && typeof n === 'object' ? Number(n.x) : NaN).filter(Number.isFinite);
          const ys = rawNodes.map(n => n && typeof n === 'object' ? Number(n.y) : NaN).filter(Number.isFinite);
          const isFixedLayout = (out.layout === 'none' || out.layout === undefined) && xs.length >= 2;
          if (isFixedLayout) {
            const colCounts = new Map();
            const minX = Math.min(...xs), maxX = Math.max(...xs), spanX = Math.max(1, maxX - minX);
            const hasYs = ys.length >= 2;
            const minY = hasYs ? Math.min(...ys) : 0, maxY = hasYs ? Math.max(...ys) : 1;
            const spanY = Math.max(1, maxY - minY);
            for (const xVal of xs) {
              const bucket = Math.round(((xVal - minX) / spanX) * 12);
              colCounts.set(bucket, (colCounts.get(bucket) || 0) + 1);
            }
            const nCols = Math.max(1, colCounts.size);
            const maxPerCol = Math.max(1, ...colCounts.values());
            const availW = Math.max(220, (node.clientWidth || (compact ? 340 : 900)) * (compact ? 0.66 : 0.72));
            const availH = Math.max(280, (node.clientHeight || curHeight) * 0.80);
            const targetSpanY = hasYs ? spanX * (availH / availW) : spanY;
            const maxSymW = Math.max(36, Math.floor((availW / nCols) * (compact ? 0.68 : 0.60)));
            const maxSymH = Math.max(18, Math.floor((availH / maxPerCol) * (compact ? 0.64 : 0.60)));
            const clampSym = (sz, sym) => {
              if (typeof sz === 'function') {
                return (...args) => clampSym(sz(...args), sym);
              }
              if (Array.isArray(sz) && sz.length >= 2) {
                if (!isRectSym(sym)) return Math.min(Number(sz[0]) || maxSymH, Number(sz[1]) || maxSymH, maxSymW, maxSymH);
                return [Math.min(Number(sz[0]) || maxSymW, maxSymW), Math.min(Number(sz[1]) || maxSymH, maxSymH)];
              }
              if (typeof sz === 'number' && Number.isFinite(sz)) {
                return Math.min(sz, maxSymW, maxSymH);
              }
              if (!compact) return sz;
              return isRectSym(sym) ? [Math.min(72, maxSymW), Math.min(24, maxSymH)] : Math.min(26, maxSymW, maxSymH);
            };
            if (out.symbolSize !== undefined || compact) out.symbolSize = clampSym(out.symbolSize, out.symbol);
            for (const key of ['data', 'nodes']) {
              if (Array.isArray(out[key])) {
                out[key] = out[key].map(item => {
                  if (!item || typeof item !== 'object') return item;
                  const nextItem = {...item};
                  // Match coordinate aspect ratio to viewport aspect ratio so ECharts scales uniformly
                  // (circles stay round and text stays unwarped on phone and desktop).
                  if (hasYs && Number.isFinite(Number(nextItem.y))) {
                    nextItem.y = minY + ((Number(nextItem.y) - minY) / spanY) * targetSpanY;
                  }
                  if (nextItem.symbolSize !== undefined) nextItem.symbolSize = clampSym(nextItem.symbolSize, nextItem.symbol ?? out.symbol);
                  if (nextItem.label && typeof nextItem.label === 'object' && !Array.isArray(nextItem.label) && !nextItem.label.backgroundColor && nextItem.label.position !== 'inside' && isDarkColor(nextItem.label.color)) {
                    nextItem.label = {...nextItem.label, color: '#e6edf3'};
                  }
                  return nextItem;
                });
              }
            }
            if (out.left === undefined) out.left = compact ? '14%' : '12%';
            if (out.right === undefined) out.right = compact ? '14%' : '12%';
            if (out.top === undefined) out.top = compact ? '12%' : '10%';
            if (out.bottom === undefined) out.bottom = compact ? '12%' : '10%';
            const maxNodeNameLen = Math.max(0, ...rawNodes.map(n => String(n?.name || '').length));
            if (!isRectSym(out.symbol) && out.label?.position === 'inside' && maxNodeNameLen > 6) {
              out.label = {...out.label, position: 'top', distance: 6};
            }
            if (compact) {
              out.label = {
                ...out.label,
                fontSize: Math.min(Number(out.label?.fontSize) || 10, 9),
                width: Math.max(48, maxSymW),
                overflow: 'truncate',
                ellipsis: '…',
              };
            }
          } else {
            if (out.layout === 'force') {
              out.force = {
                layoutAnimation: false,
                repulsion: compact ? 180 : 340,
                edgeLength: compact ? [60, 110] : [95, 165],
                gravity: 0.08,
                ...(out.force || {}),
              };
            }
            for (const key of ['data', 'nodes']) {
              if (Array.isArray(out[key])) {
                out[key] = out[key].map(item => item && typeof item === 'object' && item.label && !item.label.backgroundColor && item.label.position !== 'inside' && isDarkColor(item.label.color)
                  ? {...item, label: {...item.label, color: '#e6edf3'}} : item);
              }
            }
          }
          if (!out.lineStyle) out.lineStyle = {curveness: 0.08};
          else if (out.lineStyle.curveness === undefined) out.lineStyle = {...out.lineStyle, curveness: 0.08};
          // Stagger default edge curveness across multi-edge sources so crossing/parallel edge labels separate cleanly.
          for (const eKey of ['links', 'edges']) {
            if (Array.isArray(out[eKey]) && out[eKey].length > 1) {
              const bySrc = new Map();
              for (const edge of out[eKey]) {
                if (!edge || typeof edge !== 'object') continue;
                const sk = String(edge.source ?? '');
                if (!bySrc.has(sk)) bySrc.set(sk, []);
                bySrc.get(sk).push(edge);
              }
              out[eKey] = out[eKey].map(edge => {
                if (!edge || typeof edge !== 'object' || edge.lineStyle?.curveness !== undefined) return edge;
                const group = bySrc.get(String(edge.source ?? '')) || [];
                if (group.length <= 1) return edge;
                const idx = group.indexOf(edge);
                const sign = idx % 2 === 0 ? 1 : -1;
                const mag = (6 + (Math.floor(idx / 2) % 3) * 8) / 100;
                return {...edge, lineStyle: {...(edge.lineStyle || {}), curveness: sign * mag}};
              });
            }
          }
        } else {
          for (const key of ['data', 'nodes']) {
            if (Array.isArray(out[key])) {
              out[key] = out[key].map(item => item && typeof item === 'object' && item.label && !item.label.backgroundColor && item.label.position !== 'inside' && isDarkColor(item.label.color)
                ? {...item, label: {...item.label, color: '#e6edf3'}} : item);
            }
          }
        }
        if (out.edgeLabel?.show) {
          const elbl = {...out.edgeLabel};
          if (!elbl.backgroundColor) {
            elbl.backgroundColor = 'rgba(13, 17, 23, 0.88)';
            if (elbl.padding === undefined) elbl.padding = [1, 4];
            if (elbl.borderRadius === undefined) elbl.borderRadius = 3;
          }
          if (!elbl.color || isDarkColor(elbl.color)) elbl.color = '#e6edf3';
          if (compact && (elbl.fontSize == null || elbl.fontSize > 9.5)) elbl.fontSize = 9.5;
          else if (!compact && (elbl.fontSize == null || elbl.fontSize < 11)) elbl.fontSize = 11;
          const safeEdgeText = params => {
            const d = params?.data;
            if (!d || typeof d !== 'object') return d == null ? '' : cleanFloatNoise(String(d));
            if (typeof d.displayLabel === 'string') return cleanFloatNoise(d.displayLabel);
            if (typeof d.label === 'string') return cleanFloatNoise(d.label);
            if (typeof d.value === 'number') return CoworkNumber(d.value);
            if (typeof d.value === 'string') return cleanFloatNoise(d.value);
            return '';
          };
          if (typeof elbl.formatter === 'function') {
            const origFmt = elbl.formatter;
            elbl.formatter = params => {
              const res = origFmt(params);
              if (res == null) return '';
              if (typeof res === 'object') return safeEdgeText(params);
              const str = String(res);
              return str === '[object Object]' ? safeEdgeText(params) : cleanFloatNoise(str);
            };
          } else if (elbl.formatter === undefined) {
            elbl.formatter = safeEdgeText;
          }
          out.edgeLabel = elbl;
        }
        if (isSankey) {
          if (out.left === undefined) out.left = compact ? 10 : 16;
          if (out.right === undefined) out.right = compact ? '28%' : '18%';
          else if (typeof out.right === 'number' && out.right < (compact ? 72 : 96) && out.label?.position !== 'left' && out.label?.position !== 'inside') out.right = compact ? 84 : 110;
          if (out.top === undefined) out.top = hasLegend ? 42 : 18;
          if (out.bottom === undefined) out.bottom = 20;
        } else {
          const insideLbl = out.label?.position === 'inside';
          if (out.left === undefined) out.left = insideLbl ? (compact ? '5%' : '6%') : (compact ? '18%' : '15%');
          if (out.right === undefined) out.right = insideLbl ? (compact ? '5%' : '6%') : (compact ? '18%' : '15%');
          if (out.top === undefined) out.top = hasLegend ? (compact ? 44 : 46) : '8%';
          if (out.bottom === undefined) out.bottom = '8%';
          if (!out.labelLayout) out.labelLayout = {hideOverlap: true};
          // Separate crossing edge midpoints per source/target fan so adjacent edge labels do not stack.
          // Compute curveness arithmetically rather than with a float-pair array literal.
          const lk = Array.isArray(out.links) ? 'links' : Array.isArray(out.edges) ? 'edges' : null;
          if (lk && Array.isArray(out[lk])) {
            const fanCount = new Map();
            const densePhone = compact && out[lk].length >= 14;
            out[lk] = out[lk].map((link, li) => {
              if (!link || typeof link !== 'object') return link;
              const srcKey = String(link.source ?? '');
              const rank = fanCount.get(srcKey) || 0;
              fanCount.set(srcKey, rank + 1);
              const nextLink = {...link};
              if (nextLink.lineStyle?.curveness === undefined && out.edgeLabel?.show) {
                const step = 0.07 + 0.075 * ((rank + (li % 3)) % 4);
                const curve = (rank + li) % 2 === 0 ? step : -step;
                nextLink.lineStyle = {...nextLink.lineStyle, curveness: curve};
              }
              if (densePhone && out.edgeLabel?.show && !nextLink.label?.show) {
                const hasVal = typeof nextLink.value === 'number' && Number.isFinite(nextLink.value) && nextLink.value > 0;
                if (!hasVal) nextLink.label = {show: false};
              }
              return nextLink;
            });
          }
        }
      }
      return out;
    };
    const givenGrid = given.grid && !Array.isArray(given.grid) ? given.grid : {};
    const minLeft = compact ? 14 : 20;
    const mergedGrid = {
      left: minLeft, right: minRight, top: 48, bottom: 58,
      ...givenGrid,
      containLabel: true,
      left: typeof givenGrid.left === 'number'
        ? (compact ? Math.max(minLeft, Math.min(givenGrid.left, 18)) : Math.max(minLeft, givenGrid.left))
        : (givenGrid.left ?? minLeft),
      top: typeof givenGrid.top === 'number' ? Math.max(givenGrid.top, minTop) : (givenGrid.top ?? minTop),
      bottom: typeof givenGrid.bottom === 'number' ? Math.max(givenGrid.bottom, minBottom) : (givenGrid.bottom ?? minBottom),
      right: typeof givenGrid.right === 'number' ? Math.max(givenGrid.right, minRight) : (givenGrid.right ?? minRight),
    };
    const option = {
      ...base,
      ...given,
      textStyle: {...base.textStyle, ...(given.textStyle && typeof given.textStyle === 'object' ? given.textStyle : {})},
    };
    if (hasCartesian || given.grid != null) {
      option.grid = Array.isArray(given.grid)
        ? given.grid.map(g => (g && typeof g === 'object' ? {containLabel: true, ...g} : g))
        : mergedGrid;
    }
    const givenTooltip = given.tooltip;
    if (givenTooltip === false) {
      option.tooltip = {show: false};
    } else if (givenTooltip == null) {
      option.tooltip = baseTooltip;
    } else if (typeof givenTooltip === 'object' && !Array.isArray(givenTooltip)) {
      const trig = givenTooltip.trigger ?? defaultTrigger;
      option.tooltip = {
        ...baseTooltip,
        ...givenTooltip,
        trigger: trig,
        ...(trig === 'item' && givenTooltip.axisPointer == null ? {axisPointer: undefined} : {}),
        textStyle: {...baseTooltip.textStyle, ...(givenTooltip.textStyle || {})},
      };
    }
    if (!Array.isArray(givenLegend)) {
      if (!hasLegend) {
        option.legend = {show: false};
      } else {
        const legendObj = givenLegend && typeof givenLegend === 'object' ? givenLegend : {};
        const legendType = (compact && legendItems > 0 && legendItems <= 4) ? 'plain' : (legendObj.type || 'scroll');
        const graphLegendPos = hasGraphOrSankey ? {top: 0, bottom: null, orient: 'horizontal'} : {};
        option.legend = compact
          ? {...base.legend, ...legendObj, textStyle: {...base.legend.textStyle, ...(legendObj.textStyle || {})}, type: legendType, top: hasGraphOrSankey ? 0 : null, bottom: hasGraphOrSankey ? null : 0, orient: 'horizontal'}
          : {...base.legend, ...legendObj, ...graphLegendPos, textStyle: {...base.legend.textStyle, ...(legendObj.textStyle || {})}};
      }
    }
    if (pureGraphOrSankey) {
      delete option.xAxis;
      delete option.yAxis;
      delete option.grid;
    } else {
      if (given.xAxis) option.xAxis = Array.isArray(given.xAxis) ? given.xAxis.map(a => axis(a, false)) : axis(given.xAxis, false);
      if (given.yAxis) option.yAxis = Array.isArray(given.yAxis) ? given.yAxis.map(a => axis(a, true)) : axis(given.yAxis, true);
    }
    if (given.series) option.series = Array.isArray(given.series) ? seriesList.map(enhanceSeries) : enhanceSeries(given.series);
    chart.setOption(option);
    if (hasGraphOrSankey && typeof chart.on === 'function') {
      const origSeries = Array.isArray(option.series) ? option.series : option.series ? [option.series] : [];
      const langKey = (document.documentElement.lang || 'en').split('-')[0];
      const focusBar = el('div', null, 'graph-focus');
      focusBar.setAttribute('aria-live', 'polite');
      const primaryIdx = origSeries.findIndex(s => s && (s.type === 'graph' || s.type === 'sankey'));
      const primarySeries = primaryIdx >= 0 ? origSeries[primaryIdx] : null;
      const primaryNodes = primarySeries ? (Array.isArray(primarySeries.data) ? primarySeries.data : primarySeries.nodes || []) : [];
      const focusSelect = el('select');
      focusSelect.setAttribute('aria-label', focusWords[langKey] || focusWords.en);
      const allOpt = el('option', `${focusWords[langKey] || focusWords.en}: ${allWords[langKey] || allWords.en}`);
      allOpt.value = '';
      focusSelect.append(allOpt);
      primaryNodes.forEach((item, ni) => {
        const lbl = (item && typeof item === 'object' ? (item.displayName ?? item.name ?? item.id) : item);
        if (lbl == null || String(lbl).trim() === '') return;
        const opt = el('option', String(lbl));
        opt.value = String(ni);
        focusSelect.append(opt);
      });
      const nextBtn = el('button', nextNodeWords[langKey] || nextNodeWords.en);
      nextBtn.type = 'button';
      const focusText = el('span', ''), resetBtn = el('button', resetWords[langKey] || resetWords.en);
      resetBtn.type = 'button'; resetBtn.hidden = true;
      if (primaryNodes.length) focusBar.append(focusSelect, nextBtn);
      else focusBar.hidden = true;
      focusBar.append(focusText, resetBtn);
      node.after(focusBar); cleanup.push(() => focusBar.remove());
      let locked = null;
      const nodeIds = (item, idx) => {
        const ids = [String(idx)];
        if (item && typeof item === 'object') {
          if (item.id != null) ids.push(String(item.id));
          if (item.name != null) ids.push(String(item.name));
        } else if (item != null) ids.push(String(item));
        return ids;
      };
      const primaryLinks = primarySeries ? (Array.isArray(primarySeries.links) ? primarySeries.links : primarySeries.edges || []) : [];
      const focusOrder = primaryNodes.map((item, ni) => {
        const ids = new Set(nodeIds(item, ni));
        let deg = 0;
        for (const lk of primaryLinks) {
          if (lk && typeof lk === 'object' && (ids.has(String(lk.source ?? '')) || ids.has(String(lk.target ?? '')))) deg++;
        }
        return {ni, deg};
      }).sort((a, b) => b.deg - a.deg || a.ni - b.ni).map(e => e.ni);
      let focusCursor = -1;
      const isPlainObj = v => v != null && typeof v === 'object' && !Array.isArray(v);
      const restoreSeries = prevIdx => {
        const s = origSeries[prevIdx];
        if (s && (s.type === 'graph' || s.type === 'sankey')) {
          const nk = Array.isArray(s.data) ? 'data' : 'nodes';
          const lk = Array.isArray(s.links) ? 'links' : 'edges';
          const restoredNodes = (s[nk] || []).map(item => (item && typeof item === 'object') ? {
            ...item,
            itemStyle: {...item.itemStyle, opacity: item.itemStyle?.opacity ?? 1, borderColor: item.itemStyle?.borderColor, borderWidth: item.itemStyle?.borderWidth ?? 0},
            ...(isPlainObj(item.label) ? {label: {...item.label, opacity: item.label.opacity ?? 1}} : {}),
          } : item);
          const restoredLinks = (s[lk] || []).map(link => (link && typeof link === 'object') ? {
            ...link,
            lineStyle: {...link.lineStyle, opacity: link.lineStyle?.opacity ?? (s.lineStyle?.opacity ?? (s.type === 'sankey' ? .35 : .65))},
            ...(isPlainObj(link.label) ? {label: {...link.label, opacity: link.label.opacity ?? 1}} : {}),
          } : link);
          chart.setOption({series: origSeries.map((_, idx) => idx === prevIdx ? {[nk]: restoredNodes, [lk]: restoredLinks} : {})});
        }
      };
      const applyGraphFocus = sel => {
        if (!sel) {
          focusSelect.value = '';
          focusText.replaceChildren();
          resetBtn.hidden = true;
          if (!locked) return;
          const prevIdx = locked.seriesIndex;
          locked = null;
          if (!primaryNodes.length) focusBar.hidden = true;
          restoreSeries(prevIdx);
          return;
        }
        const s = origSeries[sel.seriesIndex];
        if (!s || (s.type !== 'graph' && s.type !== 'sankey')) return;
        const nk = Array.isArray(s.data) ? 'data' : 'nodes';
        const lk = Array.isArray(s.links) ? 'links' : 'edges';
        const nodes = s[nk] || [], links = s[lk] || [];
        const target = nodes[sel.dataIndex];
        if (target === undefined) return;
        if (locked && locked.seriesIndex !== sel.seriesIndex) restoreSeries(locked.seriesIndex);
        locked = sel;
        const targetSet = new Set(nodeIds(target, sel.dataIndex));
        const activeKeys = new Set(targetSet);
        let incidentCount = 0;
        const incidentIdx = new Set();
        links.forEach((link, li) => {
          if (!link || typeof link !== 'object') return;
          const src = String(link.source ?? ''), dst = String(link.target ?? '');
          if (targetSet.has(src) || targetSet.has(dst)) {
            incidentIdx.add(li); incidentCount++;
            activeKeys.add(src); activeKeys.add(dst);
          }
        });
        const patchedNodes = nodes.map((item, ni) => {
          const isTarget = ni === sel.dataIndex;
          const isActive = isTarget || nodeIds(item, ni).some(id => activeKeys.has(id));
          const obj = item && typeof item === 'object' ? item : {name: String(item)};
          return {
            ...obj,
            itemStyle: {...obj.itemStyle, opacity: isActive ? (obj.itemStyle?.opacity ?? 1) : .16, ...(isTarget ? {borderColor: '#ffffff', borderWidth: 2} : {borderColor: obj.itemStyle?.borderColor, borderWidth: obj.itemStyle?.borderWidth ?? 0})},
            ...(isPlainObj(obj.label) ? {label: {...obj.label, opacity: isActive ? (obj.label.opacity ?? 1) : .22}} : {}),
          };
        });
        const patchedLinks = links.map((link, li) => {
          if (!link || typeof link !== 'object') return link;
          const isActive = incidentIdx.has(li);
          return {
            ...link,
            lineStyle: {...link.lineStyle, opacity: isActive ? .95 : .08},
            // Only adjust opacity on existing plain-object label configs; never synthesize a label
            // object or spread a string label (which breaks formatter `p.data.label` into '[object Object]').
            ...(isPlainObj(link.label) ? {label: {...link.label, opacity: isActive ? (link.label.opacity ?? 1) : .08}} : {}),
          };
        });
        chart.setOption({series: origSeries.map((_, idx) => idx === sel.seriesIndex ? {[nk]: patchedNodes, [lk]: patchedLinks} : {})});
        const label = (target && typeof target === 'object' ? (target.displayName ?? target.name ?? target.id) : target) ?? sel.name ?? '';
        if (sel.seriesIndex === primaryIdx) {
          focusSelect.value = String(sel.dataIndex);
          const pos = focusOrder.indexOf(sel.dataIndex);
          if (pos >= 0) focusCursor = pos;
        }
        focusText.replaceChildren(el('strong', String(label)), document.createTextNode(` · ${incidentCount}`));
        resetBtn.hidden = false;
        focusBar.hidden = false;
      };
      focusSelect.onchange = () => {
        if (focusSelect.value === '') { focusCursor = -1; applyGraphFocus(null); }
        else {
          const di = Number(focusSelect.value);
          const item = primaryNodes[di];
          const nm = item && typeof item === 'object' ? (item.displayName ?? item.name ?? item.id ?? '') : String(item ?? '');
          applyGraphFocus({seriesIndex: primaryIdx, dataIndex: di, name: nm});
        }
      };
      nextBtn.onclick = () => {
        if (!focusOrder.length) return;
        focusCursor = (focusCursor + 1) % focusOrder.length;
        const di = focusOrder[focusCursor];
        const item = primaryNodes[di];
        const nm = item && typeof item === 'object' ? (item.displayName ?? item.name ?? item.id ?? '') : String(item ?? '');
        applyGraphFocus({seriesIndex: primaryIdx, dataIndex: di, name: nm});
      };
      resetBtn.onclick = () => { focusCursor = -1; applyGraphFocus(null); };
      const onChartClick = params => {
        if (!params || (params.seriesType !== 'graph' && params.seriesType !== 'sankey') || params.dataType !== 'node') return;
        if (locked && locked.seriesIndex === params.seriesIndex && locked.dataIndex === params.dataIndex) applyGraphFocus(null);
        else applyGraphFocus({seriesIndex: params.seriesIndex, dataIndex: params.dataIndex, name: params.name});
      };
      chart.on('click', onChartClick);
      cleanup.push(() => chart.off?.('click', onChartClick));
      const zr = chart.getZr?.();
      if (zr && typeof zr.on === 'function') {
        const onBlank = ev => {if (!ev?.target && locked) applyGraphFocus(null);};
        zr.on('click', onBlank);
        cleanup.push(() => zr.off?.('click', onBlank));
      }
    }
    if (geographicMaps.length) {
      for (const series of seriesList) if (series.coordinateSystem === 'geo') for (const item of series.data || []) {
        const pairs = series.type === 'lines' ? item.coords : [Array.isArray(item) ? item : item.value];
        for (const pair of pairs || []) if (Array.isArray(pair)) coordinate(pair.slice(0, 2));
      }
    }
    return chart;
  }
  function renderTableSection(section, s, index, config) {
    const allRows = Array.isArray(s.rows) ? s.rows : [];
    const columns = Array.isArray(s.columns) ? s.columns : [];
    if (!allRows.length) {section.append(el('p', config.emptyText || '—', 'empty')); return;}
    const filters = Array.isArray(s.filters) ? s.filters.filter(f => f && typeof f.key === 'string') : [];
    const detailSpec = s.rowDetails;
    const langKey = (document.documentElement.lang || 'en').split('-')[0];
    const ynPair = yesNoWords[langKey] || yesNoWords.en;
    const ynFlagCols = new Set();
    for (const c of columns) {
      if (c.format || c.unit) continue;
      const vals = allRows.map(r => r?.[c.key]).filter(v => v !== null && v !== undefined && v !== '');
      if (vals.length && vals.every(v => typeof v === 'string' && (v === 'Y' || v === 'N'))) ynFlagCols.add(c.key);
    }
    const fmtTableCell = (col, raw, row) => {
      if (col.format) return col.format(raw, row);
      if (ynFlagCols.has(col.key) && (raw === 'Y' || raw === 'N')) return raw === 'Y' ? ynPair[0] : ynPair[1];
      return CoworkNumber(raw, col.unit);
    };
    const active = Object.create(null);
    let countNode = null;
    if (filters.length) {
      const bar = el('div', null, 'table-filters');
      bar.setAttribute('role', 'region'); bar.setAttribute('aria-label', s.title || '');
      for (const [fi, f] of filters.entries()) {
        active[f.key] = f.value != null ? String(f.value) : '';
        const box = el('div', null, 'table-filter');
        const label = el('label', f.label || f.key); label.htmlFor = `table-filter-${index}-${fi}`;
        const select = el('select'); select.id = label.htmlFor;
        const allOpt = el('option', f.allLabel || allWords[langKey] || allWords.en); allOpt.value = ''; select.append(allOpt);
        const rawOpts = Array.isArray(f.options)
          ? f.options.map(o => o && typeof o === 'object' ? {value: String(o.value ?? ''), label: String(o.label ?? o.value ?? '')} : {value: String(o ?? ''), label: String(o ?? '')})
          : [...new Set(allRows.map(r => r[f.key]).filter(v => v !== null && v !== undefined && v !== '').map(v => String(v)))]
              .sort((a, b) => a.localeCompare(b, undefined, {numeric: true}))
              .map(v => ({value: v, label: v}));
        for (const opt of rawOpts) {
          const option = el('option', opt.label); option.value = opt.value; select.append(option);
        }
        select.value = active[f.key];
        select.onchange = () => {active[f.key] = select.value; renderRows();};
        box.append(label, select); bar.append(box);
      }
      countNode = el('span', '', 'table-count'); countNode.setAttribute('aria-live', 'polite');
      bar.append(countNode); section.append(bar);
    }
    const wrap = el('div', null, 'table-wrap'), table = el('table'), thead = el('thead'), headTr = el('tr'), tbody = el('tbody');
    table.id = 'table-' + index;
    wrap.style.setProperty('--table-width', columns.length * 104 + 'px'); wrap.tabIndex = 0; wrap.setAttribute('role', 'region'); wrap.setAttribute('aria-label', s.title || '');
    for (const c of columns) headTr.append(el('th', c.label));
    thead.append(headTr); table.append(thead, tbody); wrap.append(table);
    const emptyNote = el('p', config.emptyText || '—', 'empty'); emptyNote.hidden = true;
    section.append(wrap, emptyNote);
    const detailFieldsFor = row => {
      if (detailSpec && typeof detailSpec === 'object' && Array.isArray(detailSpec.fields) && detailSpec.fields.length) return detailSpec.fields;
      const seen = new Set(columns.map(c => c.key));
      const extras = Object.keys(row || {}).filter(k => k !== 'zeroReason' && !seen.has(k) && (row[k] == null || ['string', 'number', 'boolean'].includes(typeof row[k])))
        .map(k => ({key: k, label: k}));
      return [...columns, ...extras];
    };
    const getField = (row, key) => {
      if (!row || key == null) return undefined;
      if (Object.hasOwn(row, key)) return row[key];
      if (typeof key === 'string' && key.includes('.')) {
        let cur = row;
        for (const part of key.split('.')) {
          if (cur == null || typeof cur !== 'object') return undefined;
          cur = cur[part];
        }
        return cur;
      }
      return row[key];
    };
    const buildDetailRow = (row, detailId) => {
      const dtr = el('tr', null, 'row-detail-row'); dtr.id = detailId;
      const dtd = el('td', null, 'row-detail-cell'); dtd.colSpan = Math.max(1, columns.length);
      const panel = el('div', null, 'row-detail-panel'); panel.setAttribute('role', 'region');
      if (detailSpec && typeof detailSpec === 'object' && detailSpec.title != null) {
        let titleVal = null;
        try {
          titleVal = typeof detailSpec.title === 'function' ? detailSpec.title(row) : detailSpec.title;
        } catch (_err) {
          titleVal = null;
        }
        if (titleVal != null && String(titleVal).trim()) {
          panel.append(el('div', titleVal, 'row-detail-title'));
          panel.setAttribute('aria-label', String(titleVal));
        }
      }
      const dl = el('dl', null, 'row-detail-grid');
      for (const f of detailFieldsFor(row)) {
        const item = el('div', null, 'row-detail-item');
        const raw = getField(row, f.key);
        let val;
        if (f.format) {
          try { val = f.format(raw, row); } catch (_err) { val = CoworkNumber(raw, f.unit); }
        } else {
          val = fmtTableCell(f, raw, row);
        }
        item.append(el('dt', f.label || f.key), el('dd', val));
        dl.append(item);
      }
      panel.append(dl); dtd.append(panel); dtr.append(dtd);
      return dtr;
    };
    function renderRows() {
      const visible = filters.length
        ? allRows.filter(row => filters.every(f => !active[f.key] || String(row[f.key] ?? '') === active[f.key]))
        : allRows;
      if (countNode) countNode.textContent = visible.length === allRows.length ? String(allRows.length) : `${visible.length} / ${allRows.length}`;
      tbody.replaceChildren();
      if (!visible.length) {wrap.hidden = true; emptyNote.hidden = false; return;}
      wrap.hidden = false; emptyNote.hidden = true;
      for (const [ri, row] of visible.entries()) {
        const tr = el('tr', null, detailSpec ? 'row-expandable' : '');
        for (const [ci, c] of columns.entries()) {
          const td = el('td'); td.dataset.label = c.label;
          const raw = row[c.key], value = fmtTableCell(c, raw, row);
          if (detailSpec && ci === 0) {
            const holder = el('span', null, 'row-first-cell');
            const ind = el('span', null, 'row-indicator'); ind.setAttribute('aria-hidden', 'true');
            holder.append(ind, el('span', value)); td.append(holder);
          } else {
            td.append(el('span', value));
          }
          tr.append(td);
        }
        if (detailSpec) {
          tr.tabIndex = 0; tr.setAttribute('aria-expanded', 'false');
          let detailTr = null; const detailId = `detail-${index}-${ri}`;
          const toggle = () => {
            if (detailTr && detailTr.isConnected) {
              detailTr.remove(); detailTr = null;
              tr.setAttribute('aria-expanded', 'false'); tr.removeAttribute('aria-controls');
            } else {
              detailTr = buildDetailRow(row, detailId);
              tr.after(detailTr);
              tr.setAttribute('aria-expanded', 'true'); tr.setAttribute('aria-controls', detailId);
            }
          };
          tr.onclick = toggle;
          tr.onkeydown = event => {if (event.key === 'Enter' || event.key === ' ') {event.preventDefault(); toggle();}};
        }
        tbody.append(tr);
      }
    }
    renderRows();
  }
  function summary(parent, page, prefix) {
    if (page.lead) {
      const lead=el('section',null,'lead');lead.id=prefix+'-finding';tone(lead,page.lead.tone);lead.append(el('h2',page.lead.text));
      if(page.lead.value!==undefined)lead.append(el('strong',typeof page.lead.value==='number'?CoworkNumber(page.lead.value,page.lead.unit):page.lead.value,'lead-value'));
      if(page.lead.detail)lead.append(el('p',page.lead.detail));parent.append(lead);
    }
    if(page.metrics?.length){const strip=el('section',null,'metrics');strip.id=prefix+'-metrics';
      for(const m of page.metrics){const cell=el('div',null,'metric');cell.append(el('div',m.label,'metric-label'));const value=el('div',CoworkNumber(m.value,m.unit),'metric-value');tone(value,m.tone);cell.append(value);if(m.detail)cell.append(el('div',m.detail,'metric-detail'));strip.append(cell);}parent.append(strip);}
  }
  window.CoworkPage = async config => {
    if (!config || typeof config.title !== 'string') throw new Error('The page needs a title.');
    document.documentElement.lang = config.lang || document.documentElement.lang || 'en';
    document.title = config.title;
    const root = document.getElementById('cowork-page'); root.replaceChildren();
    const header = el('header'); header.id = 'page-header'; header.append(el('h1',config.title));
    if (config.subtitle) header.append(el('p',config.subtitle,'subtitle')); root.append(header);
    if (config.overview) summary(root, config.overview, 'overview');
    const selected = Object.create(null), openData = new Set(), controls = el('div',null,'controls'); controls.id = 'page-controls';
    const body = el('div'); body.id = 'page-content'; let version = 0, cleanup = [];
    function dispose(){cleanup.forEach(fn=>fn());cleanup=[];}
    function failed(error) {
      dispose();
      const message=el('p',config.errorText||error.message,'failure');message.setAttribute('role','alert');
      body.replaceChildren(message);console.error(error);
    }
    for (const control of config.controls || []) {
      selected[control.id] = control.value ?? control.options?.[0]?.value ?? '';
      const wrap = el('div',null,'control');
      if (control.type === 'tabs') {
        wrap.append(el('span',control.label)); const tabs = el('div',null,'tabs');
        for (const item of control.options) {
          const button = el('button',item.label); button.type='button';button.setAttribute('aria-pressed',String(item.value===selected[control.id]));
          button.onclick=()=>{selected[control.id]=item.value;for(const b of tabs.children)b.setAttribute('aria-pressed',String(b===button));update().catch(failed);};tabs.append(button);
        }
        wrap.append(tabs);
      } else {
        const label = el('label',control.label); label.htmlFor='control-'+control.id;
        const select = el('select'); select.id=label.htmlFor;
        for(const item of control.options){const option=el('option',item.label);option.value=item.value;select.append(option);}
        select.value=selected[control.id];select.onchange=()=>{selected[control.id]=select.value;update().catch(failed);};wrap.append(label,select);
      }
      controls.append(wrap);
    }
    if (controls.children.length) root.append(controls);
    root.append(body);
    async function update() {
      const current=++version;dispose();body.replaceChildren();
      try {
      const page = config.render ? config.render(CoworkSelection(selected)) : config;
      summary(body, page, 'page');
      for(const [index,s] of (page.sections||[]).entries()){
        const section=el('section',null,'section');section.id=s.id||'section-'+index;
        const head=el('div',null,'section-header');head.append(el('h2',s.title));if(s.caption)head.append(el('p',s.caption,'caption'));section.append(head);body.append(section);
        if(s.type==='text'){section.append(el('p',s.text,'text-block'));continue;}
        if(s.type==='table'){renderTableSection(section,s,index,config);continue;}
        if(s.type==='timeline'){
          const list=el('ol',null,'timeline');for(const item of s.items||[]){const li=el('li');li.append(el('time',item.time),el('h3',item.label));if(item.detail)li.append(el('p',item.detail));list.append(li);}section.append(list);continue;
        }
        const view=el('div',null,s.type==='chart'?'view':'view geo-view');section.append(view);
        view.setAttribute('aria-busy','true');view.append(el('p',config.loadingText||'…','loading'));
        let placed;
        try {
          let chart;
          if(s.type==='chart')chart=await drawChart(view,s,cleanup);
          else if(s.type==='map'||s.type==='globe'){placed=window.CoworkPlaces?CoworkPlaces(s):{section:s,unplaced:[]};await drawGeography(view,placed.section,cleanup);}
          else throw new Error('Unsupported section type: '+s.type);
          if(!view.isConnected||current!==version)return;
          if(!view.querySelector('canvas,svg'))throw new Error('The requested view did not draw.');
          view.setAttribute('aria-busy','false');
          if(chart&&window.CoworkChartData)CoworkChartData(chart,head,section,config,section.id,openData,cleanup);
          if(['map','globe'].includes(s.type)&&window.CoworkGeoLegend)CoworkGeoLegend(section,s);
          if(placed&&window.CoworkPlaceNotes)CoworkPlaceNotes(section,placed,config);
        } catch(error) {
          if(!view.isConnected||current!==version)return;
          const message=el('p',config.errorText||error.message,'failure');message.setAttribute('role','alert');
          view.replaceChildren(message);view.setAttribute('aria-busy','false');console.error(error);
        }
        if(current!==version)return;
      }
      } catch(error) {
        // A superseded render must not replace the currently selected view with its error.
        if(current===version)throw error;
      }
    }
    try{await update();}catch(error){dispose();throw error;}
  };
})();
