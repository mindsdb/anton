/* Explicit legends and requested geographic motion; source coordinates stay unchanged. */
(() => {
  window.CoworkGeoCenter = points => {
    if(!points.length)return undefined;
    let x=0,y=0,z=0;
    for(const point of points){const lat=point.lat*Math.PI/180,lon=point.lon*Math.PI/180;x+=Math.cos(lat)*Math.cos(lon);y+=Math.cos(lat)*Math.sin(lon);z+=Math.sin(lat);}
    if(Math.hypot(x,y,z)<1e-8)return [points[0].lon,points[0].lat];
    return [Math.atan2(y,x)*180/Math.PI,Math.atan2(z,Math.hypot(x,y))*180/Math.PI];
  };
  window.CoworkGeoLegend = (section, source) => {
    if (!source.legend?.length) return;
    const legend = document.createElement('ul'); legend.className = 'geo-legend';
    for (const item of source.legend) {
      if (typeof item.label !== 'string' || !CSS.supports('color', item.color)) {
        throw new TypeError('A geographic legend needs a text label and a valid color matching the plotted marks.');
      }
      const entry = document.createElement('li'), swatch = document.createElement('span'), label = document.createElement('span');
      swatch.className = 'legend-key'; swatch.style.backgroundColor = item.color; swatch.setAttribute('aria-hidden', 'true');
      label.textContent = item.label; entry.append(swatch, label); legend.append(entry);
    }
    section.append(legend);
  };
  const unplacedWords = {
    en: 'Not on the map (the place name has no single match)',
    es: 'Fuera del mapa (el nombre del lugar no tiene una única coincidencia)',
    fr: 'Absents de la carte (aucune correspondance unique pour le nom du lieu)',
    de: 'Nicht auf der Karte (kein eindeutiger Treffer für den Ortsnamen)',
    pt: 'Fora do mapa (o nome do local não tem uma única correspondência)',
    it: 'Fuori dalla mappa (il nome del luogo non ha una corrispondenza univoca)',
  };
  // Points and route ends may name a source place; the host resolved the unambiguous ones offline.
  window.CoworkPlaces = section => {
    const known = window.ARTIFACT_PLACES || {}, unplaced = [];
    let looked = false;
    const where = place => {
      looked = true;
      const hit = typeof place === 'string' && Object.hasOwn(known, place) ? known[place] : null;
      if (!hit) unplaced.push(String(place));
      return hit && [hit.lon, hit.lat];
    };
    const points = [];
    for (const point of section.points || []) {
      if (point.place == null || point.lat != null && point.lon != null) {points.push(point); continue;}
      const pair = where(point.place);
      if (pair) points.push({...point, lon: pair[0], lat: pair[1]});
    }
    const routes = [];
    for (const route of section.routes || []) {
      const [from, to] = [route.from, route.to].map(end => typeof end === 'string' ? where(end) : end);
      if (from && to) routes.push({...route, from, to});
    }
    return {section: {...section, points, routes}, unplaced: [...new Set(unplaced)], looked};
  };
  window.CoworkPlaceNotes = (section, placed, config) => {
    if (!placed.looked) return;
    const lang = (document.documentElement.lang || 'en').split('-')[0];
    if (placed.unplaced.length) {
      const note = document.createElement('p'); note.className = 'caption geo-unplaced';
      note.textContent = (config.unplacedText || unplacedWords[lang] || unplacedWords.en) + ': ' + placed.unplaced.join(', ');
      section.append(note);
    }
    const credit = document.createElement('p'); credit.className = 'caption geo-credit';
    credit.textContent = 'GeoNames (CC BY 4.0)'; section.append(credit);
  };
  window.CoworkGeoMotion = (node, source, globe) => {
    for (const name of ['routeMotion', 'autoRotate']) if (source[name] != null && typeof source[name] !== 'boolean') {
      throw new TypeError(name + ' must be a boolean.');
    }
    if (globe && source.routeMotion) throw new TypeError('Animated route flow uses the D3 map. A globe can use autoRotate for a turning geographic view.');
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    if (source.routeMotion) for (const path of node.querySelectorAll('path.route')) path.classList.add('route-motion');
    if (!globe) return;
    const controls = globe.controls(); controls.autoRotate = !!source.autoRotate;
    if (source.autoRotate) {
      const speed = source.rotationSpeed ?? .5;
      if (typeof speed !== 'number' || !Number.isFinite(speed) || Math.abs(speed) > 4) {
        throw new TypeError('Globe rotationSpeed must be a finite number between -4 and 4.');
      }
      controls.autoRotateSpeed = speed;
    }
  };
  const closestBoxPoint = (px, py, x, y, w, h = 14) => [
    Math.max(x - 2, Math.min(x + w + 2, px)),
    Math.max(y - h + 2, Math.min(y + 2, py)),
  ];
  function segmentsCross(ax, ay, bx, by, cx, cy, dx, dy) {
    if (Math.hypot(ax - cx, ay - cy) < 1 || Math.hypot(ax - dx, ay - dy) < 1 ||
        Math.hypot(bx - cx, by - cy) < 1 || Math.hypot(bx - dx, by - dy) < 1) return false;
    const cross = (ux, uy, vx, vy) => ux * vy - uy * vx;
    const d1 = cross(bx - ax, by - ay, cx - ax, cy - ay);
    const d2 = cross(bx - ax, by - ay, dx - ax, dy - ay);
    const d3 = cross(dx - cx, dy - cy, ax - cx, ay - cy);
    const d4 = cross(dx - cx, dy - cy, bx - cx, by - cy);
    return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
  }
  function segmentHitsBox(ax, ay, bx, by, x0, y0, x1, y1) {
    let t0 = 0, t1 = 1;
    const dx = bx - ax, dy = by - ay;
    const checks = [[-dx, ax - x0], [dx, x1 - ax], [-dy, ay - y0], [dy, y1 - ay]];
    for (const [p, q] of checks) {
      if (Math.abs(p) < 1e-9) {if (q < 0) return false;}
      else {
        const t = q / p;
        if (p < 0) {if (t > t1) return false; if (t > t0) t0 = t;}
        else {if (t < t0) return false; if (t < t1) t1 = t;}
      }
    }
    return t1 > t0 + 1e-4;
  }
  function boxOverlap(x, y, w, h, b) {
    const ox = Math.max(0, Math.min(x + w + 6, b.x + b.w + 6) - Math.max(x, b.x));
    if (!ox) return 0;
    const bh = b.h || 14;
    const oy = Math.max(0, (h + bh) / 2 + 2.5 - Math.abs((y - h / 2) - (b.y - bh / 2)));
    return ox * oy;
  }
  function fitCandidate(x, y, w, h, width, height, disk) {
    const minY = Math.max(14, h + 2), maxY = Math.max(minY, height - 8);
    if (!disk) {
      return {x: Math.max(8, Math.min(Math.max(8, width - w - 8), x)), y: Math.max(minY, Math.min(maxY, y))};
    }
    const cy = Math.max(minY, Math.min(maxY, y));
    const maxDy = Math.max(Math.abs((cy - h + 2) - disk.cy), Math.abs((cy + 2) - disk.cy));
    if (maxDy >= disk.r - 2) return null;
    const hc = Math.sqrt(Math.max(0, disk.r * disk.r - maxDy * maxDy));
    const minX = Math.max(8, disk.cx - hc + 2), maxX = Math.min(width - w - 8, disk.cx + hc - w - 2);
    if (minX > maxX) return null;
    return {x: Math.max(minX, Math.min(maxX, x)), y: cy};
  }
  function scoreCandidate(x, y, w, h, px, py, placed, markers, routeSegs, outward) {
    const [ax, ay] = closestBoxPoint(px, py, x, y, w, h);
    let overlap = 0;
    for (const b of placed) overlap += boxOverlap(x, y, w, h, b);
    let markerHits = 0;
    for (const [mx, my] of markers) {
      if (mx >= x - 6 && mx <= x + w + 6 && my >= y - h - 4 && my <= y + 6) markerHits++;
    }
    let crossings = 0;
    const leaderLen = Math.hypot(ax - px, ay - py);
    for (const b of placed) {
      if (leaderLen > 9 && b.leaderLen > 9 && segmentsCross(px, py, ax, ay, b.px, b.py, b.ax, b.ay)) crossings++;
      if (leaderLen > 9 && segmentHitsBox(px, py, ax, ay, b.x - 1, b.y - (b.h || 14) + 1, b.x + b.w + 1, b.y + 1)) crossings++;
      if (b.leaderLen > 9 && segmentHitsBox(b.px, b.py, b.ax, b.ay, x - 1, y - h + 1, x + w + 1, y + 1)) crossings++;
    }
    let routeHits = 0;
    for (const seg of routeSegs) {
      if (segmentHitsBox(seg[0], seg[1], seg[2], seg[3], x, y - h + 2, x + w, y + 2)) routeHits++;
    }
    const dist2 = (ax - px) ** 2 + (ay - py) ** 2;
    const align = outward ? -4 * (((ax - px) * outward[0] + (ay - py) * outward[1]) / (leaderLen + 1)) : 0;
    const score = overlap * 1e7 + markerHits * 5e5 + crossings * 2e5 + routeHits * 250 + dist2 + (leaderLen > 12 ? 20 : 0) + align;
    return {x, y, ax, ay, w, h, px, py, leaderLen, overlap, score};
  }
  function placeLabels(points, projection, width, height, measure, opts = {}) {
    const disk = opts.disk || null, routeSegs = opts.routeSegs || [];
    const projectedAll = points.map(point => {
      const p = projection([point.lon, point.lat]);
      return p && Number.isFinite(p[0]) && Number.isFinite(p[1]) ? {point, px: p[0], py: p[1]} : null;
    }).filter(Boolean);
    const markers = projectedAll.map(entry => [entry.px, entry.py]);
    const labeled = projectedAll.filter(entry => entry.point.label && String(entry.point.label).trim()).map(entry => {
      let crowd = 0, ox = 0, oy = 0;
      for (const other of projectedAll) {
        if (other === entry) continue;
        const dx = entry.px - other.px, dy = entry.py - other.py, d = Math.hypot(dx, dy);
        if (d < 90) {
          const wt = 1 / Math.max(8, d);
          crowd += wt;
          if (d > 1e-4) {ox += (dx / d) * wt; oy += (dy / d) * wt;}
        }
      }
      const olen = Math.hypot(ox, oy);
      return {...entry, w: measure(entry.point), crowd, outward: olen > 1e-4 ? [ox / olen, oy / olen] : null};
    });
    const order = [...labeled].sort((a, b) => b.crowd - a.crowd);
    const placed = [...(opts.occupied || [])];
    const results = new Map();
    const radii = [22, 34, 48, 66, 88, 114, 144];
    for (const item of order) {
      const {point, px, py, w, outward} = item, h = 14;
      const seen = new Set();
      let best = null;
      const tryPos = (cx, cy) => {
        const fitted = fitCandidate(cx, cy, w, h, width, height, disk);
        if (!fitted) return;
        const key = Math.round(fitted.x) + ',' + Math.round(fitted.y);
        if (seen.has(key)) return;
        seen.add(key);
        const cand = scoreCandidate(fitted.x, fitted.y, w, h, px, py, placed, markers, routeSegs, outward);
        if (!best || cand.score < best.score) best = cand;
      };
      // Immediate 8-direction ring close to marker.
      for (const [cx, cy] of [
        [px + 8, py + 4], [px + 8, py - 6], [px + 8, py + 14],
        [px - w - 8, py + 4], [px - w - 8, py - 6], [px - w - 8, py + 14],
        [px - w / 2, py - 10], [px - w / 2, py + 18],
      ]) tryPos(cx, cy);
      // Multi-angle 16-ray radial rings when crowded.
      if (!best || best.score >= 2e5) {
        for (const r of radii) {
          for (let k = 0; k < 16; k++) {
            const theta = (k * Math.PI) / 8, cos = Math.cos(theta), sin = Math.sin(theta);
            const tx = px + r * cos, ty = py + r * sin;
            const cx = cos > .25 ? tx : cos < -.25 ? tx - w : tx - w / 2;
            const cy = ty + (sin > .25 ? 11 : sin < -.25 ? -2 : 4);
            tryPos(cx, cy);
          }
          if (best && best.score < 2e5) break;
        }
      }
      // Full-canvas fallback scan if radial rings still overlapped (non-disk maps).
      if (!disk && (!best || best.overlap > 0)) {
        for (let offset = 0; offset < height; offset += 18) for (const dir of offset ? [1, -1] : [1]) {
          const cy = Math.max(14, Math.min(height - 8, py - 8 + dir * offset));
          for (const cx of [px + 8, px - w - 8, px - w / 2, 8, width - w - 8]) tryPos(cx, cy);
        }
      }
      if (!best) continue;
      if (disk && best.overlap > 0) continue;
      const entry = {...best, point};
      placed.push(entry);
      results.set(point, entry);
    }
    return labeled.map(item => results.get(item.point)).filter(Boolean);
  }
  function sphericalMidpoint(from, to) {
    const rad = Math.PI / 180;
    const toVec = ([lon, lat]) => [Math.cos(lat * rad) * Math.cos(lon * rad), Math.cos(lat * rad) * Math.sin(lon * rad), Math.sin(lat * rad)];
    const a = toVec(from), b = toVec(to);
    const x = a[0] + b[0], y = a[1] + b[1], z = a[2] + b[2], len = Math.hypot(x, y, z);
    if (len < 1e-8) return [(from[0] + to[0]) / 2, (from[1] + to[1]) / 2];
    return [Math.atan2(y, x) / rad, Math.atan2(z, Math.hypot(x, y)) / rad];
  }
  function placeRouteLabels(routes, projection, width, height, measure, occupied, markers, opts = {}) {
    const disk = opts.disk || null, h = 12, maxDisp = opts.maxDisplacement ?? 36;
    const placed = [...occupied], out = [];
    for (const route of routes.filter(r => r && r.label && String(r.label).trim())) {
      const p1 = projection(route.from), p2 = projection(route.to);
      if (!p1 || !p2 || !Number.isFinite(p1[0]) || !Number.isFinite(p1[1]) || !Number.isFinite(p2[0]) || !Number.isFinite(p2[1])) continue;
      const sampleAt = t => {
        if (route._curve) {
          const {p1: a, ctrl: c, p2: b} = route._curve, u = 1 - t;
          return [u * u * a[0] + 2 * u * t * c[0] + t * t * b[0], u * u * a[1] + 2 * u * t * c[1] + t * t * b[1]];
        }
        if (typeof d3 !== 'undefined' && d3.geoInterpolate && !opts.linear) {
          const pt = projection(d3.geoInterpolate(route.from, route.to)(t));
          if (pt && Number.isFinite(pt[0]) && Number.isFinite(pt[1])) return pt;
        }
        return [p1[0] + (p2[0] - p1[0]) * t, p1[1] + (p2[1] - p1[1]) * t];
      };
      const mid = opts.midProject ? opts.midProject(route) : (route._curve ? route._curve.mid : sampleAt(.5));
      if (!mid || !Number.isFinite(mid[0]) || !Number.isFinite(mid[1])) continue;
      if (disk && Math.hypot(mid[0] - disk.cx, mid[1] - disk.cy) > disk.r * .94) continue;
      const a = sampleAt(.46), b = sampleAt(.54);
      const tdx = b[0] - a[0], tdy = b[1] - a[1], tlen = Math.hypot(tdx, tdy);
      const nx = route._curve ? route._curve.normal[0] : (tlen > 1e-4 ? -tdy / tlen : 0);
      const ny = route._curve ? route._curve.normal[1] : (tlen > 1e-4 ? tdx / tlen : -1);
      const w = measure(route);
      const seen = new Set();
      let best = null;
      const tryPos = (cx, cy, extra = 0) => {
        const fitted = fitCandidate(cx, cy, w, h, width, height, disk);
        if (!fitted) return;
        const key = Math.round(fitted.x) + ',' + Math.round(fitted.y);
        if (seen.has(key)) return;
        seen.add(key);
        const cand = scoreCandidate(fitted.x, fitted.y, w, h, mid[0], mid[1], placed, markers, [], null);
        if (cand.leaderLen > maxDisp) return;
        cand.score += extra;
        if (!best || cand.score < best.score) best = cand;
      };
      for (const t of [.5, .42, .58]) {
        const base = t === .5 ? mid : sampleAt(t);
        if (!base || !Number.isFinite(base[0]) || !Number.isFinite(base[1])) continue;
        for (const off of [10, -10, 0, 18, -18, 28, -28]) {
          tryPos(base[0] + nx * off - w / 2, base[1] + ny * off + 3.5, off === 0 ? 15 : 0);
        }
      }
      if (!best || best.score >= 2e5) {
        for (const r of [14, 24, 34]) {
          for (let k = 0; k < 16; k++) {
            const theta = (k * Math.PI) / 8, cos = Math.cos(theta), sin = Math.sin(theta);
            const tx = mid[0] + r * cos, ty = mid[1] + r * sin;
            const cx = cos > .25 ? tx : cos < -.25 ? tx - w : tx - w / 2;
            const cy = ty + (sin > .25 ? 10 : sin < -.25 ? -2 : 3.5);
            tryPos(cx, cy);
          }
          if (best && best.score < 2e5) break;
        }
      }
      if (!disk && (!best || best.overlap > 0)) {
        for (let offset = 0; offset <= maxDisp; offset += 12) for (const dir of offset ? [1, -1] : [1]) {
          const cy = Math.max(14, Math.min(height - 8, mid[1] + dir * offset));
          for (const cx of [mid[0] - w / 2, mid[0] + 8, mid[0] - w - 8, mid[0] + 22, mid[0] - w - 22]) tryPos(cx, cy);
        }
      }
      if (!best) continue;
      if (disk && best.overlap > 0) continue;
      const entry = {...best, route, mx: mid[0], my: mid[1]};
      placed.push(entry);
      out.push(entry);
    }
    return out;
  }
  window.CoworkMapLabels = (group, points, projection, width, height, routes = []) => {
    const texts = new Map();
    const routeSegs = (routes || []).map(r => {
      const a = projection(r.from), b = projection(r.to);
      return a && b && Number.isFinite(a[0]) && Number.isFinite(b[0]) ? [a[0], a[1], b[0], b[1]] : null;
    }).filter(Boolean);
    const placements = placeLabels(points, projection, width, height, point => {
      const text = group.append('text').text(point.label).attr('font-size', 11).attr('fill', '#e6edf3').attr('stroke', '#101923').attr('stroke-width', 3).attr('paint-order', 'stroke');
      texts.set(point, text);
      return text.node().getComputedTextLength();
    }, {routeSegs});
    for (const {point, px, py, ax, ay, x, y, leaderLen} of placements) {
      const text = texts.get(point);
      if (leaderLen > 9) {
        group.insert('line', () => text.node()).attr('x1', px).attr('y1', py).attr('x2', ax).attr('y2', ay).attr('stroke', '#8ba7bc').attr('stroke-width', .7);
      }
      text.attr('x', x).attr('y', y);
    }
    if (routes && routes.length) {
      const markers = points.map(p => projection([p.lon, p.lat])).filter(p => p && Number.isFinite(p[0]) && Number.isFinite(p[1]));
      const rTexts = new Map();
      const rPlacements = placeRouteLabels(routes, projection, width, height, route => {
        const text = group.append('text').attr('class', 'route-label').text(route.label).attr('font-size', 10).attr('fill', '#d8ecff').attr('stroke', '#101923').attr('stroke-width', 3).attr('paint-order', 'stroke');
        rTexts.set(route, text);
        return text.node().getComputedTextLength();
      }, placements, markers);
      const placedRoutes = new Set(rPlacements.map(r => r.route));
      for (const [route, text] of rTexts) if (!placedRoutes.has(route)) text.node().remove();
      for (const {route, mx, my, ax, ay, x, y, leaderLen} of rPlacements) {
        const text = rTexts.get(route);
        if (leaderLen > 12) {
          group.insert('line', () => text.node()).attr('class', 'route-leader').attr('x1', mx).attr('y1', my).attr('x2', ax).attr('y2', ay).attr('stroke', route.color || '#83b6f5').attr('stroke-opacity', .6).attr('stroke-width', .7).attr('stroke-dasharray', '2 2');
        }
        text.attr('x', x).attr('y', y);
      }
    }
  };
  function globeDisk(globe, width, height) {
    const cx = width / 2, cy = height / 2;
    let r = Math.min(width, height) * .44;
    try {
      const cam = globe.camera?.(), rad = globe.getGlobeRadius?.();
      if (cam && rad && cam.fov && cam.position) {
        const dist = cam.position.length();
        if (dist > rad * 1.02) {
          const sinA = rad / dist, tanA = sinA / Math.sqrt(Math.max(1e-6, 1 - sinA * sinA));
          r = (height / 2) * (tanA / Math.tan((cam.fov * Math.PI) / 360));
        }
      }
    } catch {}
    return {cx, cy, r: Math.max(24, Math.min(r, Math.min(width, height) * .49))};
  }
  window.CoworkGlobeLabels = (node, globe, points, cleanup, routes = []) => {
    const overlay = document.createElement('div'); overlay.className = 'point-annotations'; node.append(overlay);
    function draw() {
      if (!node.isConnected) return;
      const width = node.clientWidth, height = node.clientHeight, view = globe.pointOfView();
      if (!width || !height || !view) return;
      const lat = view.lat * Math.PI / 180, lon = view.lng * Math.PI / 180;
      const minDot = 1 / (1 + Math.max(.05, view.altitude)) + .07;
      const frontHemisphere = (pLon, pLat) => {
        const p = pLat * Math.PI / 180, l = pLon * Math.PI / 180;
        return Math.sin(p) * Math.sin(lat) + Math.cos(p) * Math.cos(lat) * Math.cos(l - lon) > minDot;
      };
      const disk = globeDisk(globe, width, height);
      const project = pair => {const p = globe.getScreenCoords(pair[1], pair[0], .02); return p ? [p.x, p.y] : [NaN, NaN];};
      const visible = points.filter(point => {
        if (!frontHemisphere(point.lon, point.lat)) return false;
        const [px, py] = project([point.lon, point.lat]);
        return Number.isFinite(px) && Number.isFinite(py) && Math.hypot(px - disk.cx, py - disk.cy) <= disk.r * .96;
      });
      overlay.replaceChildren();
      const labels = new Map();
      const placements = placeLabels(visible, project, width, height, point => {
        const label = document.createElement('span'); label.className = 'point-note'; label.textContent = point.label;
        overlay.append(label); labels.set(point, label); return label.getBoundingClientRect().width;
      }, {disk: {cx: disk.cx, cy: disk.cy, r: disk.r - 2}});
      const placedSet = new Set(placements.map(p => p.point));
      for (const [point, label] of labels) if (!placedSet.has(point)) label.remove();
      for (const {point, px, py, ax, ay, x, y, leaderLen} of placements) {
        const label = labels.get(point); label.style.left = x + 'px'; label.style.top = (y - 12) + 'px';
        if (leaderLen > 9) {
          const leader = document.createElement('span'); leader.className = 'point-leader'; leader.setAttribute('aria-hidden', 'true');
          Object.assign(leader.style, {left: px + 'px', top: py + 'px', width: Math.hypot(ax - px, ay - py) + 'px', transform: `rotate(${Math.atan2(ay - py, ax - px)}rad)`});
          overlay.prepend(leader);
        }
      }
      if (routes && routes.length) {
        const visibleRoutes = routes.filter(r => {
          if (!r || !r.label || !String(r.label).trim()) return false;
          const m = sphericalMidpoint(r.from, r.to);
          return frontHemisphere(m[0], m[1]);
        });
        const markers = visible.map(p => project([p.lon, p.lat]));
        const rLabels = new Map();
        const rPlacements = placeRouteLabels(visibleRoutes, project, width, height, route => {
          const label = document.createElement('span'); label.className = 'point-note route-note'; label.textContent = route.label;
          overlay.append(label); rLabels.set(route, label); return label.getBoundingClientRect().width;
        }, placements, markers, {
          disk: {cx: disk.cx, cy: disk.cy, r: disk.r - 2},
          linear: true,
          midProject: route => project(sphericalMidpoint(route.from, route.to)),
        });
        const placedRoutes = new Set(rPlacements.map(r => r.route));
        for (const [route, label] of rLabels) if (!placedRoutes.has(route)) label.remove();
        for (const {route, x, y} of rPlacements) {
          const label = rLabels.get(route); label.style.left = x + 'px'; label.style.top = (y - 11) + 'px';
        }
      }
    }
    let frame;
    const schedule = () => {if (frame) return; frame = requestAnimationFrame(() => {frame = undefined; draw();});};
    const controls = globe.controls(); controls.addEventListener('change', schedule);
    const observer = new ResizeObserver(schedule); observer.observe(node); schedule();
    cleanup.unshift(() => {cancelAnimationFrame(frame); observer.disconnect(); controls.removeEventListener('change', schedule); overlay.remove();});
  };
})();
