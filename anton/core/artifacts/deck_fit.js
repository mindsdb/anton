/* Host-owned: scales the 1920x1080 deck stage to fit the window. Rewritten on every save. */
(function () {
  var W = 1920, H = 1080;
  var de = document.documentElement;
  var printing = false, queued = false, held = false;
  /* The stages fitted, the controls lifted above them, every element given a style. */
  var mine = [], lifted = [], touched = [];
  /* The last scan: its stages, when, and whether it is stale. */
  var cache = [], scanned = -1e9, dirty = true, trailing = 0;
  var MEDIA = /^(CANVAS|IMG|VIDEO|IFRAME|SVG|OBJECT|EMBED|PICTURE|AUDIO)$/;
  var MEDIA_INSIDE = 'video, canvas, iframe, object, embed, audio';
  /* A box holding only one of these is a picture too (a canvas app, a video); a box holding one image
     may be a title slide. */
  var PLAYER = /^(CANVAS|VIDEO|IFRAME|OBJECT|EMBED|AUDIO)$/;
  var WRAP = 'data-anton-deck-wrap';
  var CONTROL = 'button, a[href], input, select, textarea, [role=button], [onclick], [tabindex]';
  var QUIET = /^(SCRIPT|STYLE|LINK|META|TEMPLATE|NOSCRIPT|TITLE)$/;
  /* What makes a parent the box a fixed element is placed in, or clipped by, and its default. */
  var BOXING = [['filter', 'none'], ['backdrop-filter', 'none'], ['-webkit-backdrop-filter', 'none'],
    ['perspective', 'none'], ['will-change', 'auto'], ['contain', 'none'],
    ['content-visibility', 'visible'], ['clip-path', 'none']];
  /* container-type is left alone: cqw units inside the stage depend on it. The box it makes for a
     fixed element is measured and corrected instead. */

  function tag(el) { return String(el.tagName || '').toUpperCase(); }

  /* Every property this script sets remembers the page's own inline value; restore() gives it back. */
  function set(el, prop, value) {
    var s = el.style;
    if (s.getPropertyValue(prop) === value && s.getPropertyPriority(prop) === 'important') return;
    if (!el.__deckOrig) { el.__deckOrig = {}; touched.push(el); }
    if (!(prop in el.__deckOrig)) el.__deckOrig[prop] = [s.getPropertyValue(prop), s.getPropertyPriority(prop)];
    s.setProperty(prop, value, 'important');
  }
  function restore(el) {
    var orig = el.__deckOrig;
    if (!orig) return;
    for (var prop in orig) {
      if (orig[prop][0]) el.style.setProperty(prop, orig[prop][0], orig[prop][1]); else el.style.removeProperty(prop);
    }
    el.__deckOrig = null;
    var at = touched.indexOf(el);
    if (at >= 0) touched.splice(at, 1);
  }

  function positioned(el) {
    var p = getComputedStyle(el).position;
    return p === 'absolute' || p === 'fixed';
  }
  function sized(el) { return el.offsetWidth === W && el.offsetHeight === H; }
  /* A picture, or a box that holds one canvas, video or frame and no text: a 1920x1080 picture is not
     a stage. */
  function picture(el) {
    if (MEDIA.test(tag(el))) return true;
    var kids = el.children;
    return kids.length === 1 && PLAYER.test(tag(kids[0])) && !String(el.textContent || '').trim();
  }
  function viewport() {
    var vw = de.clientWidth, vh = de.clientHeight;
    if (document.compatMode === 'BackCompat' || !vw || !vh) { vw = window.innerWidth; vh = window.innerHeight; }
    return [vw, vh];
  }

  /* Slides stacked straight in the body are moved into one host-owned wrapper, which is fitted: the
     body is never scaled (its fixed controls stay as they are), and each slide keeps its own
     translate and transform. */
  function wrap(slides) {
    var box = document.querySelector('[' + WRAP + ']'), i;
    if (!box) {
      /* No style of its own: until it is fitted, and while printing, it is a plain block. */
      box = document.createElement('div');
      box.setAttribute(WRAP, '');
      slides[0].parentNode.insertBefore(box, slides[0]);
      rehomeSheets();
    }
    /* A slide added to the body later joins the same wrapper. */
    for (i = 0; i < slides.length; i++) if (slides[i] !== box && slides[i].parentNode !== box) box.appendChild(slides[i]);
    return box;
  }

  /* CSS written for the slides as children of the body ("body > .slide") is copied, right after each
     such rule, for the same slides inside the wrapper. :where() keeps its specificity, and its place
     keeps its order in the cascade, so it wins and loses exactly where the original did. A stylesheet
     from another origin cannot be read and is left as it is. */
  var WHERE = ' > :where([' + WRAP + ']) > ';
  var BODY_CHILD = /(^|[\s>+~(])((?:html(?![\w-])[^\s>+~,]*\s*>\s*)?body(?![\w-])[^\s>+~,]*)\s*>\s*/i;
  function selectors(text) {
    var out = [], depth = 0, cur = '';
    for (var i = 0; i < text.length; i++) {
      var ch = text.charAt(i);
      if (ch === '(' || ch === '[') depth++;
      else if (ch === ')' || ch === ']') depth--;
      if (ch === ',' && !depth) { out.push(cur); cur = ''; } else cur += ch;
    }
    out.push(cur);
    return out;
  }
  function rehome(text) {
    var parts = selectors(text), out = [];
    for (var i = 0; i < parts.length; i++) {
      var m = BODY_CHILD.exec(parts[i]);
      if (!m) continue;
      var at = m.index + m[1].length;
      out.push(parts[i].slice(0, at) + m[2] + WHERE + parts[i].slice(m.index + m[0].length));
    }
    return out.length ? out.join(', ') : '';
  }
  function rehomeRules(list, owner) {
    for (var i = list.length - 1; i >= 0; i--) {
      var rule = list[i];
      if (rule.selectorText) {
        var text = rehome(rule.selectorText);
        if (text) { try { owner.insertRule(text + ' {' + rule.style.cssText + '}', i + 1); } catch (e) {} }
      } else if (rule.cssRules && rule.insertRule) {
        rehomeRules(rule.cssRules, rule);
      }
    }
  }
  function rehomeSheets() {
    for (var i = 0; i < document.styleSheets.length; i++) {
      var sheet = document.styleSheets[i], rules = null;
      try { rules = sheet.cssRules; } catch (e) {}
      if (rules) rehomeRules(rules, sheet);
    }
  }

  /* The stages: the outermost marked elements, or else the outermost 1920x1080 elements that are not
     pictures. Several of those are slides stacked in one parent, and the parent is fitted. */
  function scan() {
    var marked = document.querySelectorAll('[data-deck-stage]'), out = [], i, j;
    if (marked.length) {
      for (i = 0; i < marked.length; i++) {
        var inside = false;
        for (j = 0; j < marked.length; j++) if (j !== i && marked[j].contains(marked[i])) { inside = true; break; }
        if (!inside) out.push(marked[i]);
      }
      return out;
    }
    var all = document.body.getElementsByTagName('*');
    for (i = 0; i < all.length; i++) {
      var el = all[i];
      if (!sized(el) || picture(el)) continue;
      var inner = false;
      for (j = 0; j < out.length; j++) if (out[j].contains(el)) { inner = true; break; }
      if (!inner) out.push(el);
    }
    if (out.length < 2) return out;
    var parent = out[0].parentElement;
    for (i = 0; i < out.length; i++) {
      if (!positioned(out[i]) || out[i].parentElement !== parent) return [];
    }
    if (!parent || parent === de) return [];
    if (parent === document.body) return [wrap(out)];
    return [parent];
  }
  function still(c) {
    return de.contains(c) && (c.hasAttribute('data-deck-stage') || c.hasAttribute(WRAP) || sized(c));
  }
  function stages() {
    var now = Date.now(), fresh = !dirty && now - scanned < 300, i;
    for (i = 0; fresh && i < cache.length; i++) if (!still(cache[i])) fresh = false;
    if (fresh) {
      /* A busy page is not rescanned every frame; one more pass after the window finds a stage made meanwhile. */
      if (!cache.length) trail();
      return cache;
    }
    cache = scan(); scanned = now; dirty = false;
    if (trailing) { clearTimeout(trailing); trailing = 0; }
    return cache;
  }
  function trail() {
    if (trailing) return;
    trailing = setTimeout(function () { trailing = 0; dirty = true; later(); }, 320);
  }

  function giveBack(el) {
    restore(el);
    el.__deckFit = null;
  }
  function release() {
    for (var i = 0; i < mine.length; i++) mine[i].__deckFit = null;
    while (touched.length) restore(touched[touched.length - 1]);
    mine = []; lifted = []; cache = []; scanned = -1e9; dirty = true; held = false;
  }

  /* A parent that scales, moves, boxes or clips the stage is put back to plain. */
  function neutralise(el) {
    for (var a = el.parentElement; a; a = a.parentElement) {
      var cs = getComputedStyle(a);
      if (cs.transform && cs.transform !== 'none') set(a, 'transform', 'none');
      if (cs.translate && cs.translate !== 'none') set(a, 'translate', 'none');
      if (cs.scale && cs.scale !== 'none') set(a, 'scale', 'none');
      if (cs.rotate && cs.rotate !== 'none') set(a, 'rotate', 'none');
      if (cs.zoom && cs.zoom !== '1' && cs.zoom !== 'normal') set(a, 'zoom', '1');
      for (var i = 0; i < BOXING.length; i++) {
        var value = cs.getPropertyValue(BOXING[i][0]);
        if (value && value !== BOXING[i][1]) {
          set(a, BOXING[i][0], BOXING[i][1]);
        }
      }
      if (a === de) break;
    }
  }

  /* The elements next to the stage, and next to each of its parents, that hold a control. */
  function neighbours(el, out) {
    for (var node = el; node && node !== de; node = node.parentElement) {
      var kids = node.parentElement ? node.parentElement.children : [];
      for (var i = 0; i < kids.length; i++) {
        var k = kids[i];
        if (k === node || out.indexOf(k) >= 0 || mine.indexOf(k) >= 0 || cache.indexOf(k) >= 0) continue;
        if (QUIET.test(tag(k))) continue;
        if (!(k.matches && (k.matches(CONTROL) || k.querySelector(CONTROL)))) continue;
        var r = k.getBoundingClientRect();
        if (!r.width || !r.height) continue;
        out.push(k);
      }
      if (node === document.body) break;
    }
    return out;
  }
  function raise(k) {
    if (lifted.indexOf(k) >= 0) return;
    var cs = getComputedStyle(k);
    if (cs.position === 'static') set(k, 'position', 'relative');
    var z = parseInt(cs.zIndex, 10);
    if (cs.zIndex === 'auto' || isNaN(z) || z < 1) set(k, 'z-index', '1');
    lifted.push(k);
  }
  /* Small controls are lifted above the stage. A large panel of them flush with one side of the window
     and spanning most of it (speaker notes, a thumbnail strip) keeps its room: the stage is fitted in
     the rest. A centred dialog or overlay never takes room. */
  function room(list, v) {
    var near = [], i, l = 0, t = 0, r = 0, b = 0, EDGE = 4;
    for (i = 0; i < list.length; i++) neighbours(list[i], near);
    for (i = 0; i < near.length; i++) {
      var k = near[i], box = k.getBoundingClientRect();
      if (box.width * box.height <= 0.25 * v[0] * v[1]) { raise(k); continue; }
      var tall = box.height >= 0.8 * v[1] && box.width <= 0.6 * v[0];
      var wide = box.width >= 0.8 * v[0] && box.height <= 0.6 * v[1];
      if (tall && box.left <= EDGE) l = Math.max(l, box.right);
      else if (tall && box.right >= v[0] - EDGE) r = Math.max(r, v[0] - box.left);
      else if (wide && box.top <= EDGE) t = Math.max(t, box.bottom);
      else if (wide && box.bottom >= v[1] - EDGE) b = Math.max(b, v[1] - box.top);
      else continue;
      raise(k);
    }
    var w = v[0] - l - r, h = v[1] - t - b;
    if (w < 0.3 * v[0] || h < 0.3 * v[1]) return [0, 0, v[0], v[1]];
    return [Math.round(l), Math.round(t), Math.round(w), Math.round(h)];
  }

  function intact(el, last) {
    /* Only what this script set is measured: a transform the page just wrote is put back first. */
    var st = el.style;
    return st.getPropertyValue('transform') === 'scale(' + last.s + ')' && st.getPropertyPriority('transform') === 'important'
      && st.getPropertyValue('left') === last.x + 'px' && st.getPropertyValue('top') === last.y + 'px'
      && st.getPropertyValue('position') === 'fixed';
  }
  function place(el, box) {
    var k = Math.floor(Math.min(box[2] / W, box[3] / H) * 10000) / 10000;
    var L = box[0] + Math.round((box[2] - W * k) / 2), T = box[1] + Math.round((box[3] - H * k) / 2);
    set(el, 'position', 'fixed');
    set(el, 'right', 'auto');
    set(el, 'bottom', 'auto');
    set(el, 'margin', '0px');
    set(el, 'z-index', '0');
    set(el, 'zoom', '1');
    set(el, 'transform-origin', '0px 0px');
    var last = el.__deckFit, s = k, x = L, y = T;
    if (last && last.k === k && last.L === L && last.T === T && intact(el, last)) {
      /* Measured against what was applied last time: correct for whatever the parents still do. */
      var r = el.getBoundingClientRect(), f = r.width / (W * last.s);
      if (f > 0.05 && f < 20 && Math.abs(f - 1) > 0.002) s = Math.floor(last.s / f * 10000) / 10000; else s = last.s;
      x = Math.abs(r.left - L) > 0.5 ? Math.round(last.x + (L - r.left)) : last.x;
      y = Math.abs(r.top - T) > 0.5 ? Math.round(last.y + (T - r.top)) : last.y;
    }
    el.__deckFit = { k: k, L: L, T: T, s: s, x: x, y: y };
    set(el, 'left', x + 'px');
    set(el, 'top', y + 'px');
    set(el, 'transform', 'scale(' + s + ')');
    set(el, 'translate', 'none');
    set(el, 'scale', 'none');
    set(el, 'rotate', 'none');
    if (!sized(el)) {
      set(el, 'width', W + 'px');
      set(el, 'height', H + 'px');
      set(el, 'overflow', 'hidden');
    }
  }

  function fit() {
    queued = false;
    if (printing || !document.body) return;
    var list = stages(), i;
    for (i = mine.length - 1; i >= 0; i--) {
      if (list.indexOf(mine[i]) < 0) { giveBack(mine[i]); mine.splice(i, 1); }
    }
    if (!list.length) {
      if (held) release();
      return;
    }
    var v = viewport();
    if (!v[0] || !v[1]) return;
    held = true;
    set(de, 'overflow', 'hidden');
    set(document.body, 'overflow', 'hidden');
    for (i = 0; i < list.length; i++) {
      if (mine.indexOf(list[i]) < 0) mine.push(list[i]);
      neutralise(list[i]);
    }
    var box = room(list, v);
    for (i = 0; i < list.length; i++) place(list[i], box);
  }
  function later() {
    if (queued) return;
    queued = true;
    (window.requestAnimationFrame || setTimeout)(function () { try { fit(); } catch (e) { queued = false; } });
  }
  function toPrint(on) {
    printing = on;
    if (on) release(); else later();
  }

  /* A mutation that marks or adds a stage, or adds anything to the body, makes the last scan stale at once. */
  function marks(records) {
    for (var i = 0; i < records.length; i++) {
      var rec = records[i];
      if (rec.type === 'attributes' && rec.attributeName === 'data-deck-stage') return true;
      if (rec.type !== 'childList') continue;
      for (var j = 0; j < rec.addedNodes.length; j++) {
        var n = rec.addedNodes[j];
        if (n.nodeType !== 1) continue;
        /* An element added straight to the body may be one more slide for the wrapper. */
        if (rec.target === document.body) return true;
        if (n.hasAttribute('data-deck-stage') || (n.querySelector && n.querySelector('[data-deck-stage]'))) return true;
      }
    }
    return false;
  }

  /* Full screen for the stage, or for part of a slide, is full screen for the whole page: the browser's
     full-screen styles would undo the stage's scale. A video or canvas keeps its own full screen. */
  function toPage(el) {
    if (el === de || !el || el.nodeType !== 1) return false;
    var list = stages();
    for (var i = 0; i < list.length; i++) {
      if (list[i] === el) return true;
      if (list[i].contains(el)) return !MEDIA.test(tag(el)) && !el.querySelector(MEDIA_INSIDE);
    }
    return false;
  }
  function wholePage(name) {
    var proto = window.Element && Element.prototype, original = proto && proto[name];
    if (typeof original !== 'function') return;
    proto[name] = function () {
      var target = this;
      try { if (toPage(target)) target = de; } catch (e) {}
      return original.apply(target, arguments);
    };
  }

  try {
    wholePage('requestFullscreen');
    wholePage('webkitRequestFullscreen');
    window.addEventListener('resize', later);
    window.addEventListener('load', function () { dirty = true; later(); });
    document.addEventListener('fullscreenchange', later);
    window.addEventListener('beforeprint', function () { toPrint(true); });
    window.addEventListener('afterprint', function () { toPrint(false); });
    var mq = window.matchMedia && window.matchMedia('print');
    if (mq) {
      var onPrint = function (e) { toPrint(e.matches); };
      if (mq.addEventListener) mq.addEventListener('change', onPrint); else if (mq.addListener) mq.addListener(onPrint);
    }
    if (window.ResizeObserver) new ResizeObserver(later).observe(de);
    if (window.MutationObserver) {
      new MutationObserver(function (records) {
        if (marks(records)) dirty = true;
        later();
      }).observe(de, {
        attributes: true, attributeFilter: ['style', 'class', 'hidden', 'data-deck-stage'],
        childList: true, subtree: true
      });
    }
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(function () { dirty = true; later(); });
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', later); else later();
  } catch (e) {}
})();
