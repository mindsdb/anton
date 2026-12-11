/* Reconcile shown figures with the bound data. Findings are console errors so the browser check returns them for repair. */
(() => {
  const draw = window.CoworkPage, format = window.CoworkNumber, formatted = new Map();
  window.CoworkNumber = (value, ...rest) => {
    const text = format(value, ...rest);
    if (typeof value === 'number' && formatted.size < 20000) formatted.set(text, value);
    return text;
  };
  // A formatted string read back as the number it shows.
  function amount(value) {
    if (typeof value === 'number') return value;
    if (typeof value !== 'string') return undefined;
    if (formatted.has(value)) return formatted.get(value);
    const plain = value.trim();
    return /^-?\d{1,3}(,\d{3})*(\.\d+)?$|^-?\d+(\.\d+)?$/.test(plain) ? Number(plain.replace(/,/g, '')) : undefined;
  }
  const blank = value => typeof value === 'number' && (value === 0 || !Number.isFinite(value)) || value === '' || amount(value) === 0;
  const english = new Intl.NumberFormat('en', {maximumFractionDigits: 2});
  const quote = text => JSON.stringify(String(text ?? '').slice(0, 80));
  const join = (text, reason) => [text, reason].filter(Boolean).join(' · ');
  const list = items => items.slice(0, 4).join(', ') + (items.length > 4 ? ' and ' + (items.length - 4) + ' more' : '');
  const hasReason = value => typeof value === 'string' && value.trim().length > 0;
  const GENERIC_KEY_TOKENS = new Set([
    'total', 'sum', 'count', 'value', 'values', 'amount', 'qty', 'quantity',
    'avg', 'mean', 'min', 'max', 'net', 'gross', 'rate', 'pct', 'percent',
    'num', 'number', 'all', 'by', 'per', 'of', 'the',
  ]);
  const keyTokens = name => String(name || '').replace(/([a-z0-9])([A-Z])/g, '$1_$2').toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
  const specificTokens = name => keyTokens(name).filter(tok => !GENERIC_KEY_TOKENS.has(tok));
  const normKey = name => keyTokens(name).join('_');
  const keysDisjoint = (a, b) => {
    const ta = keyTokens(a), tb = new Set(keyTokens(b));
    return ta.length > 0 && tb.size > 0 && ta.every(tok => !tb.has(tok));
  };
  const keysRelated = (a, b) => {
    const na = normKey(a), nb = normKey(b);
    if (na && na === nb) return true;
    const sa = specificTokens(a), sb = new Set(specificTokens(b));
    return sa.length > 0 && sa.some(tok => sb.has(tok));
  };
  function collectRecordFields(value, out, depth = 0) {
    if (depth > 6 || !value || typeof value !== 'object') return;
    if (Array.isArray(value)) {
      if (value.length && value.every(item => item && typeof item === 'object' && !Array.isArray(item))) {
        for (const row of value) {
          for (const [k, v] of Object.entries(row)) {
            if (typeof v === 'number' && Number.isFinite(v)) {
              const bucket = out.get(Math.round(v));
              if (bucket) bucket.push([k, v]);
              else out.set(Math.round(v), [[k, v]]);
            }
          }
        }
      }
      return;
    }
    for (const item of Object.values(value)) collectRecordFields(item, out, depth + 1);
  }
  function isUnrelatedRawField(number, fieldKey, columnLabel, fact, rawFields) {
    if (!fieldKey || !keysDisjoint(fieldKey, fact.measure)) return false;
    if (columnLabel && !keysDisjoint(columnLabel, fact.measure)) return false;
    const entries = rawFields.get(Math.round(number));
    if (!entries) return false;
    return entries.some(([k, v]) =>
      Math.abs(v - number) <= 1e-6 * Math.max(1, Math.abs(v))
      && keysDisjoint(k, fact.measure)
      && keysRelated(fieldKey, k)
    );
  }
  function hasRows(value, depth = 0) {
    if (Array.isArray(value)) return value.length > 0;
    return depth < 7 && !!value && typeof value === 'object' && Object.values(value).some(item => hasRows(item, depth + 1));
  }
  function facts() {
    let found = [];
    try { found = JSON.parse(document.getElementById('cowork-figure-checks')?.textContent || '{}').doubleCounts || []; }
    catch {}
    return new Map(found.map(fact => [Math.round(fact.value), fact]));
  }
  function chartValues(option) {
    const values = [], series = Array.isArray(option?.series) ? option.series : option?.series ? [option.series] : [];
    let items = 0;
    for (const s of series) {
      const entries = (s.links || s.edges)?.length ? (s.links || s.edges) : s.data || [];
      items += entries.length;
      for (const item of entries) {
        const value = item && typeof item === 'object' && !Array.isArray(item) ? item.value : item;
        const last = Array.isArray(value) ? value[value.length - 1] : value;
        if (typeof last === 'number') values.push(last);
      }
    }
    return {items, values};
  }
  const ZERO = ' while the bound data has rows. Check the filter, join, key or date match behind it against the '
    + 'observed values in the data contract. If this is the true answer, add zeroReason (why, in the page language) ';

  // Shows a true zero's reason and records unexplained zeros and double counts.
  function review(page, where, findings, doubled, sourced, rawFields, nonZeroTableCols) {
    if (!page || typeof page !== 'object') return page;
    const shown = [], result = {...page};
    const zero = (what, owner) => sourced && findings.push(what + where + ZERO + 'to the ' + owner + '; the page shows it.');
    const lead = page.lead;
    if (lead && lead.value !== undefined) {
      if (!blank(lead.value)) shown.push([lead.value, 'headline ' + quote(lead.text), null]);
      else if (hasReason(lead.zeroReason)) result.lead = {...lead, detail: join(lead.detail, lead.zeroReason.trim())};
      else zero('headline ' + quote(lead.text) + ' shows ' + (lead.value === '' ? 'nothing' : String(lead.value)), 'lead');
    }
    result.metrics = (page.metrics || []).map(metric => {
      if (!blank(metric?.value)) { shown.push([metric?.value, 'metric ' + quote(metric?.label), null]); return metric; }
      if (hasReason(metric?.zeroReason)) return {...metric, detail: join(metric.detail, metric.zeroReason.trim())};
      zero('metric ' + quote(metric?.label) + ' shows ' + (metric?.value === '' ? 'nothing' : String(metric?.value)), 'metric');
      return metric;
    });
    if (!page.metrics) delete result.metrics;
    result.sections = (page.sections || []).map(section => {
      if (!section || typeof section !== 'object') return section;
      const name = section.type + ' ' + quote(section.title), reasons = [];
      if (section.type === 'table') {
        const rows = section.rows || [];
        if (!rows.length) hasReason(section.zeroReason) ? reasons.push(section.zeroReason.trim()) : zero(name + ' has no rows', 'section');
        const zeros = [], blocks = new Map();
        const numericCols = [];
        for (const column of rows.length ? section.columns || [] : []) {
          const values = rows.map(row => amount(row?.[column.key])).filter(value => value !== undefined);
          values.forEach(value => shown.push([value, name + ', column ' + quote(column.label), column.key, column.label]));
          if (!values.length) continue;
          blocks.set(column.unit ?? '', [...blocks.get(column.unit ?? '') || [], column]);
          numericCols.push({column, allZero: values.every(value => value === 0 || !Number.isFinite(value))});
        }
        const everyNumericZero = numericCols.length > 0 && numericCols.every(entry => entry.allZero);
        for (const {column, allZero} of numericCols) {
          const colId = name + '\0' + String(column.key ?? column.label ?? '');
          if (!allZero) {
            if (!where && nonZeroTableCols) nonZeroTableCols.add(colId);
          } else {
            if (hasReason(column.zeroReason)) reasons.push(column.zeroReason.trim());
            else if (everyNumericZero && hasReason(section.zeroReason)) reasons.push(section.zeroReason.trim());
            else if (where && nonZeroTableCols && nonZeroTableCols.has(colId)) { /* proven non-zero in full view; filtered slice is a true zero */ }
            else zeros.push(quote(column.label));
          }
        }
        if (zeros.length) zero(name + ' shows 0 in every row of column' + (zeros.length > 1 ? 's ' : ' ') + list(zeros), 'column');
        // A row of zeros across a block of same-unit columns, such as weeks, while other rows have values.
        // Exclude derived difference/delta columns (colC === colA - colB or colB - colA across all rows)
        // so 2-scenario + delta comparison tables do not false-positive as 3-period blocks on legitimately unaffected rows.
        const diffName = col => /(?:^|[^a-z])(delta|diff|difference|change|gain|variance|impact|vs|minus)(?:$|[^a-z])|[Δ±−]/i.test(`${col?.key || ''} ${col?.label || ''}`);
        for (const [unit, block] of blocks) {
          if (block.length < 3) continue;
          const independent = block.length === 3 ? block.filter((col, ci) => {
            const others = block.filter((_, oi) => oi !== ci);
            const [a, b] = others;
            let checked = 0, hasNeg = false, othersNonNeg = true;
            const isDiff = rows.every(row => {
              const va = amount(row?.[a.key]), vb = amount(row?.[b.key]), vc = amount(row?.[col.key]);
              if (va === undefined || vb === undefined || vc === undefined) return true;
              checked++;
              if (vc < 0) hasNeg = true;
              if (va < 0 || vb < 0) othersNonNeg = false;
              const tol = 1e-4 * Math.max(1, Math.abs(va), Math.abs(vb));
              return Math.abs(vc - (va - vb)) <= tol || Math.abs(vc - (vb - va)) <= tol;
            });
            return !(checked > 0 && isDiff && (diffName(col) || (hasNeg && othersNonNeg)));
          }) : block;
          if (independent.length < 3) continue;
          const empty = rows.filter(row => block.every(column => amount(row?.[column.key]) === 0));
          if (!empty.length || empty.length === rows.length) continue;
          const colReasons = block.every(column => hasReason(column?.zeroReason))
            ? block.map(column => column.zeroReason.trim()) : null;
          if (hasReason(section.zeroReason)) {
            reasons.push(section.zeroReason.trim());
          } else if (colReasons) {
            reasons.push(...colReasons);
          } else {
            const explained = empty.filter(row => hasReason(row?.zeroReason));
            const unexplained = empty.filter(row => !hasReason(row?.zeroReason));
            for (const row of explained) reasons.push(row.zeroReason.trim());
            if (unexplained.length) {
              const names = unexplained.map(row => quote(
                Object.entries(row).find(([k, v]) => k !== 'zeroReason' && typeof v === 'string' && amount(v) === undefined)?.[1] ?? '?'
              ));
              zero(name + ' shows 0 in all ' + block.length + (unit ? ' ' + quote(unit) : '') + ' columns for row'
                + (names.length > 1 ? 's ' : ' ') + list(names), 'section');
            }
          }
        }
      } else if (section.type === 'chart' && !section.option?.dataset) {
        const {items, values} = chartValues(section.option);
        values.forEach(value => shown.push([value, name, null]));
        // Items without numbers, such as a graph's unweighted links, are not judged.
        if (!items || values.length === items && values.every(value => value === 0 || !Number.isFinite(value))) {
          hasReason(section.zeroReason) ? reasons.push(section.zeroReason.trim()) : zero(name + (items ? ' plots only 0' : ' plots no values'), 'section');
        }
      } else if (['map', 'globe'].includes(section.type) && !(section.points?.length || section.routes?.length)) {
        hasReason(section.zeroReason) ? reasons.push(section.zeroReason.trim()) : zero(name + ' shows no points or routes', 'section');
      } else if (section.type === 'timeline' && !section.items?.length) {
        hasReason(section.zeroReason) ? reasons.push(section.zeroReason.trim()) : zero(name + ' has no items', 'section');
      }
      return reasons.length ? {...section, caption: join(section.caption, [...new Set(reasons)].join(' · '))} : section;
    });
    if (!page.sections) delete result.sections;
    for (const [value, label, fieldKey, columnLabel] of shown) {
      const number = amount(value);
      if (typeof number !== 'number' || !Number.isFinite(number)) continue;
      const fact = doubled.get(Math.round(number));
      if (fact && Math.abs(fact.value - number) <= 1e-6 * Math.max(1, Math.abs(fact.value))) {
        if (isUnrelatedRawField(number, fieldKey, columnLabel, fact, rawFields)) continue;
        findings.push({fact, place: label + where});
      }
    }
    return result;
  }

  const twice = (fact, places) => english.format(fact.value) + ' (shown in ' + places.slice(0, 3).join('; ')
    + (places.length > 3 ? '; and ' + (places.length - 3) + ' more places' : '') + ') counts rows twice: it sums '
    + fact.measure + ' over every element of ' + fact.path + (fact.scope ? ' where ' + fact.scope : '')
    + ', including elements where ' + fact.field + ' = ' + JSON.stringify(fact.marker)
    + ', which hold the sum of the other elements. Counted once it is ' + english.format(fact.parts)
    + '. Sum the other elements, or use only the total elements.';

  // Each control option, the others at their defaults.
  function states(config) {
    const defaults = Object.fromEntries((config.controls || []).map(c => [c.id, c.value ?? c.options?.[0]?.value ?? '']));
    const found = [{selection: defaults, where: ''}];
    for (const control of config.controls || []) for (const option of control.options || []) {
      if (option.value !== defaults[control.id] && found.length < 24) {
        found.push({selection: {...defaults, [control.id]: option.value}, where: ' (' + control.label + ': ' + option.label + ')'});
      }
    }
    return found;
  }

  window.CoworkPage = async config => {
    if (!config || typeof config !== 'object') return draw(config);
    const findings = [], doubled = facts(), sourced = hasRows(window.ARTIFACT_DATA), rawFields = new Map();
    collectRecordFields(window.ARTIFACT_DATA, rawFields);
    const shown = typeof config.render === 'function'
      ? {...config, render: selection => review(config.render(selection), '', [], doubled, sourced, rawFields)}
      : review(config, '', findings, doubled, sourced, rawFields);
    if (config.overview) shown.overview = review(config.overview, '', findings, doubled, sourced, rawFields);
    await draw(shown);
    if (typeof config.render === 'function') {
      const nonZeroTableCols = new Set();
      for (const {selection, where} of states(config)) {
        // A state that throws is reported by the page itself when it is opened.
        try { review(config.render(CoworkSelection(selection)), where, findings, doubled, sourced, rawFields, nonZeroTableCols); } catch {}
      }
    }
    // One message per wrong figure, naming where it is shown.
    const places = new Map(), messages = [];
    for (const item of findings) {
      if (typeof item === 'string') messages.push(item);
      else if (places.has(item.fact)) places.get(item.fact).add(item.place);
      else { places.set(item.fact, new Set([item.place])); messages.push(item.fact); }
    }
    const distinct = [...new Set(messages.map(item => typeof item === 'string' ? item : twice(item, [...places.get(item)])))];
    distinct.slice(0, 8).forEach(message => console.error('Figure check: ' + message));
    if (distinct.length > 8) console.error('Figure check: ' + (distinct.length - 8) + ' more figures have the same problems.');
  };
})();
