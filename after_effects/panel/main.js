/* TN Keyer – After Effects panel (CEP, Node enabled).
 * Spouští `python -m alphagen_studio.cli run … --json-events` z nainstalovaného AlphaGen Studia
 * a výsledek vloží do kompozice přes host.jsx. */
(function () {
  'use strict';
  var nodeRequire = (window.cep_node && window.cep_node.require) || window.require;
  var cp = nodeRequire('child_process'), fs = nodeRequire('fs'), path = nodeRequire('path'), os = nodeRequire('os');

  var $ = function (id) { return document.getElementById(id); };
  var STORE = 'alphagen.ae.v1';

  // ------------------------------------------------------------------ nastavení
  var MATTE = [
    { k: 'erode_dilate', label: 'Shrink / grow edge', min: -20, max: 20, step: 0.5, def: 0, unit: ' px', lvl: 'simple',
      tip: 'Negative shrinks the edge inward (removes fringe), positive grows it.' },
    { k: 'feather', label: 'Soften edge', min: 0, max: 20, step: 0.1, def: 0, unit: ' px', lvl: 'simple',
      tip: 'Blurs the edge transition.' },
    { k: 'temporal', label: 'Edge anti-flicker', min: 0, max: 1, step: 0.05, def: 0.3, unit: '', lvl: 'simple',
      tip: 'Smooths the edge over time (3-frame median). Solid areas are untouched.' },
    { k: 'black_point', label: 'Clean background', min: 0, max: 0.5, step: 0.005, def: 0, unit: '', lvl: 'simple',
      tip: 'Makes faint grey residue in the background fully transparent (black point).' },
    { k: 'white_point', label: 'Solidify subject', min: 0.5, max: 1, step: 0.005, def: 1, unit: '', lvl: 'simple',
      tip: 'Makes nearly opaque areas of the subject fully solid (white point).' },
    { k: 'gamma', label: 'Semi-transparency density', min: 0.2, max: 3, step: 0.05, def: 1, unit: '', lvl: 'expert',
      tip: 'Higher = denser smoke, hair and veils; lower = more transparent.' },
    { k: 'despeckle', label: 'Despeckle up to', min: 0, max: 5000, step: 10, def: 0, unit: ' px²', lvl: 'expert',
      tip: 'Removes small specks in the background and holes in the subject.' },
    { k: 'edge_radius', label: 'Refine radius', min: 1, max: 16, step: 1, def: 4, unit: ' px', lvl: 'expert',
      tip: 'Size of the edge band snapped to the image (only with “Refine edges from image”).' },
    { k: 'edge_strength', label: 'Refine strength', min: 0, max: 1, step: 0.05, def: 0.6, unit: '', lvl: 'expert',
      tip: 'How much the image-guided edge replaces the model edge.' }
  ];
  var PROFILE_HINT = {
    turbo: 'Matte at 768 px. Fastest – for previews and rough keys.',
    fast: 'Recommended. Matte up to 1280 px, smooth transitions.',
    normal: 'Full resolution (up to Full HD). Finest hair and motion blur.',
    high: 'Full resolution, longer blending and stronger edge anti-flicker.'
  };
  var ENGINE_HINT = {
    alphagen: 'Finest flying hair, smoke, sheer fabric. Slower.',
    sam3: 'About 5× faster, solid subject, calm edges. Free for commercial use.',
    videomama: 'SAM 3.1 finds the subject, a video model draws the edge. Testing only (license).'
  };
  var PROFILE_TEMPORAL = { turbo: 0.3, fast: 0.3, normal: 0.3, high: 0.5 };
  var EXTRA_FORMATS = { preview: 'Preview MP4 (QC)', matte_png: 'Alpha matte – PNG 16-bit', matte_mov: 'Alpha matte – ProRes 422 HQ',
    rgba_png: 'PNG sequence RGBA', rgba_exr: 'EXR sequence RGBA', prores4444: 'ProRes 4444 with alpha', matte_h264: 'Luma matte – H.264' };

  var state = load();
  function load() {
    var d = { mode: 'auto', profile: 'fast', engine: 'alphagen', prompt: 'person', samEdge: 22, kind: 'luma', matte: {}, touched: {}, despill: 'auto', despill_strength: 1,
      edge_refine: false, invert: false, longSide: '', segment: '', overlap: '', sceneCuts: true, gpu: 0,
      quantization: 'auto', offload: 'auto', vae: 'auto', seed: 1234, extra: [], alphaMode: 'straight', outDir: '', root: '' };
    try { var s = JSON.parse(localStorage.getItem(STORE) || '{}'); for (var k in s) d[k] = s[k]; } catch (e) { /* první spuštění */ }
    return d;
  }
  function save() {
    try { localStorage.setItem(STORE, JSON.stringify(state)); } catch (e) { /* bez úložiště */ }
    if (typeof invalidateEstimates === 'function' && window.__agReady) { clearTimeout(save.t); save.t = setTimeout(invalidateEstimates, 300); }
  }

  // ------------------------------------------------------------------ host (ExtendScript)
  function evalHost(script) {
    return new Promise(function (resolve) {
      window.__adobe_cep__.evalScript(script, function (res) {
        try { resolve(JSON.parse(res)); } catch (e) { resolve({ ok: false, error: 'Host: ' + res }); }
      });
    });
  }

  // ------------------------------------------------------------------ TN Keyer
  function isRoot(dir) {
    try { return !!dir && fs.existsSync(path.join(dir, 'alphagen_studio', 'cli.py')); } catch (e) { return false; }
  }
  function findRoot() {
    var cands = [state.root];
    var appdata = process.env.APPDATA || path.join(os.homedir(), 'AppData', 'Roaming');
    [path.join(appdata, 'AlphaGenStudio', 'root.txt'), path.join(extDir(), 'root.txt')].forEach(function (f) {
      try { cands.push(fs.readFileSync(f, 'utf8').replace(/^﻿/, '').trim()); } catch (e) { /* není */ }
    });
    cands.push(path.resolve(extDir(), '..', '..'));  // spuštěno přímo z repozitáře (after_effects/panel)
    for (var i = 0; i < cands.length; i++) if (isRoot(cands[i])) return cands[i];
    return '';
  }
  function extDir() {
    var p = window.__adobe_cep__.getSystemPath('extension') || '';
    return decodeURIComponent(p.replace(/^file:\/{2,3}/, ''));
  }
  function pythonExe(root) { return path.join(root, '.venv', 'Scripts', 'python.exe'); }

  var NOISE = /^(INFO |WARNING:|\S+\.py:\d+: \w*Warning|\s*untyped_storage|\s*warnings\.warn)/;
  var ROOT = '', INFO = null, child = null, cancelled = false, lastOutDir = '';

  function runCli(args, onEvent, onLine, background) {
    return new Promise(function (resolve) {
      var env = Object.assign({}, process.env, { PYTHONIOENCODING: 'utf-8', PYTHONUNBUFFERED: '1' });
      var proc = cp.spawn(pythonExe(ROOT), ['-m', 'alphagen_studio.cli'].concat(args),
        { cwd: ROOT, env: env, windowsHide: true });
      var buf = '', errTail = '';
      function feed(chunk) {
        buf += chunk.toString('utf8');
        var lines = buf.split(/\r?\n/);
        buf = lines.pop();
        lines.forEach(function (ln) {
          if (ln.indexOf('@@AGE ') === 0) {
            try { onEvent(JSON.parse(ln.slice(6))); } catch (e) { /* poškozený řádek */ }
          } else if (ln.trim() && onLine) onLine(ln);
        });
      }
      proc.stdout.on('data', feed);
      proc.stderr.on('data', function (d) { errTail = (errTail + d.toString('utf8')).slice(-3000); });
      proc.on('error', function (e) { resolve({ code: -1, err: String(e) }); });
      proc.on('close', function (code) { if (buf) feed('\n'); resolve({ code: code, err: errTail }); });
      if (!background) child = proc;
    });
  }

  function killChild() {
    if (!child) return;
    try { cp.execSync('taskkill /PID ' + child.pid + ' /T /F', { windowsHide: true }); } catch (e) { /* už neběží */ }
  }
  window.addEventListener('beforeunload', killChild);

  // ------------------------------------------------------------------ UI
  function msg(text, kind) {
    var m = $('msg');
    if (!text) { m.style.display = 'none'; return; }
    m.className = 'msg ' + (kind || 'info');
    m.textContent = text;
    m.style.display = 'block';
  }
  function log(text, level) {
    var d = document.createElement('div');
    if (level) d.className = level;
    d.textContent = text;
    var L = $('log');
    L.appendChild(d);
    while (L.childNodes.length > 400) L.removeChild(L.firstChild);
    L.scrollTop = L.scrollHeight;
  }
  function fmtNum(v, step) {
    var dec = step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3;
    return Number(v).toFixed(dec);
  }
  function fmtTime(s) {
    if (s == null) return '';
    s = Math.round(s);
    return s >= 3600 ? Math.floor(s / 3600) + ' h ' + Math.round((s % 3600) / 60) + ' min'
      : s >= 60 ? Math.floor(s / 60) + ' min ' + (s % 60) + ' s' : s + ' s';
  }

  function buildMatte() {
    var body = $('matteBody');
    MATTE.forEach(function (m) {
      if (m.k === 'edge_radius') {
        var c = document.createElement('label');
        c.className = 'check adv-expert';
        c.title = 'Snaps the matte edge to edges in the source image (guided filter). Helps with soft or upscaled mattes.';
        c.innerHTML = '<input type="checkbox" id="edgeRefine"> Refine edges from image';
        body.appendChild(c);
      }
      var row = document.createElement('div');
      row.className = 'row' + (m.lvl === 'expert' ? ' adv-expert' : '');
      row.innerHTML = '<span title="' + m.tip + '">' + m.label + '</span><output></output>' +
        '<input type="range" min="' + m.min + '" max="' + m.max + '" step="' + m.step + '">';
      var inp = row.querySelector('input'), out = row.querySelector('output');
      var v = state.touched[m.k] ? state.matte[m.k] : (m.k === 'temporal' ? PROFILE_TEMPORAL[state.profile] : m.def);
      inp.value = v;
      out.textContent = fmtNum(v, m.step) + m.unit;
      inp.addEventListener('input', function () {
        state.matte[m.k] = parseFloat(inp.value);
        state.touched[m.k] = true;
        out.textContent = fmtNum(inp.value, m.step) + m.unit;
        save();
      });
      inp.addEventListener('dblclick', function () {  // dvojklik = výchozí hodnota
        delete state.touched[m.k]; delete state.matte[m.k];
        var d = m.k === 'temporal' ? PROFILE_TEMPORAL[state.profile] : m.def;
        inp.value = d; out.textContent = fmtNum(d, m.step) + m.unit; save();
      });
      m.input = inp; m.out = out;
      body.appendChild(row);
    });
    var inv = document.createElement('label');
    inv.className = 'check adv-expert';
    inv.innerHTML = '<input type="checkbox" id="invert"> Invert matte (keep background)';
    body.appendChild(inv);
    var reset = document.createElement('button');
    reset.className = 'btn ghost small';
    reset.style.marginTop = '8px';
    reset.textContent = 'Reset refinement';
    reset.title = 'Back to defaults. Tip: double-click a slider resets just that one.';
    reset.onclick = function () {
      state.matte = {}; state.touched = {}; state.edge_refine = false; state.invert = false; save();
      MATTE.forEach(function (m) {
        var d = m.k === 'temporal' ? PROFILE_TEMPORAL[state.profile] : m.def;
        m.input.value = d; m.out.textContent = fmtNum(d, m.step) + m.unit;
      });
      $('edgeRefine').checked = false; $('invert').checked = false;
    };
    body.appendChild(reset);
    var hint = document.createElement('div');
    hint.className = 'hint';
    hint.textContent = 'Changed after keying? Press Key again – only re-exports, no recompute.';
    body.appendChild(hint);

    // despill strength do sekce barvy
    var ds = document.createElement('div');
    ds.className = 'row';
    ds.innerHTML = '<span title="How strongly the edge color is corrected.">Strength</span><output></output>' +
      '<input type="range" min="0" max="1" step="0.05">';
    var di = ds.querySelector('input'), dout = ds.querySelector('output');
    di.value = state.despill_strength; dout.textContent = fmtNum(di.value, 0.05);
    di.addEventListener('input', function () { state.despill_strength = parseFloat(di.value); dout.textContent = fmtNum(di.value, 0.05); save(); });
    $('despillRow').appendChild(ds);
  }

  function buildFormats() {
    var box = $('fmts');
    Object.keys(EXTRA_FORMATS).forEach(function (k) {
      var l = document.createElement('label');
      l.className = 'check';
      l.innerHTML = '<input type="checkbox" value="' + k + '"> ' + EXTRA_FORMATS[k];
      var cb = l.querySelector('input');
      cb.checked = state.extra.indexOf(k) >= 0;
      cb.onchange = function () {
        state.extra = Array.prototype.slice.call(box.querySelectorAll('input:checked')).map(function (x) { return x.value; });
        save();
      };
      box.appendChild(l);
    });
  }

  function setSeg(id, value, cb) {
    var seg = $(id);
    Array.prototype.forEach.call(seg.querySelectorAll('button'), function (b) {
      b.classList.toggle('on', b.getAttribute('data-v') === value);
      b.onclick = function () { cb(b.getAttribute('data-v')); };
    });
  }

  function applyMode() {
    setSeg('modeSeg', state.mode, function (v) { state.mode = v; save(); applyMode(); });
    setSeg('profileSeg', state.profile, function (v) {
      state.profile = v; save(); applyMode();
      MATTE.forEach(function (m) {  // výchozí anti-flicker se řídí profilem
        if (m.k === 'temporal' && !state.touched.temporal) { m.input.value = PROFILE_TEMPORAL[v]; m.out.textContent = fmtNum(PROFILE_TEMPORAL[v], m.step); }
      });
    });
    $('profileHint').textContent = PROFILE_HINT[state.profile] || '';
    setSeg('engineSeg', state.engine, function (v) { state.engine = v; save(); applyMode(); });
    $('engineHint').textContent = ENGINE_HINT[state.engine] || '';
    var sam = state.engine !== 'alphagen';
    $('promptRow').classList.toggle('hide', !sam);
    $('samEdgeRow').classList.toggle('hide', state.engine !== 'sam3');
    ['quantization', 'offload', 'vae', 'seed'].forEach(function (id) { $(id).parentNode.classList.toggle('hide', sam); });
    var simple = state.mode !== 'auto', expert = state.mode === 'expert';
    Array.prototype.forEach.call(document.querySelectorAll('.adv-simple'), function (e) { e.classList.toggle('hide', !simple); });
    Array.prototype.forEach.call(document.querySelectorAll('.adv-expert'), function (e) { e.classList.toggle('hide', !expert); });
  }

  function bindFields() {
    var map = { despill: 'despill', longSide: 'longSide', segment: 'segment', overlap: 'overlap', quantization: 'quantization',
      offload: 'offload', vae: 'vae', alphaMode: 'alphaMode' };
    Object.keys(map).forEach(function (id) {
      var el = $(id);
      el.value = state[map[id]];
      el.onchange = function () { state[map[id]] = el.value; save(); };
    });
    $('seed').value = state.seed;
    $('seed').onchange = function () { state.seed = parseInt($('seed').value, 10) || 0; save(); };
    $('prompt').value = state.prompt;
    $('prompt').onchange = function () { state.prompt = $('prompt').value.trim() || 'person'; $('prompt').value = state.prompt; save(); };
    $('samEdge').value = state.samEdge;
    $('samEdge').onchange = function () { state.samEdge = Math.max(6, Math.min(80, parseInt($('samEdge').value, 10) || 22)); $('samEdge').value = state.samEdge; save(); };
    $('outDir').value = state.outDir;
    $('outDir').onchange = function () { state.outDir = $('outDir').value.trim(); save(); };
    $('sceneCuts').checked = state.sceneCuts;
    $('sceneCuts').onchange = function () { state.sceneCuts = $('sceneCuts').checked; save(); };
    $('edgeRefine').checked = state.edge_refine;
    $('edgeRefine').onchange = function () { state.edge_refine = $('edgeRefine').checked; save(); };
    $('invert').checked = state.invert;
    $('invert').onchange = function () { state.invert = $('invert').checked; save(); };
    $('gpu').onchange = function () { state.gpu = parseInt($('gpu').value, 10) || 0; save(); };
    Array.prototype.forEach.call(document.querySelectorAll('input[name=kind]'), function (r) {
      r.checked = r.value === state.kind;
      r.onchange = function () { if (r.checked) { state.kind = r.value; save(); } };
    });
  }

  // ------------------------------------------------------------------ výběr vrstvy
  var selection = null;
  function describeLayers(sel) {
    var box = $('layerInfo');
    if (!sel || !sel.ok) { box.innerHTML = '<span class="bad">' + esc(sel ? sel.error : 'No composition') + '</span>'; return; }
    if (!sel.layers.length) { box.textContent = 'Select a video layer in “' + sel.comp + '”.'; return; }
    var html = '';
    sel.layers.forEach(function (l) {
      if (!l.ok) { html += '<div class="meta">' + esc(l.name) + ' – skipped (' + esc(l.error) + ')</div>'; return; }
      var n = l.outFrame - l.inFrame;
      html += '<div class="name">' + esc(l.name) + (l.hasResult ? ' <span style="color:var(--ok)">✔</span>' : '') + '</div>' +
        '<div class="meta">' + l.width + '×' + l.height + ' · ' + n + ' frames (' + (n / l.fps).toFixed(1) + ' s) · ' +
        'frames ' + l.inFrame + '–' + (l.outFrame - 1) + (l.timeRemap ? ' · time remap: whole clip' : '') + '</div>' +
        '<div class="meta est" data-k="' + esc(estKey(l)) + '">' + esc(estCache[estKey(l)] || '') + '</div>';
    });
    box.innerHTML = html;
    scheduleEstimate();
    var good = sel.layers.filter(function (l) { return l.ok; }).length;
    $('runBtn').textContent = good > 1 ? 'Key ' + good + ' selected layers' : 'Key selected layer';
  }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }

  // ---------------------------------------------------------------- odhad času
  var estCache = {}, estTimer = null, estBusy = false;
  function estKey(l) { return [l.file, l.inFrame, l.outFrame, state.mode, state.profile, JSON.stringify(overrides(false))].join('|'); }
  function scheduleEstimate() { clearTimeout(estTimer); estTimer = setTimeout(runEstimates, 400); }
  function runEstimates() {
    if (!ROOT || !INFO || child || estBusy || !selection || !selection.ok) return;
    var todo = selection.layers.filter(function (l) { return l.ok && estCache[estKey(l)] === undefined; });
    if (!todo.length) return;
    var l = todo[0], key = estKey(l);
    estBusy = true;
    var cfg = path.join(os.tmpdir(), 'alphagen_ae_est_' + process.pid + '.json');
    fs.writeFileSync(cfg, JSON.stringify(overrides(false)), 'utf8');
    var res = null;
    runCli(['estimate', l.file, '--engine', state.engine, '--prompt', state.prompt, '--in', String(l.inFrame), '--out', String(l.outFrame), '--profile', state.profile,
      '--settings-json', cfg, '--gpu', String(state.mode === 'expert' ? state.gpu : 0)], function (ev) { if (ev.ev === 'estimate') res = ev; }, null, true)
      .then(function () {
        estBusy = false;
        estCache[key] = !res ? '' : res.cached ? '✔ Already computed – Key only re-exports (seconds)'
          : res.seconds != null ? '≈ ' + fmtTime(res.seconds) + ' on this PC · matte at ' + res.work.replace('x', '×')
          : 'Matte at ' + res.work.replace('x', '×') + ' · time estimate after the first job';
        Array.prototype.forEach.call(document.querySelectorAll('.est'), function (e) {
          if (e.getAttribute('data-k') === key) e.textContent = estCache[key];
        });
        runEstimates();
      });
  }
  function invalidateEstimates() { estCache = {}; lastSelKey = ''; poll(); }

  var lastSelKey = '';
  function poll() {
    if (child || document.hidden) return;
    evalHost('agGetSelection()').then(function (sel) {
      var key = JSON.stringify(sel);
      if (key !== lastSelKey) { lastSelKey = key; selection = sel; describeLayers(sel); }
    });
  }

  // ------------------------------------------------------------------ úloha
  function engineOk(e) {
    if (!INFO) return false;
    return INFO.engines ? !!(INFO.engines[e] && INFO.engines[e].ok) : e === 'alphagen' && INFO.models_ok;
  }

  function overrides(quick) {
    var o = { seed: state.seed, engine: state.engine, sam_prompt: state.prompt };
    if (state.engine === 'sam3' && state.mode === 'expert') o.sam_edge = state.samEdge;
    if (quick) return o;
    if (state.mode !== 'auto') {
      o.matte = {};
      MATTE.forEach(function (m) { if (state.touched[m.k] && (m.lvl === 'simple' || state.mode === 'expert')) o.matte[m.k] = state.matte[m.k]; });
    }
    if (state.mode === 'expert') {
      o.matte.edge_refine = state.edge_refine;
      o.matte.invert = state.invert;
      if (state.despill === 'auto') o.auto_despill = true;
      else { o.auto_despill = false; o.matte.despill = state.despill; }
      o.matte.despill_strength = state.despill_strength;
      if (state.longSide !== '') o.long_side = parseInt(state.longSide, 10);
      if (state.segment !== '') o.segment_frames = parseInt(state.segment, 10);
      if (state.overlap !== '') o.overlap = parseInt(state.overlap, 10);
      o.scene_cuts = state.sceneCuts;
      o.quantization = state.quantization; o.offload = state.offload; o.vae = state.vae;
      o.export = { alpha_mode: state.alphaMode };
    }
    return o;
  }

  function outputDir(sel) {
    if (state.mode === 'expert' && state.outDir) return state.outDir;
    if (sel.projectDir) return path.join(sel.projectDir, 'AlphaGen');
    return path.join((INFO && INFO.output_dir) || path.join(os.homedir(), 'Documents'), 'After Effects');
  }

  function safeName(s) { return String(s).replace(/\.[^.]+$/, '').replace(/[^\w\-]+/g, '_').slice(0, 40) || 'layer'; }
  function stamp() { var d = new Date(); return ('0' + d.getHours()).slice(-2) + ('0' + d.getMinutes()).slice(-2) + ('0' + d.getSeconds()).slice(-2); }

  function setRunning(on) {
    $('runBtn').disabled = on; $('quickBtn').disabled = on; $('cancelBtn').disabled = !on;
    $('progress').style.display = on ? 'block' : $('progress').style.display;
  }

  function keyLayer(l, sel, quick, idx, count) {
    var kind = quick ? 'luma' : state.kind;
    var a = l.inFrame, b = l.outFrame;
    if (quick) { var n = Math.min(49, b - a); a = Math.max(l.inFrame, Math.min(l.outFrame - n, l.ctiFrame - 24)); b = a + n; }
    var main = kind === 'luma' ? 'matte_h264' : 'prores4444';
    var formats = [main];
    if (!quick && state.mode === 'expert') state.extra.forEach(function (f) { if (formats.indexOf(f) < 0) formats.push(f); });
    var dir = outputDir(sel);
    lastOutDir = dir;
    try { fs.mkdirSync(dir, { recursive: true }); } catch (e) { /* zápis selže níž s chybou */ }
    var cfg = path.join(os.tmpdir(), 'alphagen_ae_' + process.pid + '.json');
    fs.writeFileSync(cfg, JSON.stringify(overrides(quick)), 'utf8');
    var base = safeName(l.item) + '_L' + l.layerId + (quick ? '_quick' : '') + '_' + stamp();
    var args = ['run', l.file, '--engine', state.engine, '--prompt', state.prompt, '--in', String(a), '--out', String(b), '--profile', quick ? 'turbo' : state.profile,
      '--formats', formats.join(','), '--output', dir, '--base-name', base, '--json-events', '--settings-json', cfg,
      '--gpu', String(state.mode === 'expert' ? state.gpu : 0)];
    var prefix = count > 1 ? '[' + (idx + 1) + '/' + count + '] ' : '';
    $('stage').textContent = prefix + (quick ? 'Quick test – ' : '') + l.name;
    $('detail').textContent = (b - a) + ' frames';
    $('barFill').style.width = '0%';
    log('▶ ' + l.name + ' – frames ' + a + '–' + (b - 1) + (quick ? ' (quick test, Turbo, ' : ' (' + state.profile + ', ') + (state.engine === 'alphagen' ? 'AlphaGen' : (state.engine === 'sam3' ? 'SAM 3.1: ' : 'VideoMaMa: ') + state.prompt) + ')');
    var result = null, failure = null, phase = '';
    return runCli(args, function (ev) {
      if (ev.ev === 'stage') { phase = ev.text; $('stage').textContent = prefix + ev.text; log('▸ ' + ev.text); }
      else if (ev.ev === 'progress') {
        var p = ev.total ? ev.done / ev.total : 0;
        $('barFill').style.width = (p * 100).toFixed(1) + '%';
        $('detail').textContent = (ev.detail || '') + (ev.eta ? ' · ~' + fmtTime(ev.eta) + ' left' : '');
      } else if (ev.ev === 'log') { if (ev.level !== 'DEBUG' && !NOISE.test(ev.msg)) log(ev.msg, ev.level); }
      else if (ev.ev === 'finished') result = ev.report;
      else if (ev.ev === 'failed') failure = ev;
    }, function (line) { if (!NOISE.test(line)) log(line); }).then(function (r) {
      child = null;
      try { fs.unlinkSync(cfg); } catch (e) { /* nic */ }
      if (cancelled) throw new Error('Cancelled.');
      if (failure) throw new Error(failure.message + (failure.suggestions && failure.suggestions.length ? '\n→ ' + failure.suggestions.join('\n→ ') : ''));
      if (!result) throw new Error('TN Keyer ended without a result (code ' + r.code + '). ' + (r.err || '').split('\n').slice(-4).join(' '));
      var file = result.outputs && result.outputs[main];
      return evalHost('agPlaceResult(' + JSON.stringify({ compId: l.compId, layerId: l.layerId, file: file, inFrame: a,
        fps: l.fps, kind: kind }) + ')').then(function (res) {
        if (!res.ok) throw new Error('Placing the result failed: ' + res.error);
        log('✔ ' + l.name + ': ' + res.note, 'OK');
        return res;
      });
    });
  }

  function start(quick) {
    msg('');
    if (!ROOT) { msg('TN Keyer was not found. Run install.bat from the TN Keyer folder, or set it in Log → TN Keyer folder….', 'err'); return; }
    if (INFO && !engineOk(state.engine)) { msg('Models for this engine are missing – Log → Open app → Models (SAM 3.1 is 2 GB, VideoMaMa 6.3 GB, no account needed).', 'err'); return; }
    evalHost('agGetSelection()').then(function (sel) {
      selection = sel; describeLayers(sel);
      if (!sel.ok) { msg(sel.error, 'err'); return; }
      var layers = sel.layers.filter(function (l) { return l.ok; });
      if (!layers.length) { msg('Select a video layer (footage from a file) in the composition.', 'err'); return; }
      if (quick) layers = layers.slice(0, 1);
      cancelled = false;
      setRunning(true);
      $('secLog').open = $('secLog').open || false;
      var t0 = Date.now(), done = 0, errors = [];
      var chain = Promise.resolve();
      layers.forEach(function (l, i) {
        chain = chain.then(function () {
          if (cancelled) return;
          return keyLayer(l, sel, quick, i, layers.length).then(function () { done++; }, function (e) {
            errors.push(l.name + ': ' + e.message); log('✖ ' + l.name + ': ' + e.message, 'ERROR');
          });
        });
      });
      chain.then(function () {
        setRunning(false);
        $('barFill').style.width = '100%';
        var took = fmtTime((Date.now() - t0) / 1000);
        if (cancelled) { $('stage').textContent = 'Cancelled'; msg('Cancelled. Finished segments are kept – pressing Key again continues.', 'info'); }
        else if (errors.length) { $('stage').textContent = 'Finished with errors'; msg(errors.join('\n'), 'err'); }
        else {
          $('stage').textContent = (quick ? 'Quick test done' : 'Done') + ' – ' + took;
          $('detail').textContent = '';
          msg(quick ? 'Quick test placed as Track Matte (Turbo, 2 s around the time indicator). Press “Key selected layer” for the whole layer.'
            : done + ' layer(s) keyed in ' + took + '. Adjust the refinement and press Key again – re-export only, seconds.', 'ok');
        }
        estCache = {}; lastSelKey = ''; poll();
      });
    });
  }

  // ------------------------------------------------------------------ start
  function checkEnv() {
    ROOT = findRoot();
    if (!ROOT) {
      $('envDot').className = 'dot err'; $('envText').textContent = 'TN Keyer not found';
      return;
    }
    $('envText').textContent = 'checking GPU & models…';
    runCli(['info'], function (ev) { if (ev.ev === 'info') INFO = ev; }, null, true).then(function (r) {
      scheduleEstimate();
      if (!INFO) {
        $('envDot').className = 'dot err';
        $('envText').textContent = 'TN Keyer not installed (run setup.bat)';
        log('info failed: ' + (r.err || '').slice(-500), 'ERROR');
        return;
      }
      var g = INFO.gpus[0];
      var gsel = $('gpu'); gsel.innerHTML = '';
      INFO.gpus.forEach(function (x) { var o = document.createElement('option'); o.value = x.index; o.textContent = x.label; gsel.appendChild(o); });
      gsel.value = state.gpu;
      var other = ['sam3', 'alphagen', 'videomama'].filter(engineOk)[0];
      if (!engineOk(state.engine) && other) { state.engine = other; save(); applyMode(); }  // stažený jen jeden engine
      var anyOk = !!other;
      var ok = anyOk && INFO.env_ok && INFO.gpus.length && INFO.ffmpeg;
      $('envDot').className = 'dot ' + (ok ? 'ok' : 'warn');
      $('envText').textContent = ok ? (g ? g.label.replace(/^\[\d+\]\s*/, '').replace(/\s*\(.*\)$/, '') : '') + ' · v' + INFO.version
        : !INFO.gpus.length ? 'No NVIDIA GPU' : !anyOk ? 'Models missing' : 'Environment incomplete';
      $('envText').title = ROOT + '\nRAM ' + INFO.ram_free_gb + ' / ' + INFO.ram_total_gb + ' GB free' +
        '\nAlphaGen: ' + (engineOk('alphagen') ? 'ready' : 'models not downloaded') + '\nSAM 3.1: ' + (engineOk('sam3') ? 'ready' : 'not installed') + '\nVideoMaMa: ' + (engineOk('videomama') ? 'ready' : 'not downloaded');
      log('TN Keyer ' + INFO.version + ' at ' + ROOT);
    });
  }

  // host.jsx se načte při otevření panelu; po aktualizaci panelu ho načteme znovu (bez restartu AE)
  window.__adobe_cep__.evalScript('\$.evalFile(' + JSON.stringify(path.join(extDir(), 'host', 'host.jsx').replace(/\\/g, '/')) + ')', function () {});
  buildMatte();
  buildFormats();
  bindFields();
  applyMode();
  $('runBtn').onclick = function () { start(false); };
  $('quickBtn').onclick = function () { start(true); };
  $('cancelBtn').onclick = function () { cancelled = true; $('stage').textContent = 'Cancelling…'; killChild(); };
  $('openOut').onclick = function () { if (lastOutDir) cp.spawn('explorer.exe', [lastOutDir], { detached: true }); };
  $('locate').onclick = function () {
    var r = window.cep.fs.showOpenDialogEx(false, true, 'TN Keyer folder (contains start.bat)', ROOT || '');
    if (r && r.data && r.data[0]) {
      var d = decodeURIComponent(r.data[0].replace(/^file:\/{2,3}/, ''));
      if (isRoot(d)) { state.root = d; save(); checkEnv(); msg('TN Keyer: ' + d, 'ok'); }
      else msg('That folder does not contain TN Keyer (alphagen_studio\\cli.py).', 'err');
    }
  };
  $('openApp').onclick = function () {
    if (!ROOT) return;
    cp.spawn(path.join(ROOT, '.venv', 'Scripts', 'pythonw.exe'), ['-m', 'alphagen_studio'], { cwd: ROOT, detached: true, stdio: 'ignore' }).unref();
  };
  try {  // diagnostika: panel se načetl (podepsaná verze nemá ladicí port)
    var cfgDir = path.join(process.env.APPDATA || os.homedir(), 'AlphaGenStudio');
    fs.mkdirSync(cfgDir, { recursive: true });
    fs.writeFileSync(path.join(cfgDir, 'panel_loaded.txt'), new Date().toISOString() + ' AE ' +
      (window.__adobe_cep__.getHostEnvironment ? JSON.parse(window.__adobe_cep__.getHostEnvironment()).appVersion : '?') +
      ' signed=' + fs.existsSync(path.join(extDir(), 'META-INF', 'signatures.xml')) + ' ext=' + extDir() + '\r\n', 'utf8');
  } catch (e) { /* jen diagnostika */ }
  window.__agReady = true;
  checkEnv();
  poll();
  setInterval(poll, 1500);
})();
