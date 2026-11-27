/* AlphaGen Studio – After Effects panel, ExtendScript side.
 * ES3: no JSON object in older hosts → own tiny serializer. All functions return a JSON string. */

function ag_q(s) {
    s = String(s);
    var out = '"';
    for (var i = 0; i < s.length; i++) {
        var c = s.charAt(i), code = s.charCodeAt(i);
        if (c === '"' || c === '\\') out += '\\' + c;
        else if (code < 32) out += '\\u' + ('000' + code.toString(16)).slice(-4);
        else out += c;
    }
    return out + '"';
}

function ag_json(v) {
    if (v === null || v === undefined) return 'null';
    if (typeof v === 'number') return isFinite(v) ? String(v) : 'null';
    if (typeof v === 'boolean') return v ? 'true' : 'false';
    if (typeof v === 'string') return ag_q(v);
    if (v instanceof Array) {
        var a = [];
        for (var i = 0; i < v.length; i++) a.push(ag_json(v[i]));
        return '[' + a.join(',') + ']';
    }
    var parts = [];
    for (var k in v) if (v.hasOwnProperty(k)) parts.push(ag_q(k) + ':' + ag_json(v[k]));
    return '{' + parts.join(',') + '}';
}

function ag_err(msg) { return ag_json({ ok: false, error: msg }); }

function ag_comp() {
    var c = app.project ? app.project.activeItem : null;
    return (c && c instanceof CompItem) ? c : null;
}

/* Popis vybraných vrstev: zdrojový soubor a rozsah SNÍMKŮ ZDROJE, který je v kompozici vidět. */
function ag_describe(comp, layer) {
    var m = /^AlphaGen:(\d+)$/.exec(layer.comment || '');
    if (m) {  // vybrany vysledek AlphaGenu -> pracujeme s jeho originalem
        var orig = ag_findLayer(comp, parseInt(m[1], 10));
        if (!orig) return { ok: false, name: layer.name, error: 'AlphaGen result - its original layer is gone' };
        layer = orig;
    }
    var src = layer.source;
    if (!(layer instanceof AVLayer) || !src || !(src instanceof FootageItem) || !src.file)
        return { ok: false, name: layer.name, error: 'not a video footage layer' };
    if (src.mainSource.isStill) return { ok: false, name: layer.name, error: 'still image – needs video' };
    var fps = src.frameRate;
    var total = Math.round(src.duration * fps);
    var a = 0, b = total;
    var st = layer.stretch / 100.0, cti = -1;
    if (layer.timeRemapEnabled || st <= 0) {
        a = 0; b = total;  // přemapovaný / obrácený čas – bereme celý zdroj
    } else {
        var t0 = Math.max(layer.inPoint, 0), t1 = Math.min(layer.outPoint, comp.duration);
        a = Math.max(0, Math.floor((t0 - layer.startTime) / st * fps + 0.001));
        b = Math.min(total, Math.ceil((t1 - layer.startTime) / st * fps - 0.001));
        cti = Math.round((comp.time - layer.startTime) / st * fps);
    }
    if (b - a < 1) return { ok: false, name: layer.name, error: 'layer shows no frames of the clip' };
    if (cti < a || cti >= b) cti = Math.floor((a + b) / 2);
    return {
        ok: true, comp: comp.name, compId: comp.id, index: layer.index, layerId: layer.id, name: layer.name,
        file: src.file.fsName, item: src.name, fps: fps, total: total, inFrame: a, outFrame: b,
        width: src.width, height: src.height, timeRemap: layer.timeRemapEnabled, ctiFrame: cti,
        hasResult: ag_existing(comp, layer.id) !== null
    };
}

/* Výsledek AlphaGenu k vrstvě poznáme podle komentáře „AlphaGen:<id vrstvy>“. */
function ag_existing(comp, layerId) {
    for (var i = 1; i <= comp.numLayers; i++) {
        var l = comp.layer(i);
        if (l.comment === 'AlphaGen:' + layerId) return l;
    }
    return null;
}

function agGetSelection() {
    try {
        var comp = ag_comp();
        if (!comp) return ag_err('Open a composition and select a video layer.');
        var sel = comp.selectedLayers, out = [];
        var seen = {};
        for (var i = 0; i < sel.length; i++) {
            var d = ag_describe(comp, sel[i]);
            if (d.ok && seen[d.layerId]) continue;
            if (d.ok) seen[d.layerId] = true;
            out.push(d);
        }
        var proj = app.project.file ? app.project.file.parent.fsName : '';
        return ag_json({ ok: true, comp: comp.name, layers: out, projectDir: proj });
    } catch (e) { return ag_err(String(e)); }
}

function ag_findComp(id) {
    for (var i = 1; i <= app.project.numItems; i++) {
        var it = app.project.item(i);
        if (it instanceof CompItem && it.id === id) return it;
    }
    return null;
}

function ag_findLayer(comp, layerId) {
    for (var i = 1; i <= comp.numLayers; i++) if (comp.layer(i).id === layerId) return comp.layer(i);
    return null;
}

function ag_folder() {
    for (var i = 1; i <= app.project.numItems; i++) {
        var it = app.project.item(i);
        if (it instanceof FolderItem && it.name === 'AlphaGen') return it;
    }
    return app.project.items.addFolder('AlphaGen');
}

/* Vloží výsledek nad původní vrstvu, srovná ho snímek po snímku a nastaví průhlednost.
 * a = {compId, layerId, file, inFrame, fps, kind: "luma" | "rgba"} */
function agPlaceResult(a) {
    app.beginUndoGroup('AlphaGen Studio');
    try {
        var comp = ag_findComp(a.compId);
        if (!comp) return ag_err('The composition was closed or deleted.');
        var layer = ag_findLayer(comp, a.layerId);
        if (!layer) return ag_err('The original layer no longer exists.');
        var f = new File(a.file);
        if (!f.exists) return ag_err('Result file not found: ' + a.file);
        var io = new ImportOptions(f);
        var item = app.project.importFile(io);
        item.parentFolder = ag_folder();
        if (item.mainSource && item.mainSource.conformFrameRate !== undefined) item.mainSource.conformFrameRate = a.fps;
        if (a.kind === 'rgba' && item.mainSource) item.mainSource.alphaMode = AlphaMode.STRAIGHT;
        var old = ag_existing(comp, layer.id);  // opakované klíčování: starý výsledek nahradit
        if (old) {
            var oldItem = old.source;
            if (layer.trackMatteLayer === old && typeof layer.removeTrackMatte === 'function') layer.removeTrackMatte();
            old.remove();
            layer.enabled = true;  // předchozí RGBA výsledek původní vrstvu skryl
            if (oldItem && oldItem.usedIn.length === 0) oldItem.remove();
        }
        var m = comp.layers.add(item);
        m.comment = 'AlphaGen:' + layer.id;
        m.moveBefore(layer);
        m.stretch = layer.stretch;
        // snímek 0 výsledku = snímek a.inFrame zdroje
        m.startTime = layer.startTime + (a.inFrame / a.fps) * (layer.stretch / 100.0);
        m.inPoint = Math.max(layer.inPoint, m.inPoint);
        m.outPoint = Math.min(layer.outPoint, m.outPoint);
        if (layer.timeRemapEnabled) {  // přemapovaný čas: výsledek kopíruje stejné přemapování
            m.timeRemapEnabled = true;
            var srcP = layer.property('ADBE Time Remapping'), dst = m.property('ADBE Time Remapping');
            for (var k = dst.numKeys; k >= 1; k--) dst.removeKey(k);
            for (var j = 1; j <= srcP.numKeys; j++) dst.setValueAtTime(srcP.keyTime(j), srcP.keyValue(j));
            m.startTime = layer.startTime;
            m.inPoint = layer.inPoint; m.outPoint = layer.outPoint;
        }
        var note;
        if (a.kind === 'luma') {
            m.name = layer.name + ' - AlphaGen matte';
            if (typeof layer.setTrackMatte === 'function') {
                layer.setTrackMatte(m, TrackMatteType.LUMA);
            } else {
                layer.trackMatteType = TrackMatteType.LUMA;  // AE < 2023: matte must be directly above
            }
            m.enabled = false;
            note = 'Track Matte → Luma set on “' + layer.name + '”.';
        } else {
            m.name = layer.name + ' - AlphaGen keyed';
            if (typeof layer.removeTrackMatte === 'function') layer.removeTrackMatte();
            else layer.trackMatteType = TrackMatteType.NO_TRACK_MATTE;
            layer.enabled = false;
            note = 'Keyed layer added above, original hidden.';
        }
        return ag_json({ ok: true, layer: m.name, note: note });
    } catch (e) {
        return ag_err(String(e) + (e.line ? ' (line ' + e.line + ')' : ''));
    } finally {
        app.endUndoGroup();
    }
}
