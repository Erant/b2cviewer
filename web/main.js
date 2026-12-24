// b2cviewer UI: picks a subject file and (once rigged) one of its clip files from serve.py's index (or dropped local files),
// plays the clip, and drives the rig worker (posing, sorting) and the renderer.
import { Renderer } from './renderer.js';
import { kelvinRGB, hexRGB, placeLight, shadowFrustum } from './light.js';

const $ = id => document.getElementById(id);
const canvas = $('canvas');
let renderer;
try { renderer = new Renderer(canvas); } catch (e) { fail(e.message); throw e; }
const worker = new Worker('rig-worker.js', { type: 'module' });

const S = {
  index: null,
  dropped: null,         // { subject: {key, get}, clips: [{name, key, get}] } from opened / dropped local files
  loaded: { subject: null, clip: null, level: 0 },   // source keys and the LOD level currently in the worker
  info: null,            // the worker's 'loaded' message
  nframes: 0, bodies: null, W: null, Winv: null,
  frame: 0, shown: -1, playing: false, playT0: 0,
  ready: false, busy: false, needFrame: false, needSort: false, dirty: true,
  orbit: null, timing: null, loading: false,
  extra: {},             // clips a host page added at run time: { [subject name]: [{ name, label, source }] }
  lightTarget: null,     // the point the light circles when it does not follow the body (glTF world)
  lodAuto: false,        // Detail "auto": the level follows the subject's height on screen (maxScreenHeightPx)
  lodPending: null,      // { level, t }: an auto switch waiting to hold steady
  stream: null,          // a streamed web subject's lod-meta.json and fetched levels: { key, meta, levels, rig }
};

// ---------- status ----------

function status(msg, err = false) { $('status').textContent = msg; $('status').className = err ? 'err' : ''; }
function fail(msg) { status(msg, true); }
function progress(f) {
  const p = $('progress');
  p.classList.toggle('on', f !== null);
  if (f !== null) p.firstElementChild.style.width = `${Math.round(f * 100)}%`;
}
const fmt = x => x.toLocaleString('en-US');

function updateInfo() {
  const I = S.info;
  if (!I) { $('info').textContent = ''; return; }
  const lines = [
    `${fmt(I.n)} splats · SH ${I.degree}` + (I.nUnbound ? ` · ${fmt(I.nUnbound)} unbound` : ''),
    I.lodProblem ? `LOD chain not used: ${I.lodProblem}`
      : I.lods?.length > 1 ? `LOD ${I.level} of ${I.lods.length - 1} · ${I.lods[I.level].name}` : null,
    I.rigged ? `cage ${fmt(I.nv)} verts · ${fmt(I.nf)} tris · ${I.layers.join(', ')}`
             : I.id ? 'not rigged: the splat as b2crunner delivered it (b2crig: tools/export_gltf.py rig)' : 'a plain splat: no rig',
    !I.rigged ? null : I.clip ? `clip ${I.clip.name} · ${I.nframes} frames at ${I.clip.fps} fps` + (I.clip.residual ? '' : ' · no residual (plain skinning)')
           : 'no clip: the rest pose',
  ];
  if (S.timing) lines.push(`last frame: rig ${S.timing.rig.toFixed(0)} ms · sort ${S.timing.sort.toFixed(0)} ms`);
  $('info').textContent = lines.filter(x => x !== null).join('\n');
}

// ---------- worker ----------

let pendingLoad = null;
worker.onmessage = ({ data: m }) => {
  if (m.type === 'progress') { status(`${m.stage}…`); progress(m.f); }
  else if (m.type === 'loaded') { const p = pendingLoad; pendingLoad = null; p?.resolve(m); }
  else if (m.type === 'frame' || m.type === 'sort') {
    S.busy = false;
    if (m.type === 'frame') {
      renderer.setFace(m.face, S.info.nf);
      S.shown = m.fr;
      S.timing = { rig: m.msRig, sort: m.msSort };
      updateInfo();
    }
    renderer.setOrder(m.order);
    S.dirty = true;
  } else if (m.type === 'error') {
    console.error(m.stack);
    S.busy = false;
    if (pendingLoad) { const p = pendingLoad; pendingLoad = null; p.reject(new Error(m.error)); } else fail(m.error);
  }
};

function workerLoad(msg, transfer) {
  return new Promise((resolve, reject) => { pendingLoad = { resolve, reject }; worker.postMessage(msg, transfer); });
}

async function fetchBuf(url, label) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${label}: HTTP ${r.status}`);
  const total = +r.headers.get('Content-Length') || 0;
  if (!total || !r.body) return r.arrayBuffer();
  const out = new Uint8Array(total), reader = r.body.getReader();
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, got); got += value.length;
    status(`loading ${label} (${(got / 2 ** 20).toFixed(0)} / ${(total / 2 ** 20).toFixed(0)} MB)…`); progress(got / total);
  }
  return out.buffer;
}

// subject, clip: { key, get: label => Promise<ArrayBuffer> }; clip null = the rest pose; level: the LOD level (0 = the
// full splat; a level the subject lacks falls back to 0). Only changed files are sent.
async function load(subject, clip, level = 0) {
  if (S.loading) return;
  S.loading = true;
  setInputs(false);
  try {
    const newSubject = subject.key !== S.loaded.subject;
    if (level === 'auto')   // a .glb's chain is known once parsed: a new one opens at full detail, the check then switches
      level = subject.streamed ? autoLevel((await streamMeta(subject)).lods, screenHeightPx(newSubject))
        : newSubject ? 0 : autoLevel(S.info?.lods, screenHeightPx());
    const msg = { type: 'load', level }, transfer = [];
    if (subject.streamed) {   // the level's files are sent each time (copied: the page keeps them for the next switch)
      if (newSubject || level !== S.loaded.level) { msg.web = await streamedLevel(subject, level); msg.newSubject = newSubject; }
    } else if (newSubject) { msg.subject = await subject.get('subject'); transfer.push(msg.subject); }
    if (newSubject || (clip?.key ?? null) !== S.loaded.clip) {
      msg.clip = clip ? await clip.get('clip') : null;
      if (msg.clip) transfer.push(msg.clip);
    }
    progress(0);
    const info = await workerLoad(msg, transfer);
    S.loaded = { subject: subject.key, clip: clip?.key ?? null, level: info.level };
    if (info.splatTex) renderer.setSplats(info.splatTex, info.n);
    if (info.sh) renderer.setSH(info.sh, info.n, info.degree);
    if (newSubject) {
      setW(info.W);
      const r = info.render;   // b2ctrain's render settings from B2CRIG_rig
      $('maxGrowth').value = r.maxGrowth ?? 1.15;
      $('fade').checked = r.fadeEnd > r.fadeStart && r.fadeStart > 0;
      if ($('fade').checked) { $('fadeStart').value = r.fadeStart; $('fadeEnd').value = r.fadeEnd; }
      S.orbit = null;
    }
    S.info = info;
    fillLod(info);
    document.body.classList.toggle('unrigged', !info.rigged);   // hide what only a rig drives (index.html .rig)
    S.nframes = info.nframes;
    S.bodies = smoothBodies(info.bodies, info.nframes);
    if (!S.orbit) resetOrbit();   // another subject; otherwise keep the user's view
    S.frame = Math.min(S.frame, S.nframes - 1);
    if (info.clip) $('fps').value = info.clip.fps;
    $('slider').max = S.nframes - 1;
    $('residual').disabled = !info.clip?.residual;
    S.ready = true; S.needFrame = true; S.dirty = true; S.shown = -1;
    updateInfo(); updateFrameLabel();
    status(`Loaded in ${(info.ms / 1000).toFixed(1)} s.`);
  } catch (e) {
    console.error(e);
    fail(e.message);
    if (e.message.includes('clip')) S.loaded.clip = undefined;   // the worker kept its previous clip: reload next time
  } finally {
    progress(null);
    S.loading = false;
    setInputs(true);
  }
}

function setInputs(on) { for (const id of ['subject', 'clip', 'lod']) $(id).disabled = !on; }

// The current splat's LOD chain (SPEC 4.7, gltf.js lodChain; a streamed web subject's lod-meta.json): the row shows
// only when there are levels to pick. "auto" picks by the subject's height on screen.
function fillLod(info) {
  const L = info.lods || [];
  document.body.classList.toggle('lod', L.length > 1);
  const items = L.map((l, k) => ({ value: String(k), title: l.node === null ? l.name : `node ${l.node}: ${l.name}`,
    label: k ? `level ${k} · ${fmt(l.count)} splats · ≤ ${l.maxScreenHeightPx} px` : `full · ${fmt(l.count)} splats` }));
  if (L.length > 1) items.unshift({ value: 'auto', label: `auto (level ${info.level})`,
    title: 'the coarsest level meant for the subject\'s current height on screen (maxScreenHeightPx)' });
  fillSelect($('lod'), items, S.lodAuto && L.length > 1 ? 'auto' : String(info.level));
}

// The subject's height on screen in device pixels: the body's (smoothed) height at its distance along the view. A new
// subject (fresh: its orbit is about to be reset) fills 1 / 1.24 of the height (resetOrbit).
function screenHeightPx(fresh = false) {
  if (fresh || !S.bodies || !S.orbit) return canvas.height / 1.24;
  const fr = Math.max(S.shown, 0), o = S.orbit, f = (canvas.height / 2) / Math.tan(+$('fov').value * Math.PI / 360);
  const base = $('follow').checked ? bodyTarget(fr) : o.target, tgt = base.map((x, j) => x + o.pan[j]);
  const az = o.az * Math.PI / 180, el = o.el * Math.PI / 180;
  const back = [Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az)];
  const pos = tgt.map((x, j) => x + o.dist * back[j]), c = bodyTarget(fr);
  const depth = -[0, 1, 2].reduce((s, j) => s + (c[j] - pos[j]) * back[j], 0);
  return depth > 0.05 ? f * S.bodies.size[1] / depth : Infinity;
}

// SPEC 4.7: the coarsest level whose maxScreenHeightPx still covers h (0 = the full splat).
function autoLevel(lods, h) {
  let k = 0;
  (lods || []).forEach((l, j) => { if (j && l.maxScreenHeightPx >= h) k = j; });
  return k;
}

// Auto detail: switch when the wanted level holds for 0.4 s; a coarser level only once the subject is 15 % below its
// limit, so a zoom resting at a limit does not flip back and forth.
function lodAutoCheck(t) {
  const L = S.info?.lods;
  if (!S.lodAuto || !L || L.length < 2 || S.loading) { S.lodPending = null; return; }
  const h = screenHeightPx(), cur = S.info.level;
  let want = autoLevel(L, h);
  if (want > cur) want = Math.max(cur, autoLevel(L, h / 0.85));
  if (want === cur) { S.lodPending = null; return; }
  if (S.lodPending?.level !== want) { S.lodPending = { level: want, t }; return; }
  if (t - S.lodPending.t > 400) { S.lodPending = null; loadSelection(want, true); }
}

// ---------- streamed web subjects (b2cgltf SPEC 10.3: <name>.lods/ = lod-meta.json + <level>_0/ SOG folders) ----------

async function fetchJSON(u, label) { return JSON.parse(new TextDecoder().decode(await fetchBuf(u, label))); }

async function streamMeta(src) {
  if (S.stream?.key !== src.key) S.stream = { key: src.key, meta: null, levels: new Map(), rig: null };
  const c = S.stream;
  if (!c.meta) {
    const m = await fetchJSON(`${src.streamed}/lod-meta.json`, 'lod-meta.json');
    if (m.b2c?.version !== 1) throw new Error(`lod-meta.json: b2c version ${m.b2c?.version} (this viewer reads 1)`);
    c.meta = m;
    c.lods = m.b2c.levels.map((l, k) => ({ node: null, name: m.filenames[k].split('/')[0], count: l.count, maxScreenHeightPx: l.maxScreenHeightPx }));
  }
  return c;
}

// one level's files, named as its meta.json names them (the shared rig.glb too), for gltf.js parseSubject
async function streamedLevel(src, level) {
  const c = await streamMeta(src);
  if (!c.lods[level]) level = 0;
  if (!c.levels.has(level)) {
    const dir = c.meta.filenames[level].replace(/meta\.json$/, ''), label = `level ${level}`;
    const metaBuf = new Uint8Array(await fetchBuf(`${src.streamed}/${dir}meta.json`, label));
    const meta = JSON.parse(new TextDecoder().decode(metaBuf)), names = new Set();
    const walk = o => { if (o && typeof o === 'object') for (const [k, v] of Object.entries(o)) {
      if (k === 'files' && Array.isArray(v)) v.forEach(x => names.add(x));
      else if (k === 'file' && typeof v === 'string') names.add(v);
      else walk(v);
    } };
    walk(meta);
    const files = new Map([['meta.json', metaBuf]]);
    for (const n of names) files.set(n, new Uint8Array(await fetchBuf(`${src.streamed}/${dir}${n}`, `${label}: ${n}`)));
    if (meta.b2c?.rig) {
      c.rig ??= new Uint8Array(await fetchBuf(new URL(meta.b2c.rig, new URL(`${src.streamed}/${dir}`, location.href)).href, 'rig.glb'));
      files.set(meta.b2c.rig, c.rig);
    }
    c.levels.set(level, files);
  }
  return { files: c.levels.get(level), lods: c.lods, level };
}

// ---------- subjects and clips ----------

const url = p => `data/${p.split('/').map(encodeURIComponent).join('/')}`;
const served = p => ({ key: p, get: label => fetchBuf(url(p), label) });
const servedStream = p => ({ key: p, streamed: url(p) });   // a <name>.lods/ folder: fetched level by level

// { name, subject: source, clips: [{ name, label, source }] } for the selected entry
function entryOf(name = $('subject').value) {
  const e = baseEntryOf(name);
  if (e && S.extra[name]) e.clips = [...e.clips, ...S.extra[name]];
  return e;
}
function baseEntryOf(name) {
  if (name === '(dropped)' && S.dropped) return { name, subject: S.dropped.subject, clips: S.dropped.clips.map(c => ({ name: c.name, label: c.name, source: c })) };
  const s = S.index?.subjects.find(x => x.name === name);
  return s && { name: s.name, path: s.path, subject: s.streamed ? servedStream(s.path) : served(s.path),
    clips: s.clips.map(c => ({ name: c.name, label: `${c.name} · ${c.frames}f`, path: c.path, source: served(c.path) })) };
}

function fillSelect(sel, items, value) {
  sel.innerHTML = '';
  for (const it of items) {
    const o = document.createElement('option');
    o.value = it.value; o.textContent = it.label; o.title = it.title || ''; o.disabled = !!it.disabled;
    sel.appendChild(o);
  }
  if (value !== undefined && items.some(i => i.value === value && !i.disabled)) sel.value = value;
}

function fillSubjects(pref) {
  const items = (S.index?.subjects || []).map(s => ({ value: s.name, title: s.path,
    label: s.rigged ? `${s.name} (${s.clips.length} clips)` : `${s.name} (not rigged: splat only)` }));
  if (S.dropped) items.unshift({ value: '(dropped)', label: `local: ${S.dropped.subject.name}` });
  fillSelect($('subject'), items, pref);
}

function fillClips(pref) {
  const e = entryOf();
  fillSelect($('clip'), [{ value: '', label: 'rest pose' }, ...(e?.clips || []).map(c => ({ value: c.name, label: c.label, title: c.path || '' }))], pref);
  if (!pref && e?.clips.length) $('clip').value = e.clips[0].name;
}

// A/B partners: CLIP and CLIP_fix (e.g. a retarget fix exported next to the original clip). Swapping keeps the
// frame and the view; only the clip reloads.
function partnerOf(name) {
  const e = entryOf(); if (!e || !name) return null;
  const other = name.endsWith('_fix') ? name.slice(0, -4) : `${name}_fix`;
  return e.clips.some(c => c.name === other) ? other : null;
}
function updateAB() {
  const name = $('clip').value, other = partnerOf(name), badge = $('abBadge');
  $('abSwap').disabled = !other;
  badge.classList.toggle('on', !!other);
  badge.classList.toggle('fix', name.endsWith('_fix'));
  badge.textContent = other ? `${name.endsWith('_fix') ? 'FIXED' : 'ORIGINAL'} · ${name}` : '';
}
function swapAB() {
  const other = partnerOf($('clip').value);
  if (!other || S.loading) return;
  $('clip').value = other;
  loadSelection();
}

const lodChoice = () => $('lod').value === 'auto' ? 'auto' : +$('lod').value || 0;
// a subject's first level: auto for a streamed web subject (fetching less is its point), else the full splat
const defaultLod = () => entryOf()?.subject.streamed ? 'auto' : 0;

// level: a LOD level, or 'auto' (by the subject's height on screen); auto: the level is auto's pick (lodAutoCheck)
function loadSelection(level = lodChoice(), auto = level === 'auto') {
  const e = entryOf(); if (!e) return;
  S.lodAuto = auto;
  const clip = e.clips.find(c => c.name === $('clip').value);
  const lod = auto ? 'auto' : level;
  if (e.name !== '(dropped)') history.replaceState(null, '', `?${new URLSearchParams({ subject: e.name, clip: clip?.name ?? '', ...lod ? { lod } : {} })}`);
  else history.replaceState(null, '', location.pathname);
  lightURL();
  updateAB();
  load(e.subject, clip?.source ?? null, level).finally(() => window.dispatchEvent(new Event('b2cviewer:change')));
}

async function init() {
  try {
    S.index = await (await fetch('api/index')).json();
  } catch {
    status('No index (open this page through serve.py to browse b2crig/work). Open (or drop) a subject .glb or .sog and its clip files to view them.');
    return;
  }
  const subs = S.index.subjects, rigged = subs.filter(s => s.rigged);
  if (!subs.length) { status(`No subject files under ${S.index.root} (${S.index.where ?? '<subject>/gltf/*.glb'}). Open local files instead.`); return; }
  const q = new URLSearchParams(location.search);
  if (+q.get('crease') > 0) { $('crease').checked = true; $('creaseR').value = +q.get('crease'); }   // ?crease=0.04&creasefade=0.02
  if (q.has('creasefade')) $('creaseW').value = +q.get('creasefade');
  if (q.has('light')) try { setLightPanel(JSON.parse(q.get('light'))); } catch { status('?light= is not JSON; ignored', true); }
  if (q.get('panel') === '0') $('collapse').click();   // a host page's small frame (b2crunner's Animate tab)
  fillSubjects(q.get('subject') || (rigged[0] || subs[0]).name);
  fillClips(q.get('clip') ?? undefined);
  status(`${subs.length} subjects (${rigged.length} rigged) under ${S.index.root}`);
  loadSelection(q.get('lod') === 'auto' ? 'auto' : q.has('lod') ? +q.get('lod') || 0 : defaultLod());
}

$('subject').onchange = () => { fillClips(); loadSelection(defaultLod()); };
$('lod').onchange = () => loadSelection();

// A host page (b2canimate) adds clips it produced: `buf` is a .clip.glb or .clip.zip ArrayBuffer for `subject` (an
// entry name in the subject list). The clip is listed beside the subject's own and selected when that subject shows.
window.b2cviewerHost = {
  get subject() { return $('subject').value; },
  get clip() { return $('clip').value; },
  get level() { return S.info?.level ?? 0; },   // the LOD level shown (0 = the full splat), auto or picked
  get rigged() { return !!S.info?.rigged; },
  get index() { return S.index; },
  // the subject opened from this computer ('(dropped)'): { name, key, buf } or null
  async droppedSubject() { const d = S.dropped?.subject; return d && { name: d.name, key: d.key, buf: await d.get('subject') }; },
  addClip(subject, name, buf, label = name) {
    const key = `added:${subject}:${name}:${buf.byteLength}`;
    const source = { key, get: async () => buf.slice(0) };
    S.extra[subject] = [...(S.extra[subject] || []).filter(c => c.name !== name), { name, label, source }];
    if ($('subject').value === subject) { fillClips(name); loadSelection(); }
  },
};
$('clip').onchange = () => loadSelection();
$('abSwap').onclick = swapAB;

// ---------- local files (Open… or dropped): read in the browser, never uploaded ----------

function openFiles(files) {
  let subject = null;
  const clips = [];
  for (const f of files) {
    const src = { key: `local:${f.name}:${f.size}:${f.lastModified}`, get: () => f.arrayBuffer() };
    if (/\.clip\.(glb|zip)$/i.test(f.name)) clips.push({ ...src, name: f.name.replace(/\.clip\.(glb|zip)$/i, '') });
    else if (/\.(glb|sog)$/i.test(f.name)) subject = { ...src, name: f.name };
  }
  if (!subject && S.dropped && clips.length) subject = S.dropped.subject;   // more clips for the dropped subject
  if (!subject) { fail('Drop a subject .glb or .sog (and, if b2crig rigged it, its .clip.glb or .clip.zip files).'); return; }
  const sameSubject = $('subject').value === '(dropped)' && subject === S.dropped?.subject;   // only clips added: keep the level
  S.dropped = { subject, clips: clips.sort((a, b) => a.name < b.name ? -1 : 1) };
  fillSubjects('(dropped)'); fillClips();
  loadSelection(sameSubject ? undefined : 0);
}

const view = $('view');
view.addEventListener('dragover', e => { e.preventDefault(); $('drop').classList.add('on'); });
view.addEventListener('dragleave', () => $('drop').classList.remove('on'));
view.addEventListener('drop', e => { e.preventDefault(); $('drop').classList.remove('on'); openFiles(e.dataTransfer.files); });
$('open').onclick = () => $('openFile').click();
$('openFile').onchange = () => { const f = [...$('openFile').files]; $('openFile').value = ''; if (f.length) openFiles(f); };

// ---------- cameras ----------

// W maps the b2crunner frame (the posed data) to glTF world (+Y up, subject facing +Z). The orbit lives in glTF
// world; the renderer gets it in the b2crunner frame.
function setW(W) {   // column-major 4x4, rigid
  const R = [0, 1, 2].map(r => [0, 1, 2].map(c => W[c * 4 + r])), t = [W[12], W[13], W[14]];
  S.W = { R, t };
  const Ri = [0, 1, 2].map(r => [0, 1, 2].map(c => R[c][r]));
  S.Winv = { R: Ri, t: Ri.map(row => -(row[0] * t[0] + row[1] * t[1] + row[2] * t[2])) };
}
const apply = (T, p) => T.R.map((row, r) => row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + T.t[r]);

function smoothBodies(b, n) {
  // follow target: the body centroid in glTF world, smoothed over +-0.5 s so the camera glides instead of shaking
  const out = new Float32Array(n * 3), k = 8;
  for (let f = 0; f < n; f++) {
    let s = [0, 0, 0], c = 0;
    for (let g = Math.max(0, f - k); g <= Math.min(n - 1, f + k); g++, c++) for (let j = 0; j < 3; j++) s[j] += b[g * 6 + j];
    out.set(apply(S.W, s.map(x => x / c)), f * 3);
  }
  out.size = [0, 1, 2].map(r => Math.abs(S.W.R[r][0]) * b[3] + Math.abs(S.W.R[r][1]) * b[4] + Math.abs(S.W.R[r][2]) * b[5]);
  return out;
}

function resetOrbit() {
  const h = S.bodies ? Math.max(S.bodies.size[1], 0.5) : 1.8;
  const fov = +$('fov').value * Math.PI / 180;
  S.orbit = { az: 0, el: 5, dist: (0.62 * h) / Math.tan(fov / 2), pan: [0, 0, 0], target: bodyTarget(0) };
  S.needSort = true; S.dirty = true;
}

function bodyTarget(fr) {
  if (!S.bodies) return [0, 1, 0];
  const f = Math.min(Math.max(fr, 0), S.nframes - 1);
  return [S.bodies[f * 3], S.bodies[f * 3 + 1], S.bodies[f * 3 + 2]];
}

// OpenGL camera-to-world (columns right, up, back) + position -> the renderer's OpenCV world-to-camera
function glToCam(Rgl, pos) {
  const R = [Rgl[0][0], Rgl[1][0], Rgl[2][0], -Rgl[0][1], -Rgl[1][1], -Rgl[2][1], -Rgl[0][2], -Rgl[1][2], -Rgl[2][2]];
  const t = [0, 1, 2].map(r => -(R[r * 3] * pos[0] + R[r * 3 + 1] * pos[1] + R[r * 3 + 2] * pos[2]));
  return { R, t, pos };
}

// The orbit camera in the b2crunner frame (right / up stay in glTF world for panning).
function camera(fr, W, H) {
  const o = S.orbit || { az: 0, el: 5, dist: 3, pan: [0, 0, 0], target: [0, 1, 0] };
  const base = $('follow').checked ? bodyTarget(fr) : o.target;
  const tgt = base.map((x, j) => x + o.pan[j]);
  const az = o.az * Math.PI / 180, el = o.el * Math.PI / 180;
  const back = [Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az)];
  const pos = tgt.map((x, j) => x + o.dist * back[j]);
  const right = norm(cross([0, 1, 0], back)), up = cross(back, right);
  const Wi = S.Winv || { R: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], t: [0, 0, 0] }, rot = v => apply({ R: Wi.R, t: [0, 0, 0] }, v);
  const [r, u, b] = [rot(right), rot(up), rot(back)];
  const Rgl = [[r[0], u[0], b[0]], [r[1], u[1], b[1]], [r[2], u[2], b[2]]];
  const f = (H / 2) / Math.tan(+$('fov').value * Math.PI / 360);
  return { ...glToCam(Rgl, apply(Wi, pos)), fx: f, fy: f, cx: W / 2, cy: H / 2, right, up };
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); };

function sortView(fr) {
  const c = camera(fr, canvas.width, canvas.height);
  return [c.R[6], c.R[7], c.R[8], c.t[2]];
}

// orbit controls
let drag = null;
canvas.addEventListener('pointerdown', e => {
  canvas.setPointerCapture(e.pointerId);
  drag = S.keyL && +$('lightView').value && +$('lightType').value ? lightDragStart(e)
    : { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey || e.button === 1 };
  if (drag.light) lightDragTo(e, drag.far);
});
canvas.addEventListener('pointermove', e => {
  if (drag?.light) { lightDragTo(e, drag.far); return; }
  if (!drag || !S.orbit) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  const o = S.orbit;
  if (drag.pan) {
    const c = camera(S.shown < 0 ? 0 : S.shown, canvas.width, canvas.height);
    const k = o.dist * 2 * Math.tan(+$('fov').value * Math.PI / 360) / canvas.clientHeight;
    for (let j = 0; j < 3; j++) o.pan[j] += (-dx * c.right[j] + dy * c.up[j]) * k;
  } else {
    o.az -= dx * 0.3;
    o.el = Math.max(-89, Math.min(89, o.el + dy * 0.3));
  }
  S.needSort = true; S.dirty = true;
});
canvas.addEventListener('pointerup', () => { if (drag?.light) lightURL(); drag = null; });
canvas.addEventListener('contextmenu', e => e.preventDefault());
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  if (!S.orbit) return;
  S.orbit.dist = Math.max(0.1, S.orbit.dist * Math.exp(e.deltaY * 0.001));
  S.needSort = true; S.dirty = true;
}, { passive: false });
canvas.addEventListener('dblclick', () => resetOrbit());

$('follow').onchange = () => {
  if (!S.orbit) return;
  const fr = S.shown < 0 ? 0 : S.shown;
  if (!$('follow').checked) S.orbit.target = bodyTarget(fr).map((x, j) => x + S.orbit.pan[j]);
  S.orbit.pan = [0, 0, 0];
  S.needSort = true; S.dirty = true;
};
$('fov').addEventListener('input', () => { S.needSort = true; S.dirty = true; });

// ---------- playback ----------

function fps() { return Math.max(1, +$('fps').value || 30); }
function setFrame(f) {
  if (!S.nframes) return;
  S.frame = ((f % S.nframes) + S.nframes) % S.nframes;
  S.needFrame = true;
  updateFrameLabel();
}
function updateFrameLabel() {
  $('slider').value = S.frame;
  $('frameLabel').textContent = S.nframes ? `${S.frame + 1} / ${S.nframes}` : '–';
}
function setPlaying(p) {
  S.playing = p && S.nframes > 1;
  S.playT0 = performance.now() - S.frame / fps() * 1000;
  $('play').textContent = S.playing ? '❚❚' : '▶';
}
$('play').onclick = () => setPlaying(!S.playing);
$('slider').oninput = () => { setPlaying(false); setFrame(+$('slider').value); };
$('fps').onchange = () => setPlaying(S.playing);

// ---------- options ----------

for (const id of ['residual', 'maxGrowth']) $(id).addEventListener('change', () => { S.needFrame = true; S.dirty = true; });
for (const id of ['fade', 'fadeStart', 'fadeEnd', 'crease', 'creaseR', 'creaseW', 'degree', 'bg']) $(id).addEventListener('input', () => { S.dirty = true; });
$('collapse').onclick = () => { $('panel').classList.toggle('collapsed'); $('collapse').textContent = $('panel').classList.contains('collapsed') ? '▸' : '▾'; };

function frameOpts() { return { maxGrowth: +$('maxGrowth').value || 0, residual: $('residual').checked }; }

function renderOpts() {
  const bg = $('bg').value;
  return {
    fade: $('fade').checked ? [+$('fadeStart').value, +$('fadeEnd').value] : [0, 0],
    crease: $('crease').checked ? +$('creaseR').value || 0 : 0,
    creaseFade: +$('creaseW').value || 0,
    degree: +$('degree').value,
    bg: [1, 3, 5].map(i => parseInt(bg.slice(i, i + 2), 16) / 255),
    light: lightOpts(),
  };
}

// ---------- relighting (light.js) ----------

const LIGHT_IDS = ['lightView', 'normalMix', 'ambient', 'sky', 'ground', 'wrap', 'exposure', 'spec', 'shininess', 'linear', 'shoulder', 'dcOnly',
  'lightType', 'lightTint', 'lightPower', 'lightK', 'lightAz', 'lightEl', 'lightDist', 'lightRange', 'lightCone', 'lightSoft', 'lightFollow', 'lightWithCam', 'shadows', 'shadowStrength', 'shadowSoft', 'shadowBias'];
const LIGHT_OUT = { exposure: x => `×${(+x).toFixed(2)}`, lightPower: x => (+x).toFixed(1), lightK: x => `${x} K`, lightAz: x => `${x}°`,
  lightEl: x => `${x}°`, lightDist: x => `${(+x).toFixed(2)} m`, lightRange: x => +x ? `${(+x).toFixed(1)} m` : 'none' };
function lightOutputs() {
  for (const [id, f] of Object.entries(LIGHT_OUT)) $(`${id}Out`).textContent = f($(id).value);
  document.body.classList.toggle('lit', +$('lightView').value > 0);
}
for (const id of LIGHT_IDS) {
  $(id).addEventListener('input', () => { lightOutputs(); S.dirty = true; });
  $(id).addEventListener('change', lightURL);
}

// The panel's lighting values that differ from the defaults ({} = as captured); kept in the URL (?light=JSON) and the PNG
function lightPanel() {
  const o = {};
  for (const id of LIGHT_IDS) {
    const e = $(id), v = e.type === 'checkbox' ? e.checked : e.value;
    if (v !== (e.type === 'checkbox' ? e.defaultChecked : e.tagName === 'SELECT' ? [...e.options].find(x => x.defaultSelected)?.value ?? e.options[0].value : e.defaultValue)) o[id] = v;
  }
  return o;
}
function setLightPanel(o) {
  for (const [id, v] of Object.entries(o)) {
    if (!LIGHT_IDS.includes(id)) continue;
    if ($(id).type === 'checkbox') $(id).checked = !!v; else $(id).value = v;
  }
  lightOutputs(); S.dirty = true;
}
function lightURL() {
  const q = new URLSearchParams(location.search), o = lightPanel();
  if (Object.keys(o).length) q.set('light', JSON.stringify(o)); else q.delete('light');
  history.replaceState(null, '', `?${q}`);
}
$('lightFollow').addEventListener('change', () => { S.lightTarget = $('lightFollow').checked ? null : lightTarget(Math.max(S.shown, 0)); });
lightOutputs();

const lightParams = () => ({ az: +$('lightAz').value, el: +$('lightEl').value, dist: +$('lightDist').value, withCamera: $('lightWithCam').checked });
const lightTarget = fr => S.lightTarget || bodyTarget(fr);
const rotInv = v => apply({ R: S.Winv.R, t: [0, 0, 0] }, v);

// The light in the b2crunner frame: { pos, dir, target }
function lightPlaced(fr) {
  const tgt = lightTarget(fr), L = placeLight(lightParams(), tgt, S.orbit);
  return { pos: apply(S.Winv, L.pos), dir: rotInv(L.dir), target: apply(S.Winv, tgt) };
}

function lightOpts() {
  const view = +$('lightView').value;
  if (!view || !S.W) return { view: 0 };
  const fr = Math.max(S.shown, 0), R = S.W.R, linear = $('linear').checked, amb = +$('ambient').value;
  const type = +$('lightType').value, lights = [];
  let shadow = null;
  if (type) {
    const L = lightPlaced(fr), tint = hexRGB($('lightTint').value, linear), K = kelvinRGB(+$('lightK').value), pw = +$('lightPower').value;
    const col = [...K.map((k, j) => k * tint[j] * (type === 3 ? pw / 4 : pw)), type === 3 ? 0 : +$('lightRange').value];   // a sun's power at 1/4
    const outer = +$('lightCone').value * Math.PI / 180, inner = outer * (1 - +$('lightSoft').value);
    lights.push({
      pos: type === 3 ? [...L.dir, 0] : [...L.pos, 1], col,
      spot: type === 2 ? [...L.dir, Math.cos(outer)] : [0, 0, 0, -2], soft: [Math.max(Math.cos(inner), Math.cos(outer) + 1e-4)],
    });
    if ($('shadows').checked && S.info.rigged) {
      // the sphere around the posed body (its layer's centroid and box) and a margin for the other layers
      const b = S.info.bodies, o = Math.min(fr, S.nframes - 1) * 6;
      const centre = [b[o], b[o + 1], b[o + 2]], radius = 0.5 * Math.hypot(b[o + 3], b[o + 4], b[o + 5]) * 1.15 + 0.1;
      shadow = { ...shadowFrustum(type === 3 ? { dir: L.dir } : { pos: L.pos }, centre, radius, rotInv([0, 1, 0])),
        bias: +$('shadowBias').value / 100, soft: +$('shadowSoft').value, strength: +$('shadowStrength').value };
    }
  }
  return {
    view, normalMix: +$('normalMix').value,
    WR: [R[0][0], R[1][0], R[2][0], R[0][1], R[1][1], R[2][1], R[0][2], R[1][2], R[2][2]],
    sky: hexRGB($('sky').value, linear).map(x => x * amb), ground: hexRGB($('ground').value, linear).map(x => x * amb), up: rotInv([0, 1, 0]),
    wrap: +$('wrap').value, exposure: +$('exposure').value, spec: +$('spec').value, shininess: +$('shininess').value || 1,
    linear, shoulder: $('shoulder').checked, dcOnly: $('dcOnly').checked, lights, shadow,
  };
}

// the light's dot over the canvas
function updateLightDot(cam) {
  const dot = $('lightDot'), on = +$('lightView').value > 0 && +$('lightType').value > 0 && !!S.W;
  dot.classList.toggle('on', on);
  if (!on) return;
  const L = lightPlaced(Math.max(S.shown, 0)), p = L.pos, R = cam.R;
  const c = [0, 1, 2].map(r => R[r * 3] * p[0] + R[r * 3 + 1] * p[1] + R[r * 3 + 2] * p[2] + cam.t[r]);
  // off screen or behind the camera: pinned to the nearest edge (hollow), in the direction of the light
  let x, y, off = c[2] < 0.01;
  if (!off) { x = cam.fx * c[0] / c[2] + cam.cx; y = cam.fy * c[1] / c[2] + cam.cy; }
  else { const l = Math.hypot(c[0], c[1]) || 1; x = cam.cx + c[0] / l * 1e6; y = cam.cy + c[1] / l * 1e6; }
  // clamp (along the line from the view's centre) into the view, clear of the panel
  const k = canvas.clientWidth / canvas.width, cr = canvas.getBoundingClientRect(), pr = $('panel').getBoundingClientRect();
  const x0 = Math.max(12, pr.right - cr.left + 12), x1 = cr.width - 12, y0 = 12, y1 = cr.height - 12;
  const ox = (x0 + x1) / 2, oy = (y0 + y1) / 2, dx = x * k - ox, dy = y * k - oy;
  const s = Math.min(1, (x1 - ox) / Math.max(Math.abs(dx), 1e-9), (y1 - oy) / Math.max(Math.abs(dy), 1e-9));
  if (s < 1) off = true;
  dot.style.left = `${ox + dx * s}px`; dot.style.top = `${oy + dy * s}px`;
  const tc = L.target, tz = R[6] * tc[0] + R[7] * tc[1] + R[8] * tc[2] + cam.t[2];
  dot.classList.toggle('behind', !off && c[2] > tz);   // behind the body's centre
  dot.classList.toggle('off', off);
}

// Moving the light: the dot follows the cursor over the sphere of the light's distance around its target (on the
// near or the far half, whichever the light was on when the drag began).
function lightDragStart(e) {
  const cam = camera(Math.max(S.shown, 0), canvas.width, canvas.height), L = lightPlaced(Math.max(S.shown, 0));
  const fwd = [cam.R[6], cam.R[7], cam.R[8]];
  return { light: true, far: fwd.reduce((s, f, j) => s + f * (L.pos[j] - L.target[j]), 0) > 0 };
}
function lightDragTo(e, far) {
  const r = canvas.getBoundingClientRect(), k = canvas.width / canvas.clientWidth;
  const fr = Math.max(S.shown, 0), cam = camera(fr, canvas.width, canvas.height), R = cam.R;
  const x = ((e.clientX - r.left) * k - cam.cx) / cam.fx, y = ((e.clientY - r.top) * k - cam.cy) / cam.fy;
  const d = norm([0, 1, 2].map(j => R[j] * x + R[3 + j] * y + R[6 + j]));   // the ray, b2crunner frame
  const c = apply(S.Winv, lightTarget(fr)), oc = cam.pos.map((p, j) => p - c[j]), rad = +$('lightDist').value;
  const bq = oc.reduce((s, v, j) => s + v * d[j], 0), disc = bq * bq - (oc.reduce((s, v) => s + v * v, 0) - rad * rad);
  const t = disc >= 0 ? -bq + (far ? 1 : -1) * Math.sqrt(disc) : -bq;   // a miss: the ray's closest point, onto the sphere
  const off = norm(cam.pos.map((p, j) => p + t * d[j] - c[j]));
  const g = apply({ R: S.W.R, t: [0, 0, 0] }, off);   // glTF world
  let az = Math.atan2(g[0], g[2]) * 180 / Math.PI, el = Math.asin(Math.max(-1, Math.min(1, g[1]))) * 180 / Math.PI;
  if ($('lightWithCam').checked && S.orbit) { az -= S.orbit.az; el -= S.orbit.el; }
  $('lightAz').value = Math.round(((az % 360) + 540) % 360 - 180);
  $('lightEl').value = Math.round(Math.max(-89, Math.min(89, el)));
  lightOutputs(); S.dirty = true;
}
$('lightDot').addEventListener('pointerdown', e => {
  e.stopPropagation();
  $('lightDot').setPointerCapture(e.pointerId);
  drag = lightDragStart(e);
});
$('lightDot').addEventListener('pointermove', e => { if (drag?.light) lightDragTo(e, drag.far); });
$('lightDot').addEventListener('pointerup', () => { drag = null; lightURL(); });
$('lightDot').addEventListener('wheel', e => {
  e.preventDefault();
  const el = $('lightDist');
  el.value = Math.max(+el.min, Math.min(+el.max, +el.value * Math.exp(e.deltaY * 0.001)));
  lightOutputs(); S.dirty = true; lightURL();
}, { passive: false });

// ---------- save the view ----------

// A PNG of the canvas with a tEXt chunk "b2cviewer" holding JSON: the files loaded (paths under serve.py's root), the
// frame shown, the render options and the camera as a b2crig cameras.json entry in the b2crunner frame (rotation =
// camera -> world with columns right, up, back), so b2crig's tools/viewer_shot.py can render exactly this view.
const CRC = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; }
  return t;
})();
function crc32(bytes) {
  let c = 0xffffffff;
  for (const b of bytes) c = CRC[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function pngWithText(png, key, text) {
  const body = new TextEncoder().encode(`${key}\0${text}`);   // tEXt is Latin-1; JSON.stringify output here is ASCII
  const chunk = new Uint8Array(12 + body.length), dv = new DataView(chunk.buffer);
  dv.setUint32(0, body.length);
  chunk.set([0x74, 0x45, 0x58, 0x74], 4);   // "tEXt"
  chunk.set(body, 8);
  dv.setUint32(8 + body.length, crc32(chunk.subarray(4, 8 + body.length)));
  const ihdrEnd = 8 + 25;   // signature + IHDR (13-byte payload + length, type, crc)
  const out = new Uint8Array(png.length + chunk.length);
  out.set(png.subarray(0, ihdrEnd)); out.set(chunk, ihdrEnd); out.set(png.subarray(ihdrEnd), ihdrEnd + chunk.length);
  return out;
}

async function saveShot() {
  if (!S.ready || S.shown < 0) { status('Nothing to save yet.', true); return; }
  const W = canvas.width, H = canvas.height, fr = S.shown, cam = camera(fr, W, H);
  renderer.render(cam, renderOpts());   // the drawing buffer is preserved: read what this call drew
  const blob = await new Promise(r => canvas.toBlob(r, 'image/png'));
  const R = cam.R, sg = [1, -1, -1];   // OpenCV world -> camera (row-major) to OpenGL camera -> world columns
  const rotation = [0, 1, 2].map(i => [0, 1, 2].map(j => R[j * 3 + i] * sg[j]));
  const q = new URLSearchParams(location.search), e = entryOf();
  const meta = {
    subject: q.get('subject'), clip: S.info.clip?.name ?? null,
    subject_file: e?.path ?? S.loaded.subject, clip_file: e?.clips.find(c => c.name === $('clip').value)?.path ?? S.loaded.clip,
    frame: fr, width: W, height: H, lod: { level: S.info.level, node: S.info.lods?.[S.info.level]?.node ?? null },
    camera: { name: String(fr), fx: cam.fx, fy: cam.fy, cx: cam.cx, cy: cam.cy, rotation, position: cam.pos },
    orbit: S.orbit, follow: $('follow').checked, fov_deg: +$('fov').value,
    options: { ...renderOpts(), light: undefined, ...frameOpts() },
    lighting: +$('lightView').value ? { ...lightPanel(), note: 'viewer-only relighting (web/light.js); viewer_shot.py does not render it' } : null,
    url: location.href, saved: new Date().toISOString(),
  };
  const png = pngWithText(new Uint8Array(await blob.arrayBuffer()), 'b2cviewer', JSON.stringify(meta));
  const d = new Date(), p2 = x => String(x).padStart(2, '0');   // local time
  const stamp = `${d.getFullYear()}${p2(d.getMonth() + 1)}${p2(d.getDate())}-${p2(d.getHours())}${p2(d.getMinutes())}${p2(d.getSeconds())}`;
  const safe = s => String(s ?? 'local').replace(/[^\w.-]+/g, '_');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([png], { type: 'image/png' }));
  a.download = `b2cview_${safe(meta.subject)}_${safe(meta.clip ?? 'rest')}_f${String(fr).padStart(4, '0')}_${stamp}.png`;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  status(`Saved ${a.download}`);
}
$('shot').onclick = saveShot;

window.addEventListener('keydown', e => {
  if (e.key === 'o' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); $('openFile').click(); return; }
  if (e.target.tagName === 'INPUT' && e.target.type !== 'checkbox' && e.target.type !== 'range' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;
  const toggle = id => { const el = $(id); if (el.disabled) return; el.checked = !el.checked; el.dispatchEvent(new Event('change')); el.dispatchEvent(new Event('input')); };
  if (e.key === ' ') { e.preventDefault(); setPlaying(!S.playing); }
  else if (e.key === 'ArrowRight') { setPlaying(false); setFrame(S.frame + 1); }
  else if (e.key === 'ArrowLeft') { setPlaying(false); setFrame(S.frame - 1); }
  else if (e.key === 'r') toggle('residual');
  else if (e.key === 'f') toggle('follow');
  else if (e.key === 's') saveShot();
  else if (e.key === 'b') swapAB();
  else if (e.key === 'l') S.keyL = true;
});
window.addEventListener('keyup', e => { if (e.key === 'l') S.keyL = false; });
window.addEventListener('blur', () => { S.keyL = false; });

// ---------- loop ----------

new ResizeObserver(() => {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr));
  canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr));
  S.needSort = true; S.dirty = true;
}).observe(canvas);

function pump() {
  if (!S.ready || S.busy || S.loading) return;
  if (S.needFrame) {
    S.needFrame = false; S.needSort = false; S.busy = true;
    worker.postMessage({ type: 'frame', fr: S.frame, view: sortView(S.frame), opts: frameOpts() });
  } else if (S.needSort && S.shown >= 0) {
    S.needSort = false; S.busy = true;
    worker.postMessage({ type: 'sort', view: sortView(S.shown) });
  }
}

function tick(t) {
  if (S.playing && S.nframes) {
    const f = Math.floor((t - S.playT0) / 1000 * fps()) % S.nframes;
    if (f !== S.frame) setFrame(f);
  }
  pump();
  if (S.dirty && S.shown >= 0) {
    S.dirty = false;
    const cam = camera(S.shown, canvas.width, canvas.height);
    renderer.render(cam, renderOpts());
    updateLightDot(cam);
  }
  lodAutoCheck(t);
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
init();

// for scripted checks: the state and a way to wait for a settled frame
window.b2cviewer = { S, setFrame, setPlaying, renderer, camera, renderOpts,
  settled: () => S.ready && !S.loading && !S.busy && !S.needFrame && !S.needSort && S.shown === S.frame && !S.dirty };
