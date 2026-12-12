// Yapay Kaptan görselleştirici: 3D köprüüstü (AR katmanlı) + 2D harita + risk paneli + oynatma.
// Girdi: runs/<ad>/result.json  (kaptan/sim.py üretir).  Adres: /viewer/?run=/runs/<ad>/result.json
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { World, shipDims } from './scene3d.js?v=7';
import { buildOwnShip, Avatar, drawScreens } from './ownship.js?v=7';

// ---------- koordinatlar (kaptan/geo.py ile aynı) ----------
const LAT0 = 41.10, LON0 = 29.05, MLAT = 111132.0, MLON = 111320.0 * Math.cos(LAT0 * Math.PI / 180);
const toX = lon => (lon - LON0) * MLON, toY = lat => (lat - LAT0) * MLAT;
const D2R = Math.PI / 180;
const $ = id => document.getElementById(id);

const SHIP_TYPES = t => {
  if (t == null) return '?';
  if (t >= 80 && t <= 89) return 'Tanker'; if (t >= 70 && t <= 79) return 'Yük';
  if (t >= 60 && t <= 69) return 'Yolcu'; if (t === 52) return 'Römorkör'; if (t === 50) return 'Kılavuz';
  if (t === 37) return 'Gezi'; if (t === 36) return 'Yelkenli'; if (t === 30) return 'Balıkçı';
  if (t >= 40 && t <= 49) return 'Hızlı'; if (t === 31 || t === 32) return 'Çekici'; if (t === 35) return 'Askeri';
  if (t === 55) return 'Kolluk'; if (t === 51) return 'Arama-kurt.'; return 'Diğer';
};

// ---------- durum ----------
const S = { data: null, t: 0, t0: 0, t1: 0, playing: false, speed: 20, cam: 'bridge', yaw: 0, pitch: -2,
            showAR: true, showLabels: true, showGhost: true, follow: true };

// ---------- yardımcılar ----------
function bsearch(arr, t) { let lo = 0, hi = arr.length - 1; if (t <= arr[0]) return 0; if (t >= arr[hi]) return hi - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (arr[m] <= t) lo = m; else hi = m; } return lo; }
const lerp = (a, b, f) => a + (b - a) * f;
const alerp = (a, b, f) => { let d = ((b - a + 540) % 360) - 180; return (a + d * f + 360) % 360; };
function riskColor(r) { return r >= 60 ? '#f05252' : r >= 30 ? '#f5c542' : '#31c48d'; }
function fmtT(sec) { if (sec == null || !isFinite(sec)) return '–'; const s = Math.abs(sec), m = Math.floor(s / 60), r = Math.round(s % 60);
  return (sec < 0 ? '-' : '') + `${m}:${String(r).padStart(2, '0')}`; }
function fmtD(m) { if (m == null || !isFinite(m)) return '–'; return m >= 1000 ? (m / 1000).toFixed(2) + ' km' : Math.round(m) + ' m'; }
function utc(t) { const d = new Date(t * 1000); return d.toISOString().slice(11, 19); }
const AN_COL = { ters_yon: '#338ced', kanalda_durma: '#e76624', ais_karartma: '#00a888', konum_sicramasi: '#d28e05',
  hiz_tutarsizligi: '#e24d8b', ani_donus: '#0aac23', ani_hiz_degisimi: '#9887ef', pruva_rota_farki: '#eb6263' };
const anSeen = () => (S.data.anomalies || []).filter(a => a.t <= S.t);
const anActive = () => anSeen().filter(a => S.t <= a.t_end + 300);
function local(t) { const d = new Date((t + 3 * 3600) * 1000); return d.toISOString().slice(11, 19); }

// ---------- veri hazırlama ----------
function prepTrack(o) {
  const n = o.t.length; o.x = new Float64Array(n); o.y = new Float64Array(n);
  for (let i = 0; i < n; i++) { o.x[i] = toX(o.lon[i]); o.y[i] = toY(o.lat[i]); }
  return o;
}
function sampleTrack(o, t, maxGap = 40) {
  if (!o || !o.t.length || t < o.t[0] || t > o.t[o.t.length - 1]) return null;
  const i = bsearch(o.t, t), j = Math.min(i + 1, o.t.length - 1);
  if (o.t[j] - o.t[i] > maxGap) return null;
  const f = o.t[j] > o.t[i] ? (t - o.t[i]) / (o.t[j] - o.t[i]) : 0;
  const r = { x: lerp(o.x[i], o.x[j], f), y: lerp(o.y[i], o.y[j], f), heading: alerp(o.heading[i], o.heading[j], f), i, f };
  if (o.sog) r.sog = lerp(o.sog[i], o.sog[j], f);
  if (o.cpa) { r.cpa = lerp(o.cpa[i], o.cpa[j], f); r.tcpa = lerp(o.tcpa[i], o.tcpa[j], f); }
  return r;
}
function ownAt(t) {
  const o = S.data.own; const i = bsearch(o.t, t), j = Math.min(i + 1, o.t.length - 1);
  const f = o.t[j] > o.t[i] ? Math.min(1, Math.max(0, (t - o.t[i]) / (o.t[j] - o.t[i]))) : 0;
  const pick = k => (o[k] && o[k].length ? lerp(o[k][i], o[k][j] ?? o[k][i], f) : null);
  return { i, x: lerp(o.x[i], o.x[j], f), y: lerp(o.y[i], o.y[j], f), heading: alerp(o.heading[i], o.heading[j], f),
           cog: alerp(o.cog[i], o.cog[j], f), sog: pick('sog'), rot: pick('rot'), s: pick('s'), d: pick('d'),
           risk: pick('risk'), rc: pick('risk_collision'), rg: pick('risk_grounding'), rs: pick('risk_speed'), rm: pick('risk_maneuver'),
           intervened: o.intervened && o.intervened.length ? o.intervened[i] : false,
           tgt: o.risk_target ? o.risk_target[i] : null };
}
function targetRisk(tr, smp, L) {
  const pad = (L + tr.L) / 2, eff = smp.tcpa > 0 ? smp.cpa : smp.range;
  return 100 * Math.exp(-Math.max(eff - pad, 0) / 150) * Math.exp(-Math.max(smp.tcpa, 0) / 360) * (tr.large ? 1 : 0.4);
}

// ---------- 3D ----------
const canvas3 = $('c3d'); canvas3.tabIndex = 0; canvas3.addEventListener('pointerdown', () => canvas3.focus());
const renderer = new THREE.WebGLRenderer({ canvas: canvas3, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(55, 1, 0.5, 60000);
const W3 = new World(renderer, scene);
window.KAPTAN = { S, camera, W3 };   // hata ayıklama / sunum: KAPTAN.S.fixCam = {p:[x,y,z], t:[x,y,z]}
const orbit = new OrbitControls(camera, canvas3); orbit.enabled = false; orbit.maxPolarAngle = Math.PI * 0.49;

const W = (x, y, h = 0) => new THREE.Vector3(x, h, -y);       // dünya (x doğu, y kuzey) -> three

function polyline(latArr, lonArr, color, h = 0.6, dashed = false, opacity = 1) {
  const pts = latArr.map((la, i) => W(toX(lonArr[i]), toY(la), h));
  const g = new THREE.BufferGeometry().setFromPoints(pts);
  const m = dashed ? new THREE.LineDashedMaterial({ color, dashSize: 60, gapSize: 40, transparent: true, opacity })
                   : new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity });
  const l = new THREE.Line(g, m); if (dashed) l.computeLineDistances(); return l;
}

function makeShipOld(L, B, color, kind = 'ship') {
  const g = new THREE.Group();
  const fb = kind === 'small' ? Math.max(1.5, 0.1 * L) : Math.min(Math.max(0.07 * L, 4), 18); // fribord
  const sh = new THREE.Shape();
  const hl = L / 2, hb = B / 2, bow = Math.min(B * 1.2, L * 0.25);
  sh.moveTo(-hb, -hl); sh.lineTo(hb, -hl); sh.lineTo(hb, hl - bow); sh.quadraticCurveTo(hb * 0.9, hl - bow * 0.2, 0, hl);
  sh.quadraticCurveTo(-hb * 0.9, hl - bow * 0.2, -hb, hl - bow); sh.closePath();
  const hullGeo = new THREE.ExtrudeGeometry(sh, { depth: fb, bevelEnabled: false });
  hullGeo.rotateX(-Math.PI / 2);         // şekil y -> -z (ileri), ekstrüzyon -> yukarı
  const hull = new THREE.Mesh(hullGeo, new THREE.MeshPhongMaterial({ color }));
  g.add(hull);
  const deck = new THREE.Mesh(new THREE.ShapeGeometry(sh).rotateX(-Math.PI / 2),
    new THREE.MeshPhongMaterial({ color: kind === 'own' ? '#7a2a22' : '#55606e' }));
  deck.position.y = fb + 0.05; g.add(deck);
  if (kind !== 'small') {             // kıç üstyapı (köprüüstü)
    const hs = Math.max(0.09 * L, 8), ws = B * 0.9, ls = Math.max(0.1 * L, 6);
    const sup = new THREE.Mesh(new THREE.BoxGeometry(ws, hs, ls), new THREE.MeshPhongMaterial({ color: '#eef1f4' }));
    sup.position.set(0, fb + hs / 2, hl - 0.12 * L - ls / 2); g.add(sup);
    const fun = new THREE.Mesh(new THREE.BoxGeometry(ws * 0.25, hs * 0.5, ls * 0.35), new THREE.MeshPhongMaterial({ color: '#333' }));
    fun.position.set(0, fb + hs * 1.2, hl - 0.06 * L); g.add(fun);
  }
  g.userData = { L, B, fb };
  return g;
}
function placeShip(m, x, y, heading) { m.position.copy(W(x, y, 0)); m.rotation.y = -heading * D2R; }

// AR halkası (güvenlik elipsi)
function makeRing(color) {
  const m = new THREE.Mesh(new THREE.RingGeometry(0.92, 1, 64), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.55, side: THREE.DoubleSide, depthWrite: false }));
  m.rotation.x = -Math.PI / 2; m.position.y = 0.8; return m;
}

let world = null;
function buildWorld() {
  if (world) scene.remove(world);
  world = new THREE.Group(); scene.add(world);
  const D = S.data, ch = D.chart || {};
  if (ch.lane_lo) world.add(polyline(ch.lane_lo[0], ch.lane_lo[1], '#cfe6ff', 0.5, true, 0.6));
  if (ch.lane_hi) world.add(polyline(ch.lane_hi[0], ch.lane_hi[1], '#cfe6ff', 0.5, true, 0.6));
  S.planLine = ch.plan ? polyline(ch.plan[0], ch.plan[1], '#3cff9b', 0.9) : null;
  if (S.planLine) world.add(S.planLine);
  S.ghostLine = D.ghost ? polyline(D.ghost.lat, D.ghost.lon, '#ff9f43', 0.7, false, 0.8) : null;
  if (S.ghostLine) world.add(S.ghostLine);
  // köprüler (gerçekçi model, bir kez kurulur)
  if (!W3.bridges.length) for (const b of ch.bridges || []) W3.addBridge(b, toX, toY);
  for (const b of []) {
    const bx = toX(b.lon), by = toY(b.lat), h = b.height, span = b.span;
    const ang = (b.heading + 90) * D2R, ux = Math.sin(ang), uy = Math.cos(ang);
    const grp = new THREE.Group();
    const mat = new THREE.MeshPhongMaterial({ color: '#d9dde3' });
    for (const sgn of [-1, 1]) {
      const tw = new THREE.Mesh(new THREE.BoxGeometry(14, h + 110, 14), mat);
      tw.position.copy(W(bx + sgn * ux * span / 2, by + sgn * uy * span / 2, (h + 110) / 2)); grp.add(tw);
    }
    const deck = new THREE.Mesh(new THREE.BoxGeometry(span + 600, 4, 30), mat);
    deck.position.copy(W(bx, by, h)); deck.rotation.y = -ang + Math.PI / 2; grp.add(deck);
    // ana kablo (parabol)
    const pts = [];
    for (let k = -1.2; k <= 1.2001; k += 0.05) {
      const u = k * span / 2, z = h + 110 - 105 * (1 - Math.min(1, (k * k)));
      pts.push(W(bx + ux * u, by + uy * u, Math.abs(k) <= 1 ? z : h + 110 - (Math.abs(k) - 1) * 500));
    }
    grp.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: '#c9ced6' })));
    world.add(grp);
  }
  // kendi gemi + hayalet
  const o = D.meta.own_ship;
  W3.ships = [];
  S.ownMesh = buildOwnShip(W3, o.length, o.beam); S.ownMesh.rotation.order = 'YXZ'; world.add(S.ownMesh);
  S.avatar = new Avatar(S.ownMesh);
  S.ownWake = W3.makeWake(); world.add(S.ownWake);
  S.ghostMesh = W3.makeShip(o.length, o.beam, 84, 'ghost'); W3.ships.pop(); S.ghostMesh.userData.lights.visible = false;
  S.ghostMesh.traverse(c => { if (c.material) { c.material = c.material.clone(); c.material.transparent = true; c.material.opacity = 0.35;
    if (c.material.color && !c.isSprite) c.material.color.lerp(new THREE.Color('#ff9f43'), 0.6); c.material.depthWrite = false; } });
  world.add(S.ghostMesh);
  // trafik
  S.tmesh = new Map(); S.rings = new Map(); S.wakes = new Map();
  for (const tr of D.traffic) {
    const small = !tr.large;
    const m = W3.makeShip(Math.max(tr.L, 8), Math.max(tr.B, 3), tr.ship_type, small ? 'small' : 'ship');
    m.visible = false; world.add(m); S.tmesh.set(tr.id, m);
    const wk = W3.makeWake(); wk.visible = false; world.add(wk); S.wakes.set(tr.id, wk);
    const r = makeRing('#f05252'); r.visible = false; world.add(r); S.rings.set(tr.id, r);
  }
  // CPA çizgisi
  S.cpaLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineDashedMaterial({ color: '#ff4d4d', dashSize: 25, gapSize: 15 }));
  S.cpaLine.visible = false; world.add(S.cpaLine);
  S.cpaDot = new THREE.Mesh(new THREE.SphereGeometry(8, 16, 8), new THREE.MeshBasicMaterial({ color: '#ff4d4d' }));
  S.cpaDot.visible = false; world.add(S.cpaDot);
}

// ---------- kamera ----------
let dragging = false, lastX = 0, lastY = 0;
canvas3.addEventListener('pointerdown', e => { if (S.cam !== 'orbit') { dragging = true; lastX = e.clientX; lastY = e.clientY; } });
addEventListener('pointerup', () => dragging = false);
addEventListener('pointermove', e => { if (!dragging) return; S.yaw -= (e.clientX - lastX) * 0.2; S.pitch = Math.max(-30, Math.min(15, S.pitch - (e.clientY - lastY) * 0.15)); lastX = e.clientX; lastY = e.clientY; });
canvas3.addEventListener('dblclick', () => { S.yaw = 0; S.pitch = -2; });

function updateCamera(own) {
  if (S.fixCam) { const { p, t } = S.fixCam; camera.position.copy(W(p[0], p[1], p[2])); camera.lookAt(W(t[0], t[1], t[2])); camera.fov = 50; camera.updateProjectionMatrix(); return; }
  camera.up.set(0, 1, 0);
  const L = S.data.meta.own_ship.length, h = own.heading * D2R;
  const fx = Math.sin(h), fy = Math.cos(h);
  if (S.cam === 'avatar') {
    S.avatar.camera(camera, S.yaw, S.pitch);
  } else if (S.cam === 'bridge') {        // kaptan köşkü içinden, dümenin arkasından (gemi ile birlikte yalpalar)
    const sm = S.ownMesh; sm.updateMatrixWorld();
    const e = sm.userData.bridgeEye, a = S.yaw * D2R, p = S.pitch * D2R;
    camera.position.copy(sm.localToWorld(e.clone()));
    camera.up.set(0, 1, 0).applyQuaternion(sm.quaternion);
    camera.lookAt(sm.localToWorld(new THREE.Vector3(e.x + Math.sin(a) * 100 * Math.cos(p), e.y + 100 * Math.sin(p), e.z - Math.cos(a) * 100 * Math.cos(p))));
    camera.fov = 62;
  } else if (S.cam === 'cine') {
    const tt = performance.now() / 1000 * 0.05, r = 2.2 * L + 250;
    camera.position.copy(W(own.x + Math.sin(tt) * r, own.y + Math.cos(tt) * r, 0.35 * L + 60 + 40 * Math.sin(tt * 0.7)));
    camera.lookAt(W(own.x + fx * L * 0.3, own.y + fy * L * 0.3, 15)); camera.fov = 45;
  } else if (S.cam === 'chase') {
    camera.up.set(0, 1, 0);
    const a = (own.heading + S.yaw) * D2R;
    camera.position.copy(W(own.x - Math.sin(a) * 2.6 * L, own.y - Math.cos(a) * 2.6 * L, 0.9 * L + 40));
    camera.lookAt(W(own.x + fx * L, own.y + fy * L, 0)); camera.fov = 50;
  } else {
    const tgt = W(own.x, own.y, 0);
    const d = camera.position.clone().sub(orbit.target);
    orbit.target.copy(tgt); camera.position.copy(tgt.clone().add(d)); orbit.update();
  }
  camera.updateProjectionMatrix();
}

// ---------- 2D harita ----------
const c2 = $('c2d'), g2 = c2.getContext('2d');
const map = { cx: 0, cy: 0, scale: 0.06 };   // piksel / m
let mDrag = null;
c2.addEventListener('wheel', e => { e.preventDefault(); map.scale *= e.deltaY < 0 ? 1.25 : 0.8; map.scale = Math.max(0.004, Math.min(1, map.scale)); }, { passive: false });
c2.addEventListener('pointerdown', e => { mDrag = { x: e.clientX, y: e.clientY }; $('tgFollow').checked = false; S.follow = false; });
addEventListener('pointerup', () => mDrag = null);
addEventListener('pointermove', e => { if (!mDrag) return; map.cx -= (e.clientX - mDrag.x) / map.scale; map.cy += (e.clientY - mDrag.y) / map.scale; mDrag = { x: e.clientX, y: e.clientY }; });

function drawMap(own, tgtSamples) {
  const dpr = devicePixelRatio, w = c2.clientWidth, h = c2.clientHeight;
  if (c2.width !== w * dpr) { c2.width = w * dpr; c2.height = h * dpr; }
  g2.setTransform(dpr, 0, 0, dpr, 0, 0); g2.clearRect(0, 0, w, h);
  if (S.follow) { map.cx = own.x; map.cy = own.y; }
  const P = (x, y) => [w / 2 + (x - map.cx) * map.scale, h / 2 - (y - map.cy) * map.scale];
  const line = (la, lo, color, width = 1, dash = []) => { g2.beginPath(); g2.strokeStyle = color; g2.lineWidth = width; g2.setLineDash(dash);
    la.forEach((v, i) => { const [px, py] = P(toX(lo[i]), toY(v)); i ? g2.lineTo(px, py) : g2.moveTo(px, py); }); g2.stroke(); g2.setLineDash([]); };
  const ch = S.data.chart || {};
  if (W3.landMap) { const lm = W3.land.meta, [lx, ly] = P(lm.x0, lm.y1);
    g2.fillStyle = '#0e2134'; g2.fillRect(0, 0, w, h); g2.imageSmoothingEnabled = true;
    g2.drawImage(W3.landMap, lx, ly, (lm.x1 - lm.x0) * map.scale, (lm.y1 - lm.y0) * map.scale); }
  if (ch.lane_lo && ch.lane_hi) {          // şerit zarfı dolgusu
    g2.beginPath(); g2.fillStyle = 'rgba(90,150,210,.16)';
    ch.lane_lo[0].forEach((v, i) => { const [px, py] = P(toX(ch.lane_lo[1][i]), toY(v)); i ? g2.lineTo(px, py) : g2.moveTo(px, py); });
    for (let i = ch.lane_hi[0].length - 1; i >= 0; i--) { const [px, py] = P(toX(ch.lane_hi[1][i]), toY(ch.lane_hi[0][i])); g2.lineTo(px, py); }
    g2.closePath(); g2.fill();
  }
  if (ch.centerline) line(ch.centerline[0], ch.centerline[1], 'rgba(200,220,255,.35)', 1, [6, 6]);
  if (ch.plan) line(ch.plan[0], ch.plan[1], 'rgba(60,255,155,.8)', 1.5);
  if (S.showGhost && S.data.ghost) line(S.data.ghost.lat, S.data.ghost.lon, 'rgba(255,159,67,.7)', 1.2);
  for (const b of ch.bridges || []) { const [px, py] = P(toX(b.lon), toY(b.lat)); g2.fillStyle = '#ccc'; g2.fillRect(px - 3, py - 3, 6, 6);
    if (map.scale > 0.03) { g2.fillStyle = '#aab'; g2.font = '10px sans-serif'; g2.fillText(b.name, px + 6, py + 3); } }
  // kendi iz
  const o = S.data.own; g2.beginPath(); g2.strokeStyle = '#ff6b5e'; g2.lineWidth = 2;
  for (let i = 0; i <= own.i; i += 2) { const [px, py] = P(o.x[i], o.y[i]); i ? g2.lineTo(px, py) : g2.moveTo(px, py); } g2.stroke();
  const tri = (x, y, hd, len, color, fill = true) => { const [px, py] = P(x, y), a = hd * D2R, L = Math.max(len * map.scale, 6), B = L * 0.45;
    const f = [Math.sin(a), -Math.cos(a)], r = [Math.cos(a), Math.sin(a)];
    g2.beginPath(); g2.moveTo(px + f[0] * L / 2, py + f[1] * L / 2);
    g2.lineTo(px - f[0] * L / 2 + r[0] * B / 2, py - f[1] * L / 2 + r[1] * B / 2);
    g2.lineTo(px - f[0] * L / 2 - r[0] * B / 2, py - f[1] * L / 2 - r[1] * B / 2); g2.closePath();
    g2.fillStyle = color; g2.strokeStyle = color; fill ? g2.fill() : g2.stroke(); };
  for (const { tr, s, r } of tgtSamples) {
    const col = r >= 60 ? '#f05252' : r >= 30 ? '#f5c542' : tr.large ? '#a9b8cc' : '#6f7d90';
    tri(s.x, s.y, s.heading, tr.L, col);
    if (tr.large && s.sog > 0.5) { const [px, py] = P(s.x, s.y), a = s.heading * D2R, vl = s.sog * 0.514 * 360 * map.scale;
      g2.beginPath(); g2.strokeStyle = col; g2.lineWidth = 1; g2.moveTo(px, py); g2.lineTo(px + Math.sin(a) * vl, py - Math.cos(a) * vl); g2.stroke(); }
  }
  for (const a of anActive()) {               // aktif anomaliler: elmas + ad
    const hit = tgtSamples.find(o => o.tr.id === a.id), x = hit ? hit.s.x : toX(a.lon), y = hit ? hit.s.y : toY(a.lat);
    const [px, py] = P(x, y), r = 9; g2.beginPath(); g2.moveTo(px, py - r); g2.lineTo(px + r, py); g2.lineTo(px, py + r); g2.lineTo(px - r, py); g2.closePath();
    g2.strokeStyle = AN_COL[a.tur]; g2.lineWidth = 2; g2.stroke();
    g2.fillStyle = AN_COL[a.tur]; g2.font = 'bold 10px sans-serif'; g2.fillText('⚠ ' + a.ad, px + r + 3, py - 4);
  }
  if (S.showGhost && S.data.ghost) { const gs = sampleTrack(S.data.ghost, S.t, 60); if (gs) tri(gs.x, gs.y, gs.heading, S.data.meta.own_ship.length, 'rgba(255,159,67,.8)', false); }
  tri(own.x, own.y, own.heading, S.data.meta.own_ship.length, '#ff3b30');
  // ölçek
  const m = 1000 * map.scale; g2.strokeStyle = '#ccd'; g2.beginPath(); g2.moveTo(10, h - 12); g2.lineTo(10 + m, h - 12); g2.stroke();
  g2.fillStyle = '#ccd'; g2.font = '10px sans-serif'; g2.fillText('1 km', 12 + m, h - 9);
}

// ---------- zaman çizelgesi ----------
const ct = $('cTimeline'), gt = ct.getContext('2d');
function drawTimeline() {
  const dpr = devicePixelRatio, w = ct.clientWidth, h = ct.clientHeight;
  if (ct.width !== w * dpr) { ct.width = w * dpr; ct.height = h * dpr; }
  gt.setTransform(dpr, 0, 0, dpr, 0, 0); gt.clearRect(0, 0, w, h);
  const o = S.data.own, n = o.t.length, X = t => (t - S.t0) / (S.t1 - S.t0) * w;
  gt.fillStyle = '#101a2d'; gt.fillRect(0, 0, w, h);
  for (let i = 0; i < n - 1; i++) { const r = o.risk[i]; gt.fillStyle = riskColor(r); gt.globalAlpha = 0.85;
    const bh = Math.max(2, r / 100 * (h - 6)); gt.fillRect(X(o.t[i]), h - bh, Math.max(1, X(o.t[i + 1]) - X(o.t[i])), bh); }
  gt.globalAlpha = 1;
  for (const e of S.data.events || []) { gt.fillStyle = e.kind === 'large' ? '#ff4d4d' : '#ffd166'; gt.fillRect(X(e.t) - 1, 0, 2, 8); }
  for (const a of S.data.anomalies || []) { gt.fillStyle = AN_COL[a.tur]; gt.fillRect(X(a.t) - 1, h - 8, 2, 8); }
  for (const b of S.data.chart.bridges || []) { /* köprü geçiş zamanları */
    const bx = toX(b.lon), by = toY(b.lat); let best = 0, bd = 1e12;
    for (let i = 0; i < n; i += 5) { const d = (o.x[i] - bx) ** 2 + (o.y[i] - by) ** 2; if (d < bd) { bd = d; best = i; } }
    if (bd < 1500 ** 2) { gt.fillStyle = '#9fb3d1'; gt.font = '10px sans-serif'; gt.fillRect(X(o.t[best]), 0, 1, h); gt.fillText(b.name.split(' ')[0] + (b.name.includes('Temmuz') ? ' Temmuz' : ''), X(o.t[best]) + 3, 18); }
  }
  gt.fillStyle = '#fff'; gt.fillRect(X(S.t) - 1, 0, 2, h);
}

// ---------- paneller ----------
function setBar(id, v) { const b = $('b' + id), e = $('v' + id); b.style.width = Math.min(100, v) + '%'; b.style.background = riskColor(v); e.textContent = Math.round(v); }
function updatePanels(own, tg) {
  $('hSog').textContent = own.sog.toFixed(1); $('hHdg').textContent = Math.round(own.heading).toString().padStart(3, '0');
  $('hRot').textContent = (own.rot >= 0 ? '+' : '') + own.rot.toFixed(1); $('hCog').textContent = Math.round(own.cog).toString().padStart(3, '0');
  const r = own.risk ?? 0; const rv = $('riskVal'); rv.textContent = Math.round(r); rv.style.background = riskColor(r); rv.style.color = r >= 30 && r < 60 ? '#1b1300' : '#fff';
  $('riskLvl').textContent = r >= 60 ? 'YÜKSEK' : r >= 30 ? 'ORTA' : 'DÜŞÜK'; $('riskLvl').style.color = riskColor(r);
  const top = tg[0];
  $('riskTgt').textContent = top && top.r >= 15 ? (top.s.tcpa > 0
      ? `Ana etken: #${top.tr.id} (${SHIP_TYPES(top.tr.ship_type)}), CPA ${fmtD(top.s.cpa)}, TCPA ${fmtT(top.s.tcpa)}`
      : `Ana etken: #${top.tr.id} (${SHIP_TYPES(top.tr.ship_type)}), ${fmtD(top.s.range)} yakında, uzaklaşıyor`) : 'Yakın tehlike yok';
  setBar('Col', own.rc ?? 0); setBar('Gnd', own.rg ?? 0); setBar('Spd', own.rs ?? 0); setBar('Man', own.rm ?? 0);
  const tb = $('tgtTable').querySelector('tbody'); tb.innerHTML = '';
  for (const { tr, s, r } of tg.slice(0, 7)) {
    const brg = ((Math.atan2(s.x - own.x, s.y - own.y) / D2R - own.heading) + 720) % 360;
    const row = document.createElement('tr'); row.className = r >= 60 ? 'r' : r >= 30 ? 'y' : '';
    row.innerHTML = `<td>#${tr.id}</td><td>${SHIP_TYPES(tr.ship_type)} ${Math.round(tr.L)}m</td><td>${fmtD(s.range)}</td><td>${Math.round(brg)}°</td><td>${s.tcpa > 0 ? fmtD(s.cpa) : '–'}</td><td>${s.tcpa > 0 ? fmtT(s.tcpa) : 'uzaklaşıyor'}</td>`;
    tb.appendChild(row);
  }
  $('safetyBadge').classList.toggle('hidden', !own.intervened);
  // pusula
  const tape = $('compassTape'); const hd = own.heading;
  if (!tape.dataset.built) { let h = ''; for (let k = -1; k < 3; k++) for (let a = 0; a < 360; a += 10) {
      const lab = a % 90 === 0 ? ['K', 'D', 'G', 'B'][a / 90] : String(a).padStart(3, '0'); h += `<span class="${a % 90 === 0 ? 'c' : ''}">${lab}</span>`; }
    tape.innerHTML = h; tape.dataset.built = 1; }
  tape.style.left = (210 - (hd / 10 + 36) * 30 - 15) + 'px';
  $('clock').textContent = S.t0 < 1e9 ? `T${S.t < 0 ? '−' : '+'}${fmtT(S.t)}` : `${local(S.t)} TSİ`;
  updateAnomalies();
  const el = S.t - S.t0, tot = S.t1 - S.t0;
  $('progress').textContent = `${fmtT(el)} / ${fmtT(tot)} · ${(own.s / 1000).toFixed(1)} km`;
}
function updateAnomalies() {
  const el = $('anList'), seen = anSeen(), act = new Set(anActive());
  $('anCount').textContent = `(${seen.length} / ${(S.data.anomalies || []).length} tespit edildi)`;
  const key = seen.length + ':' + act.size; if (el.dataset.key === key) return; el.dataset.key = key;
  if (!seen.length) { el.innerHTML = '<span class="none">Henüz anomali yok</span>'; return; }
  el.innerHTML = '';
  for (const a of seen.slice().reverse().slice(0, 30)) {
    const d = document.createElement('div'); d.className = 'a' + (act.has(a) ? ' on' : '');
    d.innerHTML = `<i style="background:${AN_COL[a.tur]}"></i><span class="m">${S.t0 < 1e9 ? 'T+' + fmtT(a.t) : local(a.t)}</span><span>${a.ad} · #${a.id}${a.L ? ' ' + Math.round(a.L) + 'm' : ''}</span><span class="m">${fmtD(a.own_dist_m)}</span>`;
    d.title = 'Tıkla: olayın 30 sn öncesine git';
    d.onclick = () => { S.t = Math.max(S.t0, a.t - 30); S.playing = false; $('btnPlay').textContent = '▶'; };
    el.appendChild(d);
  }
}
function buildSummary() {
  const m = S.data.metrics, el = $('summary'); const rows = [
    ['Kaptan', S.data.meta.captain], ['Gemi', `${S.data.meta.own_ship.length} × ${S.data.meta.own_ship.beam} m, T=${S.data.meta.own_ship.draft} m`],
    ['Geçiş süresi', m.duration_min.toFixed(1) + ' dk'],
    ['Büyük gemiye en yakın', fmtD(m.min_hull_large_m)], ['Küçük tekneye en yakın', fmtD(m.min_hull_small_m)],
    ['Maks. / ort. risk', `${Math.round(m.risk_max)} / ${Math.round(m.risk_mean)}`],
    ['Yüksek riskte geçen', (m.risk_high_min ?? 0).toFixed(1) + ' dk'],
  ];
  if (m.ghost_xte_rms_m != null) rows.push(['Gerçek kaptandan sapma', Math.round(m.ghost_xte_rms_m) + ' m RMS'], ['Süre farkı (gerçek)', (m.ghost_dt_min >= 0 ? '+' : '') + m.ghost_dt_min.toFixed(1) + ' dk']);
  el.innerHTML = rows.map(([k, v]) => `<span class="k">${k}</span><span>${v}</span>`).join('');
  const evs = (S.data.events || []).filter(e => e.kind === 'large' || e.min_hull_m < 20).slice(0, 8);
  for (const e of evs) { const d = document.createElement('div'); d.className = 'ev';
    d.textContent = `⚠ ${fmtT(e.t - S.t0)} · #${e.track_id} ${e.kind === 'large' ? 'büyük gemi' : 'küçük tekne'} · ${fmtD(e.min_hull_m)} · ${e.geometry ?? ''}`;
    d.onclick = () => { S.t = Math.max(S.t0, e.t - 60); S.playing = false; $('btnPlay').textContent = '▶'; }; el.appendChild(d); }
}

// ---------- ana döngü ----------
const labelsDiv = $('labels'); const labelPool = [];
function frame(now) {
  requestAnimationFrame(frame);
  if (!S.data) return;
  const dt = S.lastNow ? (now - S.lastNow) / 1000 : 0; S.lastNow = now;
  if (S.playing) { S.t = Math.min(S.t1, S.t + dt * S.speed); if (S.t >= S.t1) { S.playing = false; $('btnPlay').textContent = '▶'; } }
  $('slider').value = Math.round((S.t - S.t0) / (S.t1 - S.t0) * 1000);
  const own = ownAt(S.t), L = S.data.meta.own_ship.length;
  placeShip(S.ownMesh, own.x, own.y, own.heading);
  { const tt = performance.now() / 1000;           // hafif yalpa / baş-kıç vurma
    S.ownMesh.rotation.z = Math.sin(tt * 0.52) * 0.006 + Math.sin(tt * 1.3) * 0.0015; S.ownMesh.rotation.x = Math.sin(tt * 0.37) * 0.0025;
    for (const [r, sp] of S.ownMesh.userData.radars) r.rotation.y += dt * sp; }
  if (S.cam === 'avatar') S.avatar.update(Math.min(dt, 0.1), keyState()); else S.avatar.g.visible = true;
  W3.placeWake(S.ownWake, own.x, own.y, own.heading, L, S.data.meta.own_ship.beam, own.sog);
  // hayalet
  const gs = S.showGhost && S.data.ghost ? sampleTrack(S.data.ghost, S.t, 60) : null;
  const ghostNear = gs && Math.hypot(gs.x - own.x, gs.y - own.y) < 0.8 * L;
  S.ghostMesh.visible = !!gs && !(S.cam === 'bridge' && ghostNear); if (gs) placeShip(S.ghostMesh, gs.x, gs.y, gs.heading);
  if (S.ghostLine) S.ghostLine.visible = S.showGhost;
  // trafik
  const tg = [];
  for (const tr of S.data.traffic) {
    const m = S.tmesh.get(tr.id), ring = S.rings.get(tr.id), s = sampleTrack(tr, S.t, 40);
    if (!s) { m.visible = false; ring.visible = false; S.wakes.get(tr.id).visible = false; continue; }
    s.range = Math.hypot(s.x - own.x, s.y - own.y);
    placeShip(m, s.x, s.y, s.heading); m.visible = s.range < 15000;
    const wk = S.wakes.get(tr.id); if (m.visible && s.range < 6000) W3.placeWake(wk, s.x, s.y, s.heading, tr.L, tr.B, s.sog); else wk.visible = false;
    const r = targetRisk(tr, s, L); tg.push({ tr, s, r });
    const show = S.showAR && r >= 30 && tr.large;
    ring.visible = show;
    if (show) { ring.position.x = s.x; ring.position.z = -s.y; const rad = tr.L / 2 + 80 + 0.25 * L; ring.scale.set(rad, rad, 1);
      ring.material.color.set(r >= 60 ? '#f05252' : '#f5c542'); }
  }
  tg.sort((a, b) => b.r - a.r);
  // CPA geometrisi (en riskli hedef)
  const top = tg[0];
  if (S.showAR && top && top.r >= 30 && top.s.tcpa > 0 && top.s.tcpa < 1200) {
    const tt = top.s.tcpa, oa = own.cog * D2R, ov = own.sog * 0.514444, ta = top.s.heading * D2R, tv = (top.s.sog ?? 0) * 0.514444;
    const ox = own.x + Math.sin(oa) * ov * tt, oy = own.y + Math.cos(oa) * ov * tt, tx = top.s.x + Math.sin(ta) * tv * tt, ty = top.s.y + Math.cos(ta) * tv * tt;
    S.cpaLine.geometry.setFromPoints([W(own.x, own.y, 1), W(ox, oy, 1), W(tx, ty, 1)]); S.cpaLine.computeLineDistances(); S.cpaLine.visible = true;
    S.cpaDot.position.copy(W(ox, oy, 6)); S.cpaDot.visible = true;
  } else { S.cpaLine.visible = false; S.cpaDot.visible = false; }
  if (S.planLine) S.planLine.visible = S.showAR;
  updateCamera(own);
  W3.update(Math.min(dt, 0.1), camera);
  renderer.render(scene, camera);
  // etiketler
  let used = 0;
  if (S.showLabels) {
    const actA = new Map(anActive().map(a => [a.id, a]));
    const cand = tg.filter(o => (o.s.range < 4000 && (o.tr.large || o.s.range < 1000)) || (actA.has(o.tr.id) && o.s.range < 8000)).slice(0, 12);
    if (gs && !ghostNear) cand.push({ ghost: true, s: gs, r: 0 });
    for (const c of cand) {
      const p = W(c.s.x, c.s.y, c.ghost ? 40 : (c.tr.large ? 25 : 8)).project(camera);
      if (p.z > 1 || Math.abs(p.x) > 1.1 || Math.abs(p.y) > 1.1) continue;
      let el = labelPool[used]; if (!el) { el = document.createElement('div'); labelsDiv.appendChild(el); labelPool.push(el); }
      el.style.display = 'block';
      el.style.left = ((p.x + 1) / 2 * canvas3.clientWidth) + 'px'; el.style.top = ((1 - p.y) / 2 * canvas3.clientHeight) + 'px';
      if (c.ghost) { el.className = 'lbl ghost'; el.innerHTML = `<span class="id">Gerçek kaptan</span> <span class="m">${fmtD(Math.hypot(c.s.x - own.x, c.s.y - own.y))}</span>`; }
      else { el.className = 'lbl ' + (c.r >= 60 ? 'r' : c.r >= 30 ? 'y' : '');
        el.innerHTML = `<span class="id">#${c.tr.id}</span> ${SHIP_TYPES(c.tr.ship_type)} ${Math.round(c.tr.L)}m <span class="m">${fmtD(c.s.range)}</span>` +
          (c.s.tcpa > 0 && c.s.tcpa < 1800 ? `<br>CPA ${fmtD(c.s.cpa)} · TCPA ${fmtT(c.s.tcpa)}` : '') +
          (actA.has(c.tr.id) ? `<br><span class="an">⚠ ${actA.get(c.tr.id).ad}</span>` : ''); }
      used++;
    }
  }
  for (let k = used; k < labelPool.length; k++) labelPool[k].style.display = 'none';
  if (!S.lastPanel || now - S.lastPanel > 100) { updatePanels(own, tg); drawMap(own, tg); drawTimeline(); S.lastPanel = now;
    if (S.cam === 'bridge' || S.cam === 'avatar') drawScreens(S.ownMesh.userData.screens, { own, tg, mapCanvas: c2, t: now / 1000, intervened: own.intervened }); }
}

function resize() {
  const w = canvas3.parentElement.clientWidth, h = canvas3.parentElement.clientHeight;
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
}
addEventListener('resize', resize);

// ---------- kontroller ----------
$('btnPlay').onclick = () => { S.playing = !S.playing; if (S.t >= S.t1) S.t = S.t0; $('btnPlay').textContent = S.playing ? '❚❚' : '▶'; };
addEventListener('keydown', e => { if (e.code === 'Space' && e.target.tagName !== 'SELECT') { e.preventDefault(); $('btnPlay').click(); } });
$('speed').onchange = e => S.speed = +e.target.value;
$('slider').oninput = e => { S.t = S.t0 + (+e.target.value / 1000) * (S.t1 - S.t0); };
document.querySelectorAll('.cams button').forEach(b => b.onclick = () => {
  document.querySelectorAll('.cams button').forEach(x => x.classList.remove('on')); b.classList.add('on');
  S.cam = b.dataset.cam; S.yaw = 0; S.pitch = S.cam === 'avatar' ? -8 : -2; orbit.enabled = S.cam === 'orbit';
  $('avatarHint').classList.toggle('hidden', S.cam !== 'avatar'); $('dpad').classList.toggle('hidden', S.cam !== 'avatar');
  if (document.activeElement && document.activeElement.blur) document.activeElement.blur(); canvas3.focus();
  if (S.cam === 'orbit') { const own = ownAt(S.t); orbit.target.copy(W(own.x, own.y, 0)); camera.position.copy(W(own.x - 1500, own.y - 1500, 1200)); }
});
$('tgAR').onchange = e => S.showAR = e.target.checked;
// avatar: ok tuşları / WASD ile yürü, Shift koş, V birinci/üçüncü şahıs
const KEYS = {}, TAPT = {}; KAPTAN.KEYS = KEYS;
// kısa basışlar da sayılsın: basıldıktan sonra en az 0.25 s etkin kalır
function keyState() { const now = performance.now(), K = {}; for (const k of new Set([...Object.keys(KEYS), ...Object.keys(TAPT)])) K[k] = KEYS[k] || now - (TAPT[k] || 0) < 250; return K; }
const AV_KEYS = /^(Arrow(Up|Down|Left|Right)|Key[WASDV]|Shift(Left|Right))$/;
// yakalama aşamasında dinle: odak kaydırıcı/onay kutusunda olsa bile mürettebat modunda tuşlar avatara gider
addEventListener('keydown', e => {
  if (S.cam === 'avatar' && AV_KEYS.test(e.code)) { e.preventDefault(); e.stopPropagation(); if (!e.repeat && e.code === 'KeyV') S.avatar.fp = !S.avatar.fp; KEYS[e.code] = true; TAPT[e.code] = performance.now(); return; }
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  KEYS[e.code] = true; }, true);
addEventListener('keyup', e => { KEYS[e.code] = false; }, true);
// ekrandaki yön düğmeleri (basılı tut)
document.querySelectorAll('#dpad [data-k]').forEach(b => {
  const on = e => { e.preventDefault(); KEYS[b.dataset.k] = true; TAPT[b.dataset.k] = performance.now() + 150; b.classList.add('on'); }, off = () => { KEYS[b.dataset.k] = false; b.classList.remove('on'); };
  b.addEventListener('pointerdown', on); b.addEventListener('pointerup', off); b.addEventListener('pointerleave', off); b.addEventListener('pointercancel', off);
});
$('btnFP').onclick = () => { S.avatar.fp = !S.avatar.fp; };
addEventListener('blur', () => { for (const k in KEYS) KEYS[k] = false; });
$('tgLabels').onchange = e => S.showLabels = e.target.checked;
$('tgGhost').onchange = e => S.showGhost = e.target.checked;
$('tgFollow').onchange = e => S.follow = e.target.checked;
$('tod').onchange = e => W3.setPreset(e.target.value);

async function loadRun(url) {
  $('loading').classList.remove('hidden'); $('loading').textContent = 'Yükleniyor… ' + url;
  const D = await (await fetch(url)).json();
  prepTrack(D.own); if (D.ghost) prepTrack(D.ghost); D.traffic.forEach(prepTrack);
  S.data = D; S.t0 = D.own.t[0]; S.t1 = D.own.t[D.own.t.length - 1]; S.t = S.t0;
  map.scale = 0.06; S.follow = true; $('tgFollow').checked = true;
  buildWorld(); buildSummary(); resize();
  $('loading').classList.add('hidden');
  document.title = `Yapay Kaptan – ${D.meta.scenario}`;
}

async function init() {
  const params = new URLSearchParams(location.search);
  $('loading').textContent = 'Kara ve şehir kuruluyor…';
  W3.setPreset(params.get('tod') || 'gun');
  await W3.loadLand('assets/', msg => { $('loading').textContent = 'Kara ve şehir kuruluyor: ' + msg; });
  $('attrib').textContent = W3.attribution; console.log('şehir', W3.cityStats);
  W3.setPreset(params.get('tod') || 'gun'); $('tod').value = params.get('tod') || 'gun';
  let runs = [];
  try { runs = await (await fetch('/runs/index.json', { cache: 'no-store' })).json(); } catch (e) { }
  const sel = $('runSelect');
  for (const r of runs) { const o = document.createElement('option'); o.value = r.path; o.textContent = r.label; sel.appendChild(o); }
  const run = params.get('run') || (runs[0] && runs[0].path);
  if (!run) { $('loading').textContent = 'Sonuç bulunamadı. Önce: python run.py senaryo.json --view'; return; }
  if (![...sel.options].some(o => o.value === run)) { const o = document.createElement('option'); o.value = run; o.textContent = run; sel.prepend(o); }
  sel.value = run;
  sel.onchange = () => { history.replaceState(null, '', '?run=' + encodeURIComponent(sel.value)); loadRun(sel.value); };
  await loadRun(run);
  requestAnimationFrame(frame);
}
init();
