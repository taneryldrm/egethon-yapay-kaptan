// Kendi gemi: ayrıntılı tanker modeli + köprüüstü içi (canlı ekranlar) + yürünebilir alanlar + kontrol edilebilir mürettebat avatarı.
// Gemi yerel ekseni: x = sancak (+), y = yukarı, z = kıç (+); pruva z = -L/2. Su hattı y = 0.
import * as THREE from 'three';
import { shipDims } from './scene3d.js?v=7';

const mat = (c, o = {}) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.6, metalness: 0.15, ...o });
const MAT = {
  hull: mat('#1f252c', { roughness: 0.55 }), boot: mat('#8a2a22'), deck: mat('#6c2c24', { roughness: 0.85 }),
  white: mat('#eef0ee', { roughness: 0.5 }), grey: mat('#9aa1a8'), dark: mat('#2d3238'), pipe: mat('#c2ad63', { metalness: 0.35 }),
  pipe2: mat('#5f7f99', { metalness: 0.35 }), green: mat('#3f6e4a'), rail: mat('#e8e8e2', { metalness: 0.3 }), orange: mat('#ff6a13', { roughness: 0.4 }),
  black: mat('#151515'), funnel: mat('#1d4f8f'), floor: mat('#3e4a46', { roughness: 0.9 }), inner: mat('#d9dcd8', { roughness: 0.8 }),
  console: mat('#3a4048', { roughness: 0.5 }), chair: mat('#1f2328', { roughness: 0.7 }), red: mat('#b3241b'), steel: mat('#8d949b', { metalness: 0.6, roughness: 0.4 }),
  glass: new THREE.MeshPhysicalMaterial({ color: '#9fc4d8', transparent: true, opacity: 0.16, roughness: 0.05, metalness: 0, depthWrite: false, side: THREE.DoubleSide }),
};

function box(p, w, h, d, m, x, y, z) { const o = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m); o.position.set(x, y + h / 2, z); p.add(o); return o; }
function cyl(p, r1, r2, h, m, x, y, z, seg = 14) { const o = new THREE.Mesh(new THREE.CylinderGeometry(r1, r2, h, seg), m); o.position.set(x, y + h / 2, z); p.add(o); return o; }
function rod(p, a, b, r, m, seg = 6) {   // a,b: Vector3
  const d = new THREE.Vector3().subVectors(b, a), o = new THREE.Mesh(new THREE.CylinderGeometry(r, r, d.length(), seg), m);
  o.position.copy(a).addScaledVector(d, 0.5); o.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize()); p.add(o); return o;
}
const V = (x, y, z) => new THREE.Vector3(x, y, z);
function textTex(lines, w, h, opt = {}) {
  const c = document.createElement('canvas'); c.width = w; c.height = h; const g = c.getContext('2d');
  g.fillStyle = opt.bg || 'rgba(0,0,0,0)'; g.fillRect(0, 0, w, h); g.fillStyle = opt.fg || '#fff'; g.font = opt.font || `bold ${h * 0.6}px sans-serif`;
  g.textAlign = 'center'; g.textBaseline = 'middle'; lines.forEach((t, i) => g.fillText(t, w / 2, h * (i + 0.5) / lines.length));
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}
// railing: posts + 2 rails along a polyline
function railing(p, pts, y, h = 1.0, closed = false) {
  const n = pts.length, seg = closed ? n : n - 1;
  for (let k = 0; k < seg; k++) {
    const [x1, z1] = pts[k], [x2, z2] = pts[(k + 1) % n], len = Math.hypot(x2 - x1, z2 - z1);
    rod(p, V(x1, y + h, z1), V(x2, y + h, z2), 0.035, MAT.rail, 5); rod(p, V(x1, y + h * 0.5, z1), V(x2, y + h * 0.5, z2), 0.025, MAT.rail, 5);
    const np = Math.max(1, Math.round(len / 1.6));
    for (let q = 0; q <= np; q++) { const f = q / np; rod(p, V(x1 + (x2 - x1) * f, y, z1 + (z2 - z1) * f), V(x1 + (x2 - x1) * f, y + h, z1 + (z2 - z1) * f), 0.025, MAT.rail, 4); }
  }
}
function stairs(p, x, w, z0, z1, y0, y1) {    // z0 (y0) -> z1 (y1)
  const n = Math.max(3, Math.round(Math.abs(y1 - y0) / 0.22));
  for (let k = 0; k < n; k++) { const f = (k + 0.5) / n; box(p, w, 0.06, Math.abs(z1 - z0) / n * 1.05, MAT.steel, x, y0 + (y1 - y0) * f - 0.03, z0 + (z1 - z0) * f); }
  for (const s of [-1, 1]) { rod(p, V(x + s * w / 2, y0 + 1, z0), V(x + s * w / 2, y1 + 1, z1), 0.03, MAT.rail); rod(p, V(x + s * w / 2, y0, z0), V(x + s * w / 2, y1, z1), 0.06, MAT.steel); }
}

export function buildOwnShip(W3, L, B) {
  const g = new THREE.Group(), d = shipDims(L, B, 'own'), fb = d.fb, hs = d.hs, ls = d.ls, ws = d.ws;
  const hl = L / 2, hb = B / 2, bow = Math.min(B * 1.3, L * 0.22);
  const za0 = d.supZ - ls / 2, za1 = d.supZ + ls / 2, yb = fb + hs;     // üstyapı ön/arka, köprüüstü güverte
  const wW = Math.min(ws * 0.72, 24), wd = 8, zf = za0 - 0.6, wh = 3.3;  // kaptan köşkü
  const halfW = (z) => { const fromBow = z + hl; return fromBow >= bow ? hb : hb * Math.sqrt(Math.max(0, fromBow / bow)) * 0.98; };
  // ---- gövde ----
  const sh = new THREE.Shape();
  sh.moveTo(-hb * 0.82, -hl); sh.quadraticCurveTo(-hb, -hl, -hb, -hl + B * 0.25); sh.lineTo(-hb, hl - bow);
  sh.quadraticCurveTo(-hb * 0.95, hl - bow * 0.15, 0, hl); sh.quadraticCurveTo(hb * 0.95, hl - bow * 0.15, hb, hl - bow);
  sh.lineTo(hb, -hl + B * 0.25); sh.quadraticCurveTo(hb, -hl, hb * 0.82, -hl); sh.closePath();
  const ext = (depth) => { const ge = new THREE.ExtrudeGeometry(sh, { depth, bevelEnabled: false, curveSegments: 16 }); ge.rotateX(-Math.PI / 2); return ge; };
  const boot = new THREE.Mesh(ext(3.2), MAT.boot); boot.position.y = -2.5; g.add(boot);
  const hull = new THREE.Mesh(ext(fb - 0.7), MAT.hull); hull.position.y = 0.7; g.add(hull);
  const wl = new THREE.Mesh(ext(0.25), MAT.white); wl.position.y = 0.55; wl.scale.set(1.002, 1, 1.002); g.add(wl);   // su hattı çizgisi
  const deck = new THREE.Mesh(new THREE.ShapeGeometry(sh, 16).rotateX(-Math.PI / 2), MAT.deck); deck.position.y = fb + 0.02; g.add(deck);
  // pruva küpeştesi + isim
  const bwPts = []; for (let z = -hl + bow * 1.4; z >= -hl; z -= 1.5) bwPts.push([halfW(z) - 0.1, z]); bwPts.push([0, -hl + 0.3]);
  for (let k = bwPts.length - 2; k >= 0; k--) bwPts.push([-bwPts[k][0], bwPts[k][1]]);
  for (let k = 0; k < bwPts.length - 1; k++) { const [x1, z1] = bwPts[k], [x2, z2] = bwPts[k + 1], len = Math.hypot(x2 - x1, z2 - z1);
    const pnl = new THREE.Mesh(new THREE.BoxGeometry(0.15, 1.6, len + 0.05), MAT.hull); pnl.position.set((x1 + x2) / 2, fb + 0.8, (z1 + z2) / 2); pnl.rotation.y = Math.atan2(x2 - x1, z2 - z1); g.add(pnl); }
  const nameTex = textTex(['YAPAY KAPTAN'], 1024, 128);
  for (const s of [-1, 1]) { const nm = new THREE.Mesh(new THREE.PlaneGeometry(14, 1.75), new THREE.MeshBasicMaterial({ map: nameTex, transparent: true }));
    nm.position.set(s * (halfW(-hl + bow * 0.75) + 0.08), fb - 1.6, -hl + bow * 0.75); nm.rotation.y = s * Math.PI / 2 * 0.92; g.add(nm); }
  const stern = new THREE.Mesh(new THREE.PlaneGeometry(14, 3.2), new THREE.MeshBasicMaterial({ map: textTex(['YAPAY KAPTAN', 'İSTANBUL'], 1024, 236), transparent: true }));
  stern.position.set(0, fb - 2.5, hl + 0.05); g.add(stern);
  // çapa yuvaları
  for (const s of [-1, 1]) { const a = box(g, 0.3, 1.6, 1.8, MAT.black, s * (halfW(-hl + bow * 0.45) + 0.05), fb - 3.5, -hl + bow * 0.45); a.rotation.y = s * 0.5; }
  // ---- güverte donanımı ----
  const zCargo0 = -hl + bow + 3, zCargo1 = zf - 6, zMan = (zCargo0 + zCargo1) / 2;
  // boru hattı (iskele/sancak demetleri) + iskele yolu (catwalk)
  for (const x of [-2.6, -1.9, 1.9, 2.6]) rod(g, V(x, fb + 0.55, zCargo0), V(x, fb + 0.55, zCargo1 + 2), x < 0 ? 0.32 : 0.28, x < 0 ? MAT.pipe : MAT.pipe2, 8);
  for (const x of [-1.2, 1.2]) rod(g, V(x, fb + 0.4, zCargo0), V(x, fb + 0.4, zCargo1 + 2), 0.18, MAT.pipe, 6);
  const cwY = fb + 2.4;
  box(g, 1.4, 0.08, zCargo1 - zCargo0, MAT.steel, 0, cwY - 0.08, (zCargo0 + zCargo1) / 2);
  for (let z = zCargo0; z <= zCargo1; z += 6) { rod(g, V(0, fb, z), V(0, cwY - 0.08, z), 0.1, MAT.steel); }
  for (const s of [-1, 1]) { rod(g, V(s * 0.7, cwY + 1, zCargo0), V(s * 0.7, cwY + 1, zCargo1), 0.03, MAT.rail); rod(g, V(s * 0.7, cwY + 0.5, zCargo0), V(s * 0.7, cwY + 0.5, zCargo1), 0.025, MAT.rail);
    for (let z = zCargo0; z <= zCargo1; z += 2) rod(g, V(s * 0.7, cwY, z), V(s * 0.7, cwY + 1, z), 0.025, MAT.rail, 4); }
  stairs(g, 0, 1.2, zCargo1, zCargo1 + 3.6, cwY, fb);     // kıç uç merdiveni
  stairs(g, 0, 1.2, zCargo0, zCargo0 - 3.6, cwY, fb);     // baş uç merdiveni
  // tank kapakları ve havalandırma direkleri
  const nT = 6, tl = (zCargo1 - zCargo0) / nT;
  for (let k = 0; k < nT; k++) { const z = zCargo0 + tl * (k + 0.5);
    for (const s of [-1, 1]) { cyl(g, 0.55, 0.55, 0.7, MAT.grey, s * 3.3, fb, z - 2); cyl(g, 0.15, 0.15, 3.5, MAT.grey, s * 3.3, fb, z + 2);
      cyl(g, 0.3, 0.3, 0.5, MAT.red, s * 3.3, fb + 3.5, z + 2); } }
  // manifold + hortum vinçleri
  for (let k = -2; k <= 2; k++) rod(g, V(-hb * 0.82, fb + 1.0, zMan + k * 0.9), V(hb * 0.82, fb + 1.0, zMan + k * 0.9), 0.22, MAT.pipe, 8);
  box(g, B * 0.66, 0.15, 5, MAT.grey, 0, fb + 1.6, zMan);
  for (const s of [-1, 1]) { const x = s * hb * 0.62, z = zMan - 5;
    cyl(g, 0.45, 0.55, 6, MAT.white, x, fb, z); const bm = rod(g, V(x, fb + 5.8, z), V(x - s * 3, fb + 13, z + 7), 0.22, MAT.white); bm.material = MAT.white; }
  // baş üstü: ırgat, babalar, pruva direği
  const zF = -hl + bow * 0.7;
  for (const s of [-1, 1]) { const dr = new THREE.Mesh(new THREE.CylinderGeometry(0.8, 0.8, 1.6, 16), MAT.green); dr.rotation.z = Math.PI / 2; dr.position.set(s * 2.6, fb + 1.0, zF); g.add(dr);
    box(g, 1.2, 1.2, 1.6, MAT.green, s * 1.4, fb, zF); }
  rod(g, V(0, fb, -hl + bow * 0.95), V(0, fb + 11, -hl + bow * 0.95), 0.25, MAT.white); box(g, 1.2, 0.12, 0.6, MAT.white, 0, fb + 9, -hl + bow * 0.95);
  const bollards = [];
  for (const z of [-hl + bow * 1.1, zCargo0 + 4, zMan + 10, zCargo1 - 4, za1 + 4, hl - 6]) for (const s of [-1, 1]) bollards.push([s * (halfW(z) - 1.2), z]);
  for (const [x, z] of bollards) { cyl(g, 0.25, 0.25, 0.8, MAT.black, x, fb, z - 0.4); cyl(g, 0.25, 0.25, 0.8, MAT.black, x, fb, z + 0.4); }
  // kıç: ırgatlar, cankurtaran filikası (serbest düşmeli), bayrak
  for (const s of [-1, 1]) { const dr = new THREE.Mesh(new THREE.CylinderGeometry(0.7, 0.7, 1.4, 16), MAT.green); dr.rotation.z = Math.PI / 2; dr.position.set(s * 3, fb + 0.9, hl - 8); g.add(dr); }
  const lbY = fb + hs * 0.35, lbZ = za1 + 3.2;
  const lb = new THREE.Mesh(new THREE.CapsuleGeometry(1.5, 6, 6, 12), MAT.orange); lb.rotation.x = Math.PI / 2 - 0.55; lb.position.set(0, lbY, lbZ + 1); g.add(lb);
  for (const s of [-1, 1]) rod(g, V(s * 2, fb, za1 + 0.5), V(s * 2, lbY + 2.5, za1 + 0.5), 0.15, MAT.white), rod(g, V(s * 2, lbY - 2.5, za1 + 7), V(s * 2, lbY + 2.5, za1 + 0.5), 0.15, MAT.white);
  rod(g, V(0, fb, hl - 1.2), V(0, fb + 6, hl - 1.2), 0.06, MAT.white);
  const fl = new THREE.Mesh(new THREE.PlaneGeometry(2.4, 1.6), new THREE.MeshStandardMaterial({ map: flagTex(), side: THREE.DoubleSide })); fl.position.set(0, fb + 5.1, hl - 0.0); fl.rotation.y = Math.PI / 2; g.add(fl); fl.position.z = hl - 1.2 + 1.2;
  // güverte korkuluğu (iki borda)
  const edge = []; for (let z = -hl + bow * 1.4; z <= hl - 2; z += 4) edge.push([halfW(z) - 0.2, z]);
  railing(g, edge, fb); railing(g, edge.map(([x, z]) => [-x, z]), fb);
  // ---- üstyapı (yaşam mahalli) ----
  const accTex = windowRowTex();
  const nLev = Math.max(3, Math.round(hs / 2.9)), lh = hs / nLev;
  for (let k = 0; k < nLev; k++) {
    const m = new THREE.MeshStandardMaterial({ map: accTex.clone(), roughness: 0.5 }); m.map.needsUpdate = true;
    m.map.repeat.set(Math.round(ws / 3), 1); m.map.wrapS = THREE.RepeatWrapping;
    const lvl = box(g, ws, lh, ls, m, 0, fb + k * lh, d.supZ);
    box(g, ws + 0.5, 0.18, ls + 0.5, MAT.white, 0, k === nLev - 1 ? yb - 0.45 : fb + (k + 1) * lh - 0.1, d.supZ);
  }
  // cankurtaran salı kapları, projektörler
  for (const s of [-1, 1]) for (let k = 0; k < 3; k++) { const r = new THREE.Mesh(new THREE.CylinderGeometry(0.4, 0.4, 1.4, 10), MAT.white); r.rotation.x = Math.PI / 2; r.position.set(s * (ws / 2 + 0.3), fb + lh * 2 + 0.5, za0 + 3 + k * 2); g.add(r); }
  // baca (üstyapı arkası)
  const fz = za1 + 0.5;
  const fun = new THREE.Mesh(new THREE.CylinderGeometry(2.4, 2.9, hs + 7, 4, 1), MAT.white); fun.rotation.y = Math.PI / 4; fun.scale.set(1.0, 1, 1.6); fun.position.set(0, fb + (hs + 7) / 2, fz); g.add(fun);
  const band = new THREE.Mesh(new THREE.CylinderGeometry(2.45, 2.55, 3, 4, 1), MAT.funnel); band.rotation.y = Math.PI / 4; band.scale.set(1.0, 1, 1.6); band.position.set(0, fb + hs + 3, fz); g.add(band);
  const top = new THREE.Mesh(new THREE.CylinderGeometry(2.4, 2.42, 1.2, 4, 1), MAT.black); top.rotation.y = Math.PI / 4; top.scale.set(1.0, 1, 1.6); top.position.set(0, fb + hs + 6.6, fz); g.add(top);
  for (const s of [-0.6, 0.6]) cyl(g, 0.35, 0.35, 2.2, MAT.black, s, fb + hs + 6.5, fz);
  // ---- kaptan köşkü (içi boş, camlı) ----
  const W2 = wW / 2;
  box(g, wW - 0.05, 0.25, wd - 0.05, MAT.floor, 0, yb - 0.22, zf + wd / 2);                  // döşeme
  box(g, wW + 0.6, 0.35, wd + 0.6, MAT.white, 0, yb + wh, zf + wd / 2);        // tavan/çatı
  const sill = 1.05, head = wh - 0.25;
  // ön duvar: alt panel + pencere dikmeleri + camlar
  box(g, wW, sill, 0.2, MAT.white, 0, yb, zf);
  box(g, wW, wh - head, 0.2, MAT.white, 0, yb + head, zf);
  const nWin = Math.max(5, Math.round(wW / 2.1));
  for (let k = 0; k <= nWin; k++) { const x = -W2 + k * wW / nWin; box(g, 0.16, head - sill, 0.22, MAT.white, x, yb + sill, zf); }
  const gl = new THREE.Mesh(new THREE.PlaneGeometry(wW, head - sill), MAT.glass); gl.position.set(0, yb + (head + sill) / 2, zf); g.add(gl);
  // yan duvarlar (kapı açıklıklı) + camlar
  const dz0 = zf + 1.8, dz1 = zf + 3.0;
  for (const s of [-1, 1]) {
    const x = s * W2;
    box(g, 0.2, sill, dz0 - zf, MAT.white, x, yb, (zf + dz0) / 2); box(g, 0.2, sill, zf + wd - dz1, MAT.white, x, yb, (dz1 + zf + wd) / 2);
    box(g, 0.2, wh - 2.2, dz1 - dz0, MAT.white, x, yb + 2.2, (dz0 + dz1) / 2);                       // kapı üstü
    box(g, 0.22, 2.2, 0.12, MAT.dark, x, yb, dz0); box(g, 0.22, 2.2, 0.12, MAT.dark, x, yb, dz1);     // kasa
    for (const [za, zb] of [[zf, dz0], [dz1, zf + wd]]) {
      const gp = new THREE.Mesh(new THREE.PlaneGeometry(zb - za, head - sill), MAT.glass); gp.rotation.y = Math.PI / 2; gp.position.set(x, yb + (head + sill) / 2, (za + zb) / 2); g.add(gp);
      box(g, 0.2, wh - head, zb - za, MAT.white, x, yb + head, (za + zb) / 2);
      for (let z = za; z <= zb + 0.01; z += (zb - za) / Math.max(1, Math.round((zb - za) / 2))) box(g, 0.22, head - sill, 0.14, MAT.white, x, yb + sill, z);
    }
  }
  // arka duvar (iç kapı ile)
  box(g, wW, wh, 0.2, MAT.inner, 0, yb, zf + wd);
  box(g, 1.0, 2.1, 0.05, MAT.dark, 0, yb, zf + wd - 0.12);
  // iskele kanatları + korkuluk
  for (const s of [-1, 1]) {
    const x0 = s * W2, x1 = s * (hb + 0.4), cx = (x0 + x1) / 2, w = Math.abs(x1 - x0);
    box(g, w, 0.22, 3.4, MAT.white, cx, yb - 0.22, zf + 1.7);
    box(g, w, 1.1, 0.12, MAT.white, cx, yb, zf);                                // ön siperlik
    railing(g, [[x1, zf], [x1, zf + 3.4], [x0 + s * 0.2, zf + 3.4]], yb, 1.1);
    box(g, 0.6, 1.1, 0.6, MAT.console, x1 - s * 0.7, yb, zf + 0.7);            // kanat konsolu
  }
  // dış merdiven (sancak kanadından ana güverteye)
  const stX = ws / 2 + (hb - ws / 2) / 2, stW = Math.max(0.8, (hb - ws / 2) - 0.2), stZ0 = zf + 3.4, stZ1 = Math.min(za1 - 0.4, stZ0 + hs * 1.0);
  stairs(g, stX, stW, stZ0, stZ1, yb, fb);
  // ---- direk: radar, antenler ----
  const ry = yb + wh + 0.35, mz = zf + wd * 0.55;
  rod(g, V(-1.2, ry, mz + 1), V(0, ry + 7, mz), 0.18, MAT.white); rod(g, V(1.2, ry, mz + 1), V(0, ry + 7, mz), 0.18, MAT.white); rod(g, V(0, ry, mz - 1.4), V(0, ry + 7, mz), 0.18, MAT.white);
  box(g, 3.2, 0.12, 1.6, MAT.white, 0, ry + 3.6, mz); box(g, 2.2, 0.12, 1.2, MAT.white, 0, ry + 6, mz);
  const radars = [];
  for (const [y, len, sp] of [[ry + 3.9, 4.2, 2.6], [ry + 6.3, 3.0, 4.1]]) { const r = new THREE.Group(); r.position.set(0, y, mz); g.add(r);
    box(r, len, 0.35, 0.35, MAT.white, 0, 0.3, 0); cyl(r, 0.25, 0.25, 0.3, MAT.dark, 0, 0, 0); radars.push([r, sp]); }
  for (const [x, z] of [[-1.5, mz + 1.8], [1.5, mz + 1.8], [2.5, mz - 1]]) { cyl(g, 0.03, 0.03, 4.5, MAT.white, x, ry, z); }
  for (const x of [-2.5, -2.0]) { const dm = new THREE.Mesh(new THREE.SphereGeometry(0.3, 12, 8), MAT.white); dm.position.set(x, ry + 0.4, mz - 2.5); g.add(dm); }
  cyl(g, 0.12, 0.3, 0.7, MAT.dark, 1.2, ry + 3.7, mz + 0.4);   // düdük
  // ---- köprüüstü içi ----
  const inner = new THREE.Group(); g.add(inner);
  const screens = buildBridgeInterior(inner, { W2, yb, zf, wd, wh });
  // ---- seyir fenerleri (gece) ----
  const lights = new THREE.Group(); lights.visible = false; g.add(lights);
  const lamp = (col, x, y, z, s) => { const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: W3.glowTex, color: col, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending })); sp.position.set(x, y, z); sp.scale.set(s, s, 1); lights.add(sp); };
  lamp('#fff6e0', 0, ry + 7.3, mz, 10); lamp('#fff6e0', 0, fb + 11.2, -hl + bow * 0.95, 9);
  lamp('#ff3030', -(hb + 0.4), yb + 1.4, zf + 1.5, 6); lamp('#30ff60', hb + 0.4, yb + 1.4, zf + 1.5, 6); lamp('#fff6e0', 0, fb + 2, hl - 0.5, 6);
  for (let k = 0; k < 4; k++) lamp('#ffe7b0', (k - 1.5) * ws / 4, yb - 0.6, za0 - 0.3, 5);       // güverte projektörleri
  W3.ships.push(g);
  // ---- yürünebilir alanlar ----
  const S = [], Bk = [];
  const surf = (x0, x1, z0, z1, y0, y1 = y0, hullClip = false) => S.push({ x0: Math.min(x0, x1), x1: Math.max(x0, x1), z0: Math.min(z0, z1), z1: Math.max(z0, z1), za: z0, ya: y0, zb: z1, yb: y1, hullClip });
  const block = (x0, x1, z0, z1, y) => Bk.push({ x0: Math.min(x0, x1), x1: Math.max(x0, x1), z0: Math.min(z0, z1), z1: Math.max(z0, z1), y });
  surf(-hb, hb, -hl + 2, hl - 1.5, fb, fb, true);                                   // ana güverte
  block(-ws / 2 - 0.2, ws / 2 + 0.2, za0 - 0.3, za1 + 0.3, fb);                     // yaşam mahalli
  block(-2.4, 2.4, fz - 2.6, fz + 3.4, fb);                                          // baca
  block(-3.0, 3.0, zCargo0, zCargo1, fb);                                            // boru demeti (catwalk ile geçilir)
  block(-hb * 0.84, hb * 0.84, zMan - 2.4, zMan + 2.4, fb);                          // manifold
  block(-3.2, 3.2, za1 + 0.3, za1 + 8, fb);                                          // filika rampası
  for (const s of [-1, 1]) block(s * 2.6 - 1.6, s * 2.6 + 1.6, zF - 1.2, zF + 1.2, fb);
  surf(-0.65, 0.65, zCargo0, zCargo1, cwY);                                          // catwalk
  surf(-0.6, 0.6, zCargo1, zCargo1 + 3.6, cwY, fb); surf(-0.6, 0.6, zCargo0, zCargo0 - 3.6, cwY, fb);
  surf(-W2 + 0.35, W2 - 0.35, zf + 0.35, zf + wd - 0.35, yb);                        // köşk içi
  block(-W2 + 0.3, W2 - 0.3, zf, zf + 1.55, yb);                                     // ön konsol
  block(-0.45, 0.45, zf + 2.05, zf + 2.75, yb);                                      // dümen
  for (const s of [-1, 1]) block(s * 1.4 - 0.4, s * 1.4 + 0.4, zf + 2.0, zf + 2.8, yb); // koltuklar
  block(W2 - 3.6, W2 - 0.3, zf + wd - 1.5, zf + wd, yb);                             // harita masası
  for (const s of [-1, 1]) {
    surf(s * (W2 - 0.6), s * (W2 + 0.6), dz0 + 0.1, dz1 - 0.1, yb);                  // kapı
    surf(s * (W2 + 0.2), s * (hb + 0.2), zf + 0.25, zf + 3.3, yb);                    // kanat
  }
  surf(stX - stW / 2 + 0.05, stX + stW / 2 - 0.05, stZ0 - 0.2, stZ1, yb, fb);       // dış merdiven
  surf(stX - stW / 2 + 0.05, stX + stW / 2 - 0.05, stZ0 - 0.4, stZ0 + 0.05, yb);    // merdiven başı
  const walk = {
    surfaces: S, blocks: Bk,
    at(x, z, ycur) {
      let best = null, bd = 1e9;
      for (const s of S) {
        if (x < s.x0 || x > s.x1 || z < s.z0 || z > s.z1) continue;
        if (s.hullClip && Math.abs(x) > halfW(z) - 0.6) continue;
        const y = s.za === s.zb ? s.ya : s.ya + (s.yb - s.ya) * (z - s.za) / (s.zb - s.za);
        const dy = Math.abs(y - ycur); if (dy > 0.75) continue;
        if (Bk.some(b => Math.abs(b.y - y) < 0.4 && x > b.x0 && x < b.x1 && z > b.z0 && z < b.z1)) continue;
        if (dy < bd) { bd = dy; best = y; }
      }
      return best;
    },
  };
  g.userData = { L, B, fb, dims: d, lights, sup: new THREE.Group(), cat: 'tanker', walk, screens, radars,
    bridgeEye: V(0, yb + 1.78, zf + 4.3), spawn: { x: 0, z: zf + 4.6, y: yb, yaw: 0 } };   // köşk ortası, pruvaya bakar
  return g;
}

function flagTex() { const c = document.createElement('canvas'); c.width = 240; c.height = 160; const g = c.getContext('2d');
  g.fillStyle = '#e30a17'; g.fillRect(0, 0, 240, 160); g.fillStyle = '#fff'; g.beginPath(); g.arc(90, 80, 40, 0, 7); g.fill();
  g.fillStyle = '#e30a17'; g.beginPath(); g.arc(100, 80, 32, 0, 7); g.fill(); g.fillStyle = '#fff';
  g.beginPath(); for (let k = 0; k < 10; k++) { const r = k % 2 ? 7 : 17, a = k * Math.PI / 5; g.lineTo(140 + Math.cos(a) * r, 80 + Math.sin(a) * r); } g.fill();
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t; }
function windowRowTex() { const c = document.createElement('canvas'); c.width = 128; c.height = 128; const g = c.getContext('2d');
  g.fillStyle = '#eef0ee'; g.fillRect(0, 0, 128, 128); g.fillStyle = '#3c4d5c'; g.fillRect(30, 40, 68, 46); g.fillStyle = '#7d93a6'; g.fillRect(30, 40, 68, 8);
  g.strokeStyle = '#c9cfcf'; g.lineWidth = 4; g.strokeRect(30, 40, 68, 46);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = THREE.RepeatWrapping; return t; }

// ---------- köprüüstü içi: konsollar, canlı ekranlar, dümen, koltuklar ----------
function buildBridgeInterior(p, { W2, yb, zf, wd, wh }) {
  const scr = {};
  const mkScreen = (w, h, cw, ch) => { const c = document.createElement('canvas'); c.width = cw; c.height = ch; const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ map: t, toneMapped: false })); return { c, g: c.getContext('2d'), t, m }; };
  // ön konsol: alt gövde + eğik üst panel
  const cz = zf + 0.95;
  box(p, W2 * 2 - 0.6, 0.85, 1.2, MAT.console, 0, yb, cz);
  const tilt = new THREE.Mesh(new THREE.BoxGeometry(W2 * 2 - 0.6, 0.06, 0.9), MAT.console); tilt.position.set(0, yb + 1.0, cz + 0.25); tilt.rotation.x = -0.55; p.add(tilt);
  box(p, W2 * 2 - 0.6, 0.35, 0.35, MAT.console, 0, yb + 0.85, cz - 0.42);
  // ekranlar (sırayla: radar | ECDIS | seyir bilgisi | radar2 | alarm)
  const place = (s, x, w = 0.62, h = 0.42) => { s.m.position.set(x, yb + 1.12, cz + 0.12); s.m.rotation.x = -0.55; p.add(s.m);
    box(p, w + 0.06, 0.03, h * 0.9 + 0.06, MAT.black, x, yb + 1.08, cz + 0.13).rotation.x = -0.55; };
  scr.radar = mkScreen(0.6, 0.6, 320, 320); place(scr.radar, -1.6, 0.6, 0.6); scr.radar.m.position.y += 0.08;
  scr.ecdis = mkScreen(0.9, 0.6, 480, 320); place(scr.ecdis, -0.6, 0.9, 0.6); scr.ecdis.m.position.y += 0.08;
  scr.conn = mkScreen(0.7, 0.42, 420, 252); place(scr.conn, 0.4);
  scr.radar2 = mkScreen(0.6, 0.6, 320, 320); place(scr.radar2, 1.4, 0.6, 0.6); scr.radar2.m.position.y += 0.08;
  scr.alarm = mkScreen(0.5, 0.3, 300, 180); place(scr.alarm, 2.3, 0.5, 0.3);
  // tavana asılı gösterge paneli
  const ov = mkScreen(2.6, 0.32, 900, 110); ov.m.position.set(0, yb + wh - 0.55, zf + 0.58); ov.m.rotation.x = 0.12; p.add(ov.m); scr.over = ov;
  box(p, 2.8, 0.42, 0.18, MAT.black, 0, yb + wh - 0.76, zf + 0.36);
  // telgraf/kollar, düğmeler
  for (const x of [0.95, 1.1]) { cyl(p, 0.03, 0.03, 0.25, MAT.steel, x, yb + 1.0, cz + 0.4); const k = new THREE.Mesh(new THREE.SphereGeometry(0.05, 8, 6), MAT.red); k.position.set(x, yb + 1.27, cz + 0.4); p.add(k); }
  // dümen standı + küçük dümen simidi
  box(p, 0.6, 1.0, 0.5, MAT.console, 0, yb, zf + 2.4);
  const wheel = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.025, 8, 24), MAT.black); wheel.position.set(0, yb + 1.15, zf + 2.68); wheel.rotation.x = -0.35; p.add(wheel); scr.wheel = wheel;
  for (let k = 0; k < 3; k++) { const sp = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.02, 0.02), MAT.black); sp.rotation.z = k * Math.PI / 3; wheel.add(sp); }
  const ap = mkScreen(0.3, 0.18, 200, 120); ap.m.position.set(0, yb + 0.92, zf + 2.66); ap.m.rotation.x = -0.6; p.add(ap.m); scr.ap = ap;
  // kaptan/pilot koltukları
  for (const s of [-1, 1]) { const x = s * 1.4, z = zf + 2.4;
    cyl(p, 0.08, 0.2, 0.55, MAT.steel, x, yb, z); box(p, 0.6, 0.12, 0.6, MAT.chair, x, yb + 0.55, z); box(p, 0.6, 0.75, 0.12, MAT.chair, x, yb + 0.67, z + 0.27);
    for (const ss of [-1, 1]) box(p, 0.08, 0.08, 0.5, MAT.chair, x + ss * 0.3, yb + 0.85, z); }
  // harita masası, VHF, saat, yangın tüpü, tavan ışıkları, perde
  box(p, 3.2, 0.95, 1.3, mat('#5a4a3a'), W2 - 1.95, yb, zf + wd - 0.85);
  const chart = new THREE.Mesh(new THREE.PlaneGeometry(2.6, 1.0), new THREE.MeshStandardMaterial({ color: '#e6e1cf' })); chart.rotation.x = -Math.PI / 2; chart.position.set(W2 - 1.95, yb + 0.96, zf + wd - 0.85); p.add(chart);
  for (let k = 0; k < 3; k++) box(p, 0.4, 0.15, 0.25, MAT.black, -W2 + 1 + k * 0.6, yb + 1.6, zf + wd - 0.25);
  const clk = new THREE.Mesh(new THREE.CircleGeometry(0.2, 24), new THREE.MeshBasicMaterial({ color: '#f5f5f5' })); clk.position.set(-1.6, yb + 2.4, zf + wd - 0.11); clk.rotation.y = Math.PI; p.add(clk);
  cyl(p, 0.09, 0.09, 0.55, MAT.red, -W2 + 0.4, yb, zf + wd - 0.4);
  for (let k = -1; k <= 1; k++) { const l = new THREE.Mesh(new THREE.PlaneGeometry(1.2, 0.4), new THREE.MeshBasicMaterial({ color: '#fffbea' })); l.rotation.x = Math.PI / 2; l.position.set(k * W2 * 0.6, yb + wh - 0.01, zf + wd * 0.55); p.add(l); scr['lamp' + k] = l; }
  return scr;
}

// ---------- mürettebat avatarı ----------
export class Avatar {
  constructor(ship) {
    this.ship = ship; const sp = ship.userData.spawn;
    this.x = sp.x; this.z = sp.z; this.y = sp.y; this.yaw = sp.yaw; this.phase = 0; this.speed = 0; this.fp = false;
    const g = this.g = new THREE.Group(); ship.add(g);
    const uni = mat('#1d2a44', { roughness: 0.8 }), shirt = mat('#f2f2f2', { roughness: 0.7 }), skin = mat('#d9a37e', { roughness: 0.7 }), shoe = mat('#111');
    const limb = (r, l, m) => { const o = new THREE.Group(); const c = new THREE.Mesh(new THREE.CapsuleGeometry(r, l, 4, 10), m); c.position.y = -l / 2 - r * 0.4; o.add(c); return o; };
    this.legL = limb(0.085, 0.72, uni); this.legL.position.set(-0.11, 0.92, 0); g.add(this.legL);
    this.legR = limb(0.085, 0.72, uni); this.legR.position.set(0.11, 0.92, 0); g.add(this.legR);
    for (const lg of [this.legL, this.legR]) { const f = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.08, 0.26), shoe); f.position.set(0, -0.9, -0.05); lg.add(f); }
    const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.19, 0.42, 4, 12), shirt); torso.position.y = 1.22; torso.scale.set(1.15, 1, 0.75); g.add(torso);
    const jacket = new THREE.Mesh(new THREE.CapsuleGeometry(0.2, 0.36, 4, 12), uni); jacket.position.y = 1.2; jacket.scale.set(1.18, 1, 0.8); g.add(jacket);
    const pel = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.16, 0.22), uni); pel.position.y = 0.95; g.add(pel);
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.07, 0.1, 10), skin); neck.position.y = 1.53; g.add(neck);
    const head = this.head = new THREE.Mesh(new THREE.SphereGeometry(0.115, 16, 12), skin); head.position.y = 1.66; head.scale.set(0.92, 1.1, 1); g.add(head);
    const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.125, 0.12, 0.07, 16), shirt); cap.position.y = 1.77; g.add(cap);
    const peak = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.015, 0.09), shoe); peak.position.set(0, 1.745, -0.12); g.add(peak);
    const band = new THREE.Mesh(new THREE.CylinderGeometry(0.122, 0.122, 0.025, 16), shoe); band.position.y = 1.745; g.add(band);
    this.armL = limb(0.06, 0.56, uni); this.armL.position.set(-0.27, 1.45, 0); g.add(this.armL);
    this.armR = limb(0.06, 0.56, uni); this.armR.position.set(0.27, 1.45, 0); g.add(this.armR);
    for (const a of [this.armL, this.armR]) { const hnd = new THREE.Mesh(new THREE.SphereGeometry(0.055, 8, 6), skin); hnd.position.y = -0.72; a.add(hnd); }
    for (const s of [-1, 1]) { const ep = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.02, 0.08), mat('#d4af37', { metalness: 0.7 })); ep.position.set(s * 0.24, 1.48, 0); g.add(ep); }
    this.place();
  }
  place() { this.g.position.set(this.x, this.y, this.z); this.g.rotation.y = -this.yaw; }
  update(dt, keys) {
    const turn = (keys.ArrowLeft || keys.KeyA ? -1 : 0) + (keys.ArrowRight || keys.KeyD ? 1 : 0);
    const fwd = (keys.ArrowUp || keys.KeyW ? 1 : 0) - (keys.ArrowDown || keys.KeyS ? 1 : 0);
    this.yaw += turn * 2.3 * dt;
    const target = fwd * (keys.ShiftLeft || keys.ShiftRight ? 3.4 : 1.5) * (fwd < 0 ? 0.6 : 1);
    this.speed += (target - this.speed) * Math.min(1, dt * 8);
    const fx = Math.sin(this.yaw), fz = -Math.cos(this.yaw), step = this.speed * dt, walk = this.ship.userData.walk;
    const tryMove = (nx, nz) => { const y = walk.at(nx, nz, this.y); if (y == null) return false; this.x = nx; this.z = nz; this.y = y; return true; };
    if (Math.abs(step) > 1e-4 && !tryMove(this.x + fx * step, this.z + fz * step)) {   // duvar boyunca kay
      if (!tryMove(this.x + fx * step, this.z)) tryMove(this.x, this.z + fz * step);
    }
    const a = Math.min(1, Math.abs(this.speed) / 1.5);
    this.phase += dt * (2.2 + Math.abs(this.speed) * 2.4) * (Math.abs(this.speed) > 0.05 ? 1 : 0);
    const sw = Math.sin(this.phase) * 0.6 * a;
    this.legL.rotation.x = sw; this.legR.rotation.x = -sw; this.armL.rotation.x = -sw * 0.8; this.armR.rotation.x = sw * 0.8;
    this.g.position.y = this.y + Math.abs(Math.cos(this.phase)) * 0.04 * a;
    this.g.position.x = this.x; this.g.position.z = this.z; this.g.rotation.y = -this.yaw;
  }
  // kamera: üçüncü şahıs (omuz üstü) veya birinci şahıs; extraYaw/pitch fareden (derece)
  camera(cam, extraYaw = 0, pitch = 0) {
    const yaw = this.yaw + extraYaw * Math.PI / 180, fx = Math.sin(yaw), fz = -Math.cos(yaw), p = pitch * Math.PI / 180;
    const ship = this.ship; ship.updateMatrixWorld();
    this.g.visible = !this.fp;
    let eye, look;
    if (this.fp) { eye = V(this.x, this.y + 1.68, this.z); look = V(this.x + fx * 10 * Math.cos(p), this.y + 1.68 + 10 * Math.sin(p), this.z + fz * 10 * Math.cos(p)); }
    else { eye = V(this.x - fx * 2.6, this.y + 2.1 - p / 30, this.z - fz * 2.6); look = V(this.x + fx * 1.5, this.y + 1.45 + Math.sin(p) * 3, this.z + fz * 1.5); }
    cam.position.copy(ship.localToWorld(eye)); cam.up.set(0, 1, 0); cam.lookAt(ship.localToWorld(look)); cam.fov = this.fp ? 70 : 60;
  }
}

// ---------- ekran çizimi ----------
export function drawScreens(scr, st) {
  const { own, tg, mapCanvas, t, intervened } = st;
  // radar (baş yukarı, 3 deniz mili)
  for (const [s, range, sweepSp] of [[scr.radar, 5556, 1.2], [scr.radar2, 2778, 1.6]]) {
    const g = s.g, w = s.c.width, R = w * 0.46, cx = w / 2, cy = w / 2;
    g.fillStyle = '#020806'; g.fillRect(0, 0, w, w);
    g.strokeStyle = 'rgba(60,220,120,.35)'; g.lineWidth = 1;
    for (let k = 1; k <= 3; k++) { g.beginPath(); g.arc(cx, cy, R * k / 3, 0, 7); g.stroke(); }
    g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx, cy - R); g.stroke();
    const sw = (t * sweepSp) % (2 * Math.PI);
    const gr = g.createConicGradient ? g.createConicGradient(sw - Math.PI / 2 - 0.6, cx, cy) : null;
    if (gr) { gr.addColorStop(0, 'rgba(60,255,140,0)'); gr.addColorStop(0.095, 'rgba(60,255,140,.35)'); gr.addColorStop(0.1, 'rgba(60,255,140,0)'); g.fillStyle = gr; g.beginPath(); g.arc(cx, cy, R, 0, 7); g.fill(); }
    for (const { tr, s: smp, r } of tg) {
      if (smp.range > range) continue;
      const brg = (Math.atan2(smp.x - own.x, smp.y - own.y) - own.heading * Math.PI / 180), rr = smp.range / range * R;
      const px = cx + Math.sin(brg) * rr, py = cy - Math.cos(brg) * rr, sz = tr.large ? 3.5 : 2;
      g.fillStyle = r >= 60 ? '#ff5050' : r >= 30 ? '#ffd040' : '#7dffb0'; g.beginPath(); g.arc(px, py, sz, 0, 7); g.fill();
      if (tr.large && smp.sog > 1) { const a = (smp.heading - own.heading) * Math.PI / 180, vl = smp.sog * 0.514 * 360 / range * R;
        g.strokeStyle = g.fillStyle; g.beginPath(); g.moveTo(px, py); g.lineTo(px + Math.sin(a) * vl, py - Math.cos(a) * vl); g.stroke(); }
    }
    g.fillStyle = '#7dffb0'; g.font = '13px monospace'; g.fillText(`${(range / 1852).toFixed(1)} NM  HEAD UP`, 8, 16); g.fillText(`HDG ${own.heading.toFixed(1)}°`, 8, w - 8);
    s.t.needsUpdate = true;
  }
  // ECDIS = canlı 2D harita
  if (mapCanvas) { const g = scr.ecdis.g, c = scr.ecdis.c; g.fillStyle = '#0b1626'; g.fillRect(0, 0, c.width, c.height);
    const s = Math.min(c.width / mapCanvas.width, c.height / mapCanvas.height); g.drawImage(mapCanvas, (c.width - mapCanvas.width * s) / 2, (c.height - mapCanvas.height * s) / 2, mapCanvas.width * s, mapCanvas.height * s);
    g.fillStyle = '#9fd0ff'; g.font = 'bold 14px sans-serif'; g.fillText('ECDIS', 8, 18); scr.ecdis.t.needsUpdate = true; }
  // seyir bilgisi
  { const g = scr.conn.g, c = scr.conn.c, r = own.risk ?? 0; g.fillStyle = '#06101c'; g.fillRect(0, 0, c.width, c.height);
    g.font = 'bold 22px monospace'; g.fillStyle = '#9fd0ff';
    g.fillText(`SOG ${own.sog.toFixed(1)} kn`, 14, 36); g.fillText(`HDG ${own.heading.toFixed(1).padStart(5, '0')}°`, 14, 70);
    g.fillText(`ROT ${(own.rot >= 0 ? '+' : '') + own.rot.toFixed(1)}°/dk`, 14, 104);
    g.fillStyle = r >= 60 ? '#ff5050' : r >= 30 ? '#ffd040' : '#40e090'; g.fillText(`RİSK ${Math.round(r)} ${r >= 60 ? 'YÜKSEK' : r >= 30 ? 'ORTA' : 'DÜŞÜK'}`, 14, 146);
    const top = tg[0]; g.font = '18px monospace'; g.fillStyle = '#cfe4ff';
    if (top && top.s.tcpa > 0) g.fillText(`CPA ${Math.round(top.s.cpa)} m  TCPA ${Math.round(top.s.tcpa / 60)} dk`, 14, 182);
    g.fillStyle = intervened ? '#ffd040' : '#40e090'; g.fillText(intervened ? 'GÜVENLİK KATMANI DEVREDE' : 'YAPAY KAPTAN: NORMAL SEYİR', 14, 224);
    scr.conn.t.needsUpdate = true; }
  // alarm paneli
  { const g = scr.alarm.g, c = scr.alarm.c, r = own.risk ?? 0, blink = (t * 2 | 0) % 2; g.fillStyle = '#120808'; g.fillRect(0, 0, c.width, c.height);
    g.font = 'bold 22px sans-serif'; g.fillStyle = r >= 60 && blink ? '#ff3b30' : '#553333'; g.fillText('ÇATIŞMA ALARMI', 16, 50);
    g.fillStyle = intervened ? '#ffd040' : '#335533'; g.fillText('MANEVRA', 16, 100); g.fillStyle = '#40e090'; g.font = '16px sans-serif'; g.fillText('AIS · GPS · GYRO OK', 16, 150);
    scr.alarm.t.needsUpdate = true; }
  // tavan paneli
  { const g = scr.over.g, c = scr.over.c; g.fillStyle = '#000'; g.fillRect(0, 0, c.width, c.height); g.font = 'bold 54px monospace';
    const rud = Math.max(-35, Math.min(35, own.rot * 0.9));
    const items = [['HDG', own.heading.toFixed(1)], ['ROT', (own.rot >= 0 ? '+' : '') + own.rot.toFixed(1)], ['SOG', own.sog.toFixed(1)], ['DÜMEN', (rud < 0 ? 'İ ' : 'S ') + Math.abs(rud).toFixed(0)]];
    items.forEach(([k, v], i) => { const x = 10 + i * 225; g.fillStyle = '#ff9a3c'; g.font = '20px monospace'; g.fillText(k, x, 26); g.font = 'bold 50px monospace'; g.fillText(v, x, 92); });
    scr.over.t.needsUpdate = true;
    if (scr.wheel) scr.wheel.rotation.z = -rud * Math.PI / 180 * 3; }
  { const g = scr.ap.g, c = scr.ap.c; g.fillStyle = '#04120a'; g.fillRect(0, 0, c.width, c.height); g.fillStyle = '#40e090'; g.font = 'bold 22px monospace';
    g.fillText('OTOPİLOT', 12, 34); g.font = '18px monospace'; g.fillText('YAPAY KAPTAN', 12, 70); g.fillText(`SET ${own.cog.toFixed(0)}°`, 12, 102); scr.ap.t.needsUpdate = true; }
}
