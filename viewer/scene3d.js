// Gerçekçi sahne katmanı: gökyüzü, dalgalı su, kara + şehir, gemi modelleri, asma köprüler, iz köpüğü, gün/akşam/gece.
// Dış kaynak / internet gerektirmez: tüm doku ve modeller kodla üretilir. Kara: viewer/assets/land.png (scripts/build_land.py).
import * as THREE from 'three';

const D2R = Math.PI / 180;
export const W = (x, y, h = 0) => new THREE.Vector3(x, h, -y);   // dünya (x doğu, y kuzey, h yukarı) -> three

// ---------- tekrar üretilebilir rastgele ----------
function rng(seed) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }

// ---------- zaman dilimleri ----------
export const PRESETS = {
  gun:    { sunEl: 42, sunAz: 215, sun: '#fff0d8', sunI: 2.6, hemiSky: '#cfe2ff', hemiGnd: '#46523f', hemiI: 0.9,
            zenith: '#2f6fc4', horizon: '#c4d8ea', fog: 0.000075, deep: '#0b3550', shallow: '#1d6a7a', exp: 0.9, night: 0 },
  aksam:  { sunEl: 5, sunAz: 258, sun: '#ffa65c', sunI: 2.0, hemiSky: '#f6c49c', hemiGnd: '#2b2733', hemiI: 0.55,
            zenith: '#2a4677', horizon: '#f2a465', fog: 0.00009, deep: '#10263a', shallow: '#2c4a5a', exp: 0.95, night: 0.35 },
  gece:   { sunEl: 32, sunAz: 140, sun: '#9db2ff', sunI: 0.35, hemiSky: '#33456b', hemiGnd: '#07090d', hemiI: 0.35,
            zenith: '#02050f', horizon: '#1b2a45', fog: 0.00011, deep: '#071a2a', shallow: '#0f2a3c', exp: 1.25, night: 1 },
};

export class World {
  constructor(renderer, scene) {
    this.renderer = renderer; this.scene = scene; this.time = 0; this.night = 0;
    renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 0.9;
    scene.fog = new THREE.FogExp2('#c4d8ea', 0.000075);
    this.hemi = new THREE.HemisphereLight('#cfe2ff', '#46523f', 0.9); scene.add(this.hemi);
    this.sun = new THREE.DirectionalLight('#fff0d8', 2.6); scene.add(this.sun); scene.add(this.sun.target);
    this.sunDir = new THREE.Vector3(0, 1, 0);
    this._sky(); this._water();
    this.ships = []; this.bridges = []; this.wakes = [];
    this.glowTex = glowTexture();
  }

  // ---------- gökyüzü ----------
  _sky() {
    this.skyU = { zenith: { value: new THREE.Color() }, horizon: { value: new THREE.Color() }, sunDir: { value: new THREE.Vector3() },
                  sunCol: { value: new THREE.Color() }, night: { value: 0 } };
    const m = new THREE.ShaderMaterial({
      uniforms: this.skyU, side: THREE.BackSide, depthWrite: false, fog: false,
      vertexShader: `varying vec3 vDir; void main(){ vDir = normalize((modelMatrix*vec4(position,1.)).xyz - cameraPosition);
        gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); gl_Position.z = gl_Position.w; }`,
      fragmentShader: `uniform vec3 zenith, horizon, sunDir, sunCol; uniform float night; varying vec3 vDir;
        float h(vec3 p){ return fract(sin(dot(p, vec3(12.9898,78.233,45.164)))*43758.5453); }
        void main(){ vec3 d = normalize(vDir); float y = d.y;
          vec3 c = mix(horizon, zenith, pow(clamp(y,0.,1.), 0.45));
          if (y < 0.) c = mix(horizon, horizon*0.85, clamp(-y*6.,0.,1.));
          float sd = max(dot(d, sunDir), 0.);
          c += sunCol * (pow(sd, 6.)*0.25 + pow(sd, 64.)*0.5) * (1.-night*0.7);
          c += sunCol * smoothstep(0.9993, 0.9997, sd) * (night>0.5 ? 1.2 : 8.);
          if (night > 0.5 && y > 0.02) { vec3 q = floor(d*420.); float s = h(q); c += vec3(step(0.9975, s)) * (0.4+0.6*h(q+1.)) * smoothstep(0.02,0.3,y); }
          gl_FragColor = vec4(c,1.);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`,
    });
    this.skyMesh = new THREE.Mesh(new THREE.SphereGeometry(30000, 48, 24), m); this.skyMesh.frustumCulled = false; this.skyMesh.renderOrder = -1;
    this.scene.add(this.skyMesh);
  }

  // ---------- su (dalga normalli, fresnel yansımalı) ----------
  _water() {
    this.waterU = THREE.UniformsUtils.merge([THREE.UniformsLib.fog, {
      time: { value: 0 }, sunDir: { value: new THREE.Vector3() }, sunCol: { value: new THREE.Color() },
      zenith: { value: new THREE.Color() }, horizon: { value: new THREE.Color() }, deep: { value: new THREE.Color() },
      shallow: { value: new THREE.Color() }, night: { value: 0 } }]);
    const m = new THREE.ShaderMaterial({
      uniforms: this.waterU, fog: true,
      vertexShader: `varying vec3 vW;
        #include <fog_pars_vertex>
        void main(){ vec4 w = modelMatrix*vec4(position,1.); vW = w.xyz; vec4 mvPosition = viewMatrix*w; gl_Position = projectionMatrix*mvPosition;
          #include <fog_vertex>
        }`,
      fragmentShader: `uniform float time, night; uniform vec3 sunDir, sunCol, zenith, horizon, deep, shallow; varying vec3 vW;
        #include <fog_pars_fragment>
        vec2 wave(vec2 p, vec2 dir, float k, float a, float sp){ float ph = dot(p, dir)*k + time*sp; return dir * (a*k*cos(ph)); }
        float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7)))*43758.5453); }
        float vnoise(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
          return mix(mix(hash(i),hash(i+vec2(1,0)),f.x), mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x), f.y); }
        void main(){
          vec2 p = vW.xz; float dist = length(cameraPosition - vW);
          vec2 g = vec2(0.);
          g += wave(p, normalize(vec2( 0.8, 0.6)), 0.050, 0.55, 1.1);
          g += wave(p, normalize(vec2(-0.3, 1.0)), 0.083, 0.30, 1.5);
          g += wave(p, normalize(vec2( 1.0,-0.2)), 0.140, 0.16, 2.1);
          g += wave(p, normalize(vec2(-0.7,-0.7)), 0.230, 0.09, 2.7);
          g += wave(p, normalize(vec2( 0.2,-1.0)), 0.390, 0.05, 3.6);
          g += wave(p, normalize(vec2( 0.9, 0.4)), 0.700, 0.028, 4.8);
          vec2 q = p*0.35 + vec2(time*0.25, time*0.18);
          g += (vec2(vnoise(q+vec2(.13,0.)), vnoise(q+vec2(0.,.13))) - vnoise(q)) * 0.9;
          float fade = clamp(1.0 - dist/9000., 0.15, 1.);         // uzakta dalga detayı azalır (aliasing)
          vec3 n = normalize(vec3(-g.x*fade, 1.0, -g.y*fade));
          vec3 v = normalize(cameraPosition - vW);
          vec3 r = reflect(-v, n); r.y = abs(r.y);
          vec3 sky = mix(horizon, zenith, pow(clamp(r.y,0.,1.), 0.45));
          float fres = 0.02 + 0.98*pow(1. - max(dot(n, v), 0.), 5.);
          float diff = max(dot(n, sunDir), 0.);
          vec3 body = mix(deep, shallow, 0.25 + 0.35*diff) * (0.35 + 0.65*max(sunDir.y,0.15));
          vec3 col = mix(body, sky, clamp(fres, 0., 1.));
          float spec = pow(max(dot(r, sunDir), 0.), mix(900., 120., night*0.4));
          col += sunCol * spec * (night > 0.5 ? 1.5 : 6.0);
          col += sunCol * pow(max(dot(r, sunDir), 0.), 18.) * 0.12;           // güneş yolu parıltısı
          gl_FragColor = vec4(col, 1.);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
          #include <fog_fragment>
        }`,
    });
    this.water = new THREE.Mesh(new THREE.PlaneGeometry(120000, 120000), m);
    this.water.rotation.x = -Math.PI / 2; this.water.frustumCulled = false; this.scene.add(this.water);
  }

  setPreset(name) {
    const P = PRESETS[name] || PRESETS.gun; this.preset = name; this.night = P.night;
    const el = P.sunEl * D2R, az = P.sunAz * D2R;
    this.sunDir.set(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el)).normalize();
    this.sun.color.set(P.sun); this.sun.intensity = P.sunI;
    this.hemi.color.set(P.hemiSky); this.hemi.groundColor.set(P.hemiGnd); this.hemi.intensity = P.hemiI;
    this.scene.fog.color.set(P.horizon); this.scene.fog.density = P.fog;
    this.renderer.toneMappingExposure = P.exp;
    for (const U of [this.skyU, this.waterU]) {
      U.zenith.value.set(P.zenith); U.horizon.value.set(P.horizon); U.sunDir.value.copy(this.sunDir);
      U.sunCol.value.set(P.sun); U.night.value = P.night;
    }
    this.waterU.deep.value.set(P.deep); this.waterU.shallow.value.set(P.shallow);
    if (this.winMat) { this.winMat.emissiveIntensity = P.night > 0.5 ? 1.6 : P.night > 0 ? 0.5 : 0; }
    if (this.palMat) { this.palMat.emissiveIntensity = P.night > 0.5 ? 1.2 : P.night > 0 ? 0.4 : 0; }
    if (this.lmLights) this.lmLights.visible = P.night > 0.2;
    for (const m of this.floodMats || []) { m.emissive.set('#ffd29a'); m.emissiveIntensity = P.night > 0.5 ? 0.32 : 0; }   // gece projektör aydınlatması
    if (this.quayMat) this.quayMat.color.set(P.night > 0.5 ? '#3a3a3a' : '#9a958b');
    for (const s of this.ships) s.userData.lights && (s.userData.lights.visible = P.night > 0.2);
    for (const b of this.bridges) b.userData.led.visible = P.night > 0.2;
    const dimL = P.night > 0.5 ? 0.35 : P.night > 0 ? 0.85 : 1;
    for (const m of [this.terrainMat, this.outerMat, this.treeMat]) if (m) m.color.setScalar(dimL);
  }

  // ---------- kara + şehir (gerçek veri: Copernicus DEM, Sentinel-2, OpenStreetMap) ----------
  async loadLand(base = 'assets/', onStep = () => {}) {
    let meta;
    try { meta = await (await fetch(base + 'land.json')).json(); } catch (e) { return false; }
    const readPng = async (url) => { const bmp = await createImageBitmap(await (await fetch(url)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
      const cv = new OffscreenCanvas(bmp.width, bmp.height), cx = cv.getContext('2d', { willReadFrequently: true });
      cx.drawImage(bmp, 0, 0); return { w: bmp.width, h: bmp.height, px: cx.getImageData(0, 0, bmp.width, bmp.height).data, bmp }; };
    const decode = (img, m) => { const H = new Float32Array(m.nx * m.ny);
      for (let k = 0; k < H.length; k++) H[k] = m.hmin + (img.px[4 * k] * 256 + img.px[4 * k + 1]) / 65535 * m.hrange; return H; };
    const sampler = (H, m) => (x, y) => {
      const fx = Math.min(m.nx - 1.001, Math.max(0, (x - m.x0) / m.cell - 0.5)), fy = Math.min(m.ny - 1.001, Math.max(0, (m.y1 - y) / m.cell - 0.5));
      const i = Math.floor(fx), j = Math.floor(fy), a = fx - i, b = fy - j, k = j * m.nx + i;
      return (H[k] * (1 - a) + H[k + 1] * a) * (1 - b) + (H[k + m.nx] * (1 - a) + H[k + m.nx + 1] * a) * b; };
    onStep('Yükseklik verisi…');
    const img = await readPng(base + 'land.png'), nx = meta.nx, ny = meta.ny, cell = meta.cell;
    const H = decode(img, meta), Dst = new Float32Array(nx * ny);
    for (let k = 0; k < nx * ny; k++) Dst[k] = (img.px[4 * k + 2] >> 1) * 20;
    const L = this.land = { meta, H, Dst, nx, ny, cell };
    L.idx = (x, y) => { const i = Math.min(nx - 1, Math.max(0, Math.floor((x - meta.x0) / cell))), j = Math.min(ny - 1, Math.max(0, Math.floor((meta.y1 - y) / cell))); return j * nx + i; };
    L.h = sampler(H, meta);
    try { const om = await (await fetch(base + 'outer.json')).json(), oi = await readPng(base + 'outer.png'); L.outer = { meta: om, H: decode(oi, om) }; L.outer.h = sampler(L.outer.H, om); } catch (e) { }
    onStep('Uydu görüntüsü…');
    if (meta.sat) {
      const si = await readPng(base + meta.sat); L.sat = si;
      L.satAt = (x, y) => { const i = Math.min(si.w - 1, Math.max(0, Math.floor((x - meta.x0) / (meta.x1 - meta.x0) * si.w))),
        j = Math.min(si.h - 1, Math.max(0, Math.floor((meta.y1 - y) / (meta.y1 - meta.y0) * si.h))), k = 4 * (j * si.w + i);
        return [si.px[k], si.px[k + 1], si.px[k + 2]]; };
    }
    this.attribution = meta.attribution || '';
    try { this.lm = await (await fetch(base + 'landmarks.json')).json(); } catch (e) { this.lm = null; }
    onStep('Arazi…'); this._terrain();
    onStep('Binalar (OpenStreetMap)…'); await this._buildings(base);
    onStep('Simge yapılar…'); this._landmarks();
    onStep('Ağaçlar…'); this._trees();
    this.landMap = this._landCanvas();
    return true;
  }

  _terrain() {
    const L = this.land, m = L.meta;
    // ince arazi: uydu dokulu
    const step = 40, cols = Math.round((m.x1 - m.x0) / step) + 1, rows = Math.round((m.y1 - m.y0) / step) + 1;
    const pos = new Float32Array(cols * rows * 3), uv = new Float32Array(cols * rows * 2);
    for (let r = 0; r < rows; r++) for (let q = 0; q < cols; q++) {
      const x = m.x0 + q * step, y = m.y1 - r * step, k = r * cols + q;
      const hv = L.h(x, y), land = L.H[L.idx(x, y)] > 0;
      pos[3 * k] = x; pos[3 * k + 1] = land ? Math.max(hv, 1.6) : Math.min(hv, -4); pos[3 * k + 2] = -y;
      uv[2 * k] = (x - m.x0) / (m.x1 - m.x0); uv[2 * k + 1] = (y - m.y0) / (m.y1 - m.y0);
    }
    const idx = [];
    for (let r = 0; r < rows - 1; r++) for (let q = 0; q < cols - 1; q++) {
      const a = r * cols + q, b = a + 1, d = a + cols, e = d + 1;
      if (pos[3 * a + 1] < -5 && pos[3 * b + 1] < -5 && pos[3 * d + 1] < -5 && pos[3 * e + 1] < -5) continue;
      idx.push(a, d, b, b, d, e);
    }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    g.setIndex(idx); g.computeVertexNormals();
    let map = null;
    if (L.sat) { map = new THREE.CanvasTexture(L.sat.bmp); map.colorSpace = THREE.SRGBColorSpace; map.anisotropy = 16;
      map.generateMipmaps = true; map.minFilter = THREE.LinearMipmapLinearFilter; }
    this.terrainMat = new THREE.MeshStandardMaterial({ map, color: '#ffffff', roughness: 0.97, metalness: 0 });
    // uydu görüntüsü yukarıdan çekildiği için biraz koyu ve düz: hafif kontrast/parlaklık
    this.terrainMat.onBeforeCompile = sh => { sh.fragmentShader = sh.fragmentShader.replace('#include <map_fragment>',
      `#include <map_fragment>
       diffuseColor.rgb = pow(diffuseColor.rgb, vec3(0.92)) * 1.25;`); };
    const fine = new THREE.Mesh(g, this.terrainMat); fine.frustumCulled = false; this.scene.add(fine);
    this._quays(pos, cols, rows);
    // dış halka: 200 m, renk yükseklikten
    if (L.outer) {
      const om = L.outer.meta, st = 400, oc = Math.round((om.x1 - om.x0) / st) + 1, orr = Math.round((om.y1 - om.y0) / st) + 1;
      const p = new Float32Array(oc * orr * 3), c = new Float32Array(oc * orr * 3), col = new THREE.Color(), lo = new THREE.Color('#5f6a4a'), hi = new THREE.Color('#3f5233'), urb = new THREE.Color('#8d8172');
      const R = rng(5);
      for (let r = 0; r < orr; r++) for (let q = 0; q < oc; q++) {
        const x = om.x0 + q * st, y = om.y1 - r * st, k = r * oc + q, inside = x > m.x0 + 50 && x < m.x1 - 50 && y > m.y0 + 50 && y < m.y1 - 50;
        let h = L.outer.h(x, y); if (inside) h = -30;
        p[3 * k] = x; p[3 * k + 1] = h; p[3 * k + 2] = -y;
        col.copy(y < m.y0 + 4000 ? urb : lo).lerp(hi, Math.min(1, Math.max(0, h / 200)) * 0.8).lerp(urb, R() * 0.25);
        c[3 * k] = col.r; c[3 * k + 1] = col.g; c[3 * k + 2] = col.b;
      }
      const oi = [];
      for (let r = 0; r < orr - 1; r++) for (let q = 0; q < oc - 1; q++) { const a = r * oc + q, b = a + 1, d = a + oc, e = d + 1;
        if (p[3 * a + 1] < -5 && p[3 * b + 1] < -5 && p[3 * d + 1] < -5 && p[3 * e + 1] < -5) continue; oi.push(a, d, b, b, d, e); }
      const og = new THREE.BufferGeometry(); og.setAttribute('position', new THREE.BufferAttribute(p, 3)); og.setAttribute('color', new THREE.BufferAttribute(c, 3));
      og.setIndex(oi); og.computeVertexNormals();
      this.outerMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1 });
      const om3 = new THREE.Mesh(og, this.outerMat); om3.frustumCulled = false; this.scene.add(om3);
    }
  }

  // ---------- simge yapılar (konumlar OpenStreetMap'ten) ----------
  _cyl(a, b, r, mat) {      // a->b arası silindir
    const d = new THREE.Vector3().subVectors(b, a), m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, d.length(), 8), mat);
    m.position.copy(a).addScaledVector(d, 0.5); m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize()); return m;
  }
  _landmarks() {
    const L = this.land, lm = this.lm; if (!lm) return;
    const g = new THREE.Group(); this.scene.add(g);
    const stone = new THREE.MeshStandardMaterial({ color: '#cbbfa8', roughness: 0.95 }), stone2 = new THREE.MeshStandardMaterial({ color: '#b3a68e', roughness: 1 });
    const lead = new THREE.MeshStandardMaterial({ color: '#7f8a94', roughness: 0.45, metalness: 0.55 }), white = new THREE.MeshStandardMaterial({ color: '#f3f1ea', roughness: 0.6 });
    const concrete = new THREE.MeshStandardMaterial({ color: '#d5d8dc', roughness: 0.7 });
    this.floodMats = (this.floodMats || []).concat([stone, stone2, lead, white]);
    this.lmLights = new THREE.Group(); this.lmLights.visible = false; g.add(this.lmLights);
    const glow = (x, y, z, col, s) => { const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.glowTex, color: col, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
      sp.position.set(x, z, -y); sp.scale.set(s, s, 1); this.lmLights.add(sp); return sp; };
    // surlar: duvar şeridi araziyi izler
    const wallStrip = (pts, h, th, closed) => {
      const P = [], I = []; const n = pts.length;
      for (let k = 0; k < (closed ? n : n - 1); k++) {
        const [x1, y1] = pts[k], [x2, y2] = pts[(k + 1) % n], len = Math.hypot(x2 - x1, y2 - y1); if (len < 0.5) continue;
        const seg = Math.max(1, Math.ceil(len / 8));
        for (let q = 0; q < seg; q++) {
          const f0 = q / seg, f1 = (q + 1) / seg, ax = x1 + (x2 - x1) * f0, ay = y1 + (y2 - y1) * f0, bx = x1 + (x2 - x1) * f1, by = y1 + (y2 - y1) * f1;
          const nx = -(y2 - y1) / len * th / 2, ny = (x2 - x1) / len * th / 2, ha = L.h(ax, ay), hb = L.h(bx, by);
          const v = P.length / 3, crenel = (q % 2) ? 0 : 1.4;
          for (const [x, y, hh] of [[ax + nx, ay + ny, ha], [bx + nx, by + ny, hb], [bx - nx, by - ny, hb], [ax - nx, ay - ny, ha]]) { P.push(x, hh - 3, -y); }
          for (const [x, y, hh] of [[ax + nx, ay + ny, ha], [bx + nx, by + ny, hb], [bx - nx, by - ny, hb], [ax - nx, ay - ny, ha]]) { P.push(x, hh + h + crenel, -y); }
          I.push(v, v + 1, v + 5, v, v + 5, v + 4, v + 2, v + 3, v + 7, v + 2, v + 7, v + 6, v + 4, v + 5, v + 6, v + 4, v + 6, v + 7, v + 1, v + 2, v + 6, v + 1, v + 6, v + 5, v + 3, v, v + 4, v + 3, v + 4, v + 7);
        }
      }
      const ge = new THREE.BufferGeometry(); ge.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); ge.setIndex(I); ge.computeVertexNormals();
      const m = new THREE.Mesh(ge, new THREE.MeshStandardMaterial({ color: '#c2b59c', roughness: 1, side: THREE.DoubleSide })); g.add(m);
    };
    for (const w of lm.walls) wallStrip(w, 9, 3.5, false);
    const castleTower = (x, y, r, h, roof = true) => {
      const z = L.h(x, y);
      const t = new THREE.Mesh(new THREE.CylinderGeometry(r, r * 1.08, h + 4, 20), stone); t.position.set(x, z - 4 + (h + 4) / 2, -y); g.add(t);
      const band = new THREE.Mesh(new THREE.CylinderGeometry(r * 1.06, r * 1.06, 1.2, 20), stone2); band.position.set(x, z + h - 0.6, -y); g.add(band);
      if (roof) { const c = new THREE.Mesh(new THREE.ConeGeometry(r * 1.12, r * 1.3, 20), lead); c.position.set(x, z + h + r * 0.65, -y); g.add(c); }
    };
    for (const c of lm.castles) {
      if (/Cami|Mescid|Kilise|Hamam|Palais/i.test(c.name)) { wallStrip(c.ring, 7, 2.5, true); continue; }
      const big = c.area > 5000;
      wallStrip(c.ring, big ? 11 : 9, big ? 5 : 3.5, true);
      if (c.name === 'Rumeli Hisarı') {     // üç büyük kule: kuzey (Saruca Paşa), güney (Halil Paşa), tepe (Zağanos Paşa)
        const r = c.ring, by = (f) => r.reduce((a, p) => f(p) > f(a) ? p : a);
        const n = by(p => p[1]), s = by(p => -p[1]), top = by(p => L.h(p[0], p[1]));
        const cx = r.reduce((a, p) => a + p[0], 0) / r.length, cy = r.reduce((a, p) => a + p[1], 0) / r.length;
        const pull = (p, f) => [p[0] + (cx - p[0]) * f, p[1] + (cy - p[1]) * f];
        castleTower(...pull(n, 0.08), 12, 30); castleTower(...pull(s, 0.08), 11, 28); castleTower(...pull(top, 0.1), 13, 26);
      }
    }
    for (const [x, y, r, h] of lm.towers) {
      if (h > 100) {          // modern kule (ör. Çamlıca)
        const z = L.h(x, y); const sh = new THREE.Mesh(new THREE.CylinderGeometry(6, 14, h, 16), concrete); sh.position.set(x, z + h / 2, -y); g.add(sh);
        const pod = new THREE.Mesh(new THREE.CylinderGeometry(22, 16, 30, 16), concrete); pod.position.set(x, z + h * 0.62, -y); g.add(pod);
        glow(x, y, z + h + 2, '#ff2020', 14);
      } else castleTower(x, y, Math.max(3, r), Math.max(10, h), r < 15);
    }
    // Galata Kulesi
    for (const [nm, x, y, h, ar] of lm.named) if (/Galata/.test(nm)) {
      const z = L.h(x, y), r = Math.sqrt(ar / Math.PI), body = h - 12;
      const t = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.92, r, body, 24), stone); t.position.set(x, z + body / 2, -y); g.add(t);
      const gal = new THREE.Mesh(new THREE.CylinderGeometry(r * 1.05, r * 1.05, 3, 24), stone2); gal.position.set(x, z + body + 1.5, -y); g.add(gal);
      const c = new THREE.Mesh(new THREE.ConeGeometry(r * 1.0, 10, 24), lead); c.position.set(x, z + body + 3 + 5, -y); g.add(c);
      glow(x, y, z + body + 1, '#ffcf86', 30);
    }
    // Kız Kulesi (OSM: Kız Kulesi adası merkezi)
    { const x = -3850, y = -8767;
      const rock = new THREE.Mesh(new THREE.CylinderGeometry(26, 30, 5, 14), new THREE.MeshStandardMaterial({ color: '#6f6a62', roughness: 1 })); rock.position.set(x, -1.5, -y); g.add(rock);
      const quay = new THREE.Mesh(new THREE.CylinderGeometry(24, 24, 1, 14), stone2); quay.position.set(x, 1.4, -y); g.add(quay);
      const main = new THREE.Mesh(new THREE.BoxGeometry(26, 9, 14), white); main.position.set(x - 3, 6.4, -y); g.add(main);
      const roofm = new THREE.Mesh(new THREE.BoxGeometry(27, 1, 15), lead); roofm.position.set(x - 3, 11.3, -y); g.add(roofm);
      const shaft = new THREE.Mesh(new THREE.BoxGeometry(7, 12, 7), white); shaft.position.set(x + 8, 13, -y); g.add(shaft);
      const lant = new THREE.Mesh(new THREE.CylinderGeometry(3.4, 3.6, 5, 8), white); lant.position.set(x + 8, 21.5, -y); g.add(lant);
      const cap = new THREE.Mesh(new THREE.ConeGeometry(3.9, 6, 8), lead); cap.position.set(x + 8, 27, -y); g.add(cap);
      const spire = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, 4, 4), lead); spire.position.set(x + 8, 32, -y); g.add(spire);
      glow(x + 8, y, 21.5, '#ffd9a0', 22); glow(x - 3, y, 6, '#ffd9a0', 30);
      this.kizKulesi = [x, y];
    }
    // deniz fenerleri
    this.beacons = [];
    for (const [x, y, h] of lm.lighthouses) {
      const z = Math.max(0, L.h(x, y)), hh = Math.max(12, h);
      const t = new THREE.Mesh(new THREE.CylinderGeometry(2.2, 3, hh, 14), white); t.position.set(x, z + hh / 2, -y); g.add(t);
      const lamp = new THREE.Mesh(new THREE.CylinderGeometry(1.8, 1.8, 2.5, 10), new THREE.MeshStandardMaterial({ color: '#333', roughness: 0.3, metalness: 0.6 })); lamp.position.set(x, z + hh + 1.2, -y); g.add(lamp);
      this.beacons.push(glow(x, y, z + hh + 1.2, '#fff4c0', 40));
    }
  }

  _quays(pos, cols, rows) {     // kıyı rıhtımı: arazi ağının 0 m eş-yükselti çizgisi boyunca taş duvar (marching squares)
    const P = [], I = [];
    const vx = (k) => [pos[3 * k], -pos[3 * k + 2], pos[3 * k + 1]];
    const cross = (a, b) => { const A = vx(a), B = vx(b), f = A[2] / (A[2] - B[2]); return [A[0] + (B[0] - A[0]) * f, A[1] + (B[1] - A[1]) * f]; };
    for (let r = 0; r < rows - 1; r++) for (let q = 0; q < cols - 1; q++) {
      const a = r * cols + q, b = a + 1, c = a + cols + 1, d = a + cols;
      const ha = pos[3 * a + 1] > 0, hb = pos[3 * b + 1] > 0, hc = pos[3 * c + 1] > 0, hd = pos[3 * d + 1] > 0;
      const pts = [];
      if (ha !== hb) pts.push(cross(a, b)); if (hb !== hc) pts.push(cross(b, c)); if (hc !== hd) pts.push(cross(c, d)); if (hd !== ha) pts.push(cross(d, a));
      for (let k = 0; k + 1 < pts.length; k += 2) {
        const [x1, y1] = pts[k], [x2, y2] = pts[k + 1], v = P.length / 3;
        P.push(x1, -3, -y1, x2, -3, -y2, x2, 2.0, -y2, x1, 2.0, -y1); I.push(v, v + 1, v + 2, v, v + 2, v + 3);
      }
    }
    const ge = new THREE.BufferGeometry(); ge.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); ge.setIndex(I); ge.computeVertexNormals();
    this.quayMat = new THREE.MeshStandardMaterial({ color: '#9a958b', roughness: 0.9, side: THREE.DoubleSide });
    const m = new THREE.Mesh(ge, this.quayMat); m.frustumCulled = false; this.scene.add(m);
  }

  _windowMat() {
    const mk = (lit) => { const c = document.createElement('canvas'); c.width = c.height = 256; const g = c.getContext('2d');
      g.fillStyle = lit ? '#000' : '#ece7dd'; g.fillRect(0, 0, 256, 256); const r2 = rng(lit ? 99 : 5);
      for (let fy = 0; fy < 4; fy++) for (let fx = 0; fx < 4; fx++) {
        const x = fx * 64 + 14, y = fy * 64 + 18;
        if (lit) { const on = r2() < 0.45; g.fillStyle = on ? (r2() < 0.7 ? '#ffcf86' : '#cfe4ff') : '#000'; g.fillRect(x, y, 36, 30); }
        else { const gr = g.createLinearGradient(0, y, 0, y + 30); gr.addColorStop(0, '#6a7f92'); gr.addColorStop(1, '#2b3642'); g.fillStyle = gr; g.fillRect(x, y, 36, 30);
          g.fillStyle = '#d8d2c6'; g.fillRect(x - 3, y + 30, 42, 4); }
      }
      g.fillStyle = lit ? '#000' : '#ece7dd'; g.fillRect(0, 0, 8, 8);    // çatı için düz köşe
      const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; };
    return this.winMat = new THREE.MeshStandardMaterial({ map: mk(false), emissiveMap: mk(true), emissive: '#ffffff', emissiveIntensity: 0, roughness: 0.85, vertexColors: true });
  }

  _palaceMat() {       // saray cephesi: uzun kemerli pencereler, plastırlar, korniş
    const mk = (lit) => { const c = document.createElement('canvas'); c.width = c.height = 256; const g = c.getContext('2d');
      g.fillStyle = lit ? '#000' : '#f4efe3'; g.fillRect(0, 0, 256, 256);
      if (!lit) { g.fillStyle = '#ddd5c4'; for (let k = 0; k < 7; k++) g.fillRect(k * 37 - 2, 0, 5, 256); g.fillRect(0, 0, 256, 10); g.fillRect(0, 124, 256, 8); }
      for (let fy = 0; fy < 2; fy++) for (let fx = 0; fx < 7; fx++) {
        const x = fx * 37 + 10, y = fy * 128 + 30, w = 17, h = 76;
        g.fillStyle = lit ? '#ffd38f' : '#38485a'; g.beginPath(); g.moveTo(x, y + h); g.lineTo(x, y + w / 2); g.arc(x + w / 2, y + w / 2, w / 2, Math.PI, 0); g.lineTo(x + w, y + h); g.closePath(); g.fill();
      }
      g.fillStyle = lit ? '#000' : '#f4efe3'; g.fillRect(0, 0, 8, 8);
      const t = new THREE.CanvasTexture(c); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; };
    return this.palMat = new THREE.MeshStandardMaterial({ map: mk(false), emissiveMap: mk(true), emissive: '#ffffff', emissiveIntensity: 0, roughness: 0.6, vertexColors: true });
  }

  async _buildings(base) {
    const L = this.land, R = rng(21);
    let meta, buf;
    try { meta = await (await fetch(base + 'buildings.json')).json(); buf = await (await fetch(base + 'buildings.bin')).arrayBuffer(); } catch (e) { return; }
    const N = meta.count, nv = new Uint8Array(buf, 0, N), tp = new Uint8Array(buf, N, N), hh = new Uint16Array(buf, 2 * N, N),
          xy = new Int16Array(buf, 4 * N, meta.coords * 2), sc = meta.scale;
    const mat = this._windowMat(), pmat = this._palaceMat();
    const CH = 3000, chunks = new Map();
    const tagged = (this.lm && this.lm.minarets) || [];
    const kk = this.kizKulesi || [-3850, -8767];
    const pal = ['#f1ece2', '#e8dcc6', '#d9cbb3', '#efe6d6', '#c9b9a3', '#e7d3c6', '#d8d2cb', '#bfb6ab', '#f0e0c8', '#d6b49a', '#c4ccd0', '#e9e1cf'].map(c => new THREE.Color(c));
    const stone = new THREE.Color('#e6dfd0'), ind = new THREE.Color('#a9aeb2'), col = new THREE.Color();
    const domes = [], minarets = [], drums = [];
    let off = 0;
    const P = [], ring = [];
    for (let b = 0; b < N; b++) {
      const n = nv[b]; ring.length = 0;
      let cx = 0, cy = 0, hmin = 1e9, hmax = -1e9;
      for (let k = 0; k < n; k++) { const x = xy[2 * (off + k)] * sc, y = xy[2 * (off + k) + 1] * sc; ring.push([x, y]); cx += x; cy += y; }
      off += n; cx /= n; cy /= n;
      for (const [x, y] of ring) { const h = L.h(x, y); hmin = Math.min(hmin, h); hmax = Math.max(hmax, h); }
      if (hmax < 0.5) continue;                          // su üstünde (iskele vb.)
      if (Math.hypot(cx - kk[0], cy - kk[1]) < 55) continue;   // Kız Kulesi özel model
      const t = tp[b], bh = hh[b] / 10, base = hmin - 1.5;
      let area = 0; for (let k = 0; k < n; k++) { const [x1, y1] = ring[k], [x2, y2] = ring[(k + 1) % n]; area += x1 * y2 - x2 * y1; }
      const ccw = area > 0; area = Math.abs(area) / 2;
      const domeR = Math.min(16, Math.max(3, 0.19 * Math.sqrt(area))), bigM = t === 3 && area > 2500;
      const top = hmax + (t === 3 ? Math.max(bh * (bigM ? 0.8 : 0.7), bigM ? 1.5 * domeR : 0.9 * domeR) : bh);
      // renk
      if (t === 3 || t === 5) col.copy(stone); else if (t === 10) col.set('#f5f0e4'); else if (t === 4) col.copy(ind); else col.copy(pal[Math.floor(R() * pal.length)]);
      let roof = col.clone();
      if (L.satAt) { const [r, g, bb] = L.satAt(cx, cy); roof.setRGB(Math.min(1, r / 255 * 1.6), Math.min(1, g / 255 * 1.5), Math.min(1, bb / 255 * 1.5), THREE.SRGBColorSpace); }
      if (t === 3 || t === 10) roof.set('#9aa3ab');
      const key = (t === 10 ? 'p' : 'b') + Math.floor(cx / CH) + ',' + Math.floor(cy / CH);
      let C = chunks.get(key); if (!C) { C = { p: [], uv: [], c: [], i: [], mat: t === 10 ? pmat : mat }; chunks.set(key, C); }
      // duvarlar
      let per = 0;
      for (let k = 0; k < n; k++) {
        const [x1, y1] = ring[k], [x2, y2] = ring[(k + 1) % n], len = Math.hypot(x2 - x1, y2 - y1);
        const v0 = C.p.length / 3;
        C.p.push(x1, base, -y1, x2, base, -y2, x2, top, -y2, x1, top, -y1);
        const u0 = per / 28, u1 = (per + len) / 28, vt = (top - base) / 12.8; per += len;
        C.uv.push(u0, 0, u1, 0, u1, vt, u0, vt);
        for (let q = 0; q < 4; q++) C.c.push(col.r, col.g, col.b);
        if (ccw) C.i.push(v0, v0 + 1, v0 + 2, v0, v0 + 2, v0 + 3); else C.i.push(v0, v0 + 2, v0 + 1, v0, v0 + 3, v0 + 2);
      }
      // çatı
      const contour = ring.map(([x, y]) => new THREE.Vector2(x, y));
      const tris = THREE.ShapeUtils.triangulateShape(contour, []);
      const r0 = C.p.length / 3;
      for (const [x, y] of ring) { C.p.push(x, top, -y); C.uv.push(0.01, 0.99); C.c.push(roof.r, roof.g, roof.b); }
      for (const [a, b2, c] of tris) { if (ccw) C.i.push(r0 + a, r0 + b2, r0 + c); else C.i.push(r0 + a, r0 + c, r0 + b2); }
      // cami: kubbe + minare
      if (t === 3 && area > 60) {
        const rad = domeR;
        if (bigM) {       // kasnak + ana kubbe + yarım kubbeler + köşe kubbeleri
          drums.push([cx, cy, top, rad, rad * 0.35]);
          domes.push([cx, cy, top + rad * 0.35, rad]);
          for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) domes.push([cx + dx * rad * 1.05, cy + dy * rad * 1.05, top, rad * 0.62]);
          for (const [dx, dy] of [[1, 1], [-1, 1], [1, -1], [-1, -1]]) domes.push([cx + dx * rad * 1.15, cy + dy * rad * 1.15, top, rad * 0.32]);
        } else domes.push([cx, cy, top, rad]);
        const lim = Math.sqrt(area) * 0.8 + 25;
        const real = tagged.filter(([x, y]) => Math.hypot(x - cx, y - cy) < lim);
        if (real.length) { for (const [x, y, h, r] of real) minarets.push([x, y, L.h(x, y), h || 40, r || 1.6]); continue; }
        const nm = area > 2500 ? 4 : area > 700 ? 2 : 1;
        // köşelerden birbirine uzak olanlar
        const cand = ring.slice().sort((p, q) => Math.hypot(q[0] - cx, q[1] - cy) - Math.hypot(p[0] - cx, p[1] - cy));
        const picked = [];
        for (const pnt of cand) { if (picked.every(q => Math.hypot(q[0] - pnt[0], q[1] - pnt[1]) > Math.sqrt(area) * 0.6)) picked.push(pnt); if (picked.length >= nm) break; }
        for (const [x, y] of picked) minarets.push([x + (cx - x) * 0.06, y + (cy - y) * 0.06, hmin, Math.min(72, Math.max(22, (top - hmax) * 2.2 + rad)), area > 2500 ? 2.4 : 1.6]);
      }
    }
    let tri = 0;
    for (const C of chunks.values()) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(C.p, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(C.uv, 2));
      g.setAttribute('color', new THREE.Float32BufferAttribute(C.c, 3)); g.setIndex(C.i); g.computeVertexNormals(); g.computeBoundingSphere();
      tri += C.i.length / 3;
      this.scene.add(new THREE.Mesh(g, C.mat));
    }
    // kubbeler
    const lead = new THREE.MeshStandardMaterial({ color: '#8f99a3', roughness: 0.45, metalness: 0.55 });
    const dg = new THREE.SphereGeometry(1, 24, 12, 0, Math.PI * 2, 0, Math.PI / 2);
    const di = new THREE.InstancedMesh(dg, lead, domes.length), M = new THREE.Matrix4(), Q = new THREE.Quaternion(), V = new THREE.Vector3(), S3 = new THREE.Vector3();
    domes.forEach(([x, y, z, r], k) => { M.compose(V.set(x, z - r * 0.15, -y), Q.identity(), S3.set(r, r * 0.95, r)); di.setMatrixAt(k, M); });
    di.frustumCulled = false; this.scene.add(di);
    const drg = new THREE.CylinderGeometry(1, 1, 1, 24); drg.translate(0, 0.5, 0);
    const dri = new THREE.InstancedMesh(drg, new THREE.MeshStandardMaterial({ color: '#e3dccd', roughness: 0.8 }), drums.length);
    drums.forEach(([x, y, z, r, h], k) => { M.compose(V.set(x, z - 0.5, -y), Q.identity(), S3.set(r * 1.02, h + 0.5, r * 1.02)); dri.setMatrixAt(k, M); });
    dri.frustumCulled = false; this.scene.add(dri);
    // minareler: gövde + şerefe + külah
    const shaft = new THREE.CylinderGeometry(1, 1, 1, 10); shaft.translate(0, 0.5, 0);
    const cone = new THREE.ConeGeometry(1, 1, 10); cone.translate(0, 0.5, 0);
    const ring2 = new THREE.CylinderGeometry(1, 1, 1, 10); ring2.translate(0, 0.5, 0);
    const smat = new THREE.MeshStandardMaterial({ color: '#ece6d8', roughness: 0.7 });
    this.floodMats = (this.floodMats || []).concat([smat, lead]);
    const mi = [new THREE.InstancedMesh(shaft, smat, minarets.length), new THREE.InstancedMesh(ring2, smat, minarets.length), new THREE.InstancedMesh(cone, lead, minarets.length)];
    minarets.forEach(([x, y, z, h, r], k) => {
      const body = h * 0.8;
      M.compose(V.set(x, z - 1, -y), Q.identity(), S3.set(r, body, r)); mi[0].setMatrixAt(k, M);
      M.compose(V.set(x, z + body * 0.82, -y), Q.identity(), S3.set(r * 1.6, 1.1, r * 1.6)); mi[1].setMatrixAt(k, M);
      M.compose(V.set(x, z - 1 + body, -y), Q.identity(), S3.set(r * 1.05, h * 0.2, r * 1.05)); mi[2].setMatrixAt(k, M); });
    for (const m of mi) { m.frustumCulled = false; this.scene.add(m); }
    this.cityStats = { buildings: N, triangles: tri, domes: domes.length, minarets: minarets.length };
  }

  _trees() {
    const L = this.land, m = L.meta, R = rng(9);
    if (!L.satAt) return;
    const pts = [];
    let tries = 0;
    while (pts.length < 90000 && tries < 3e6) {
      tries++;
      const x = m.x0 + R() * (m.x1 - m.x0), y = m.y0 + R() * (m.y1 - m.y0), id = L.idx(x, y);
      if (L.H[id] < 2 || L.Dst[id] > 3000 || L.Dst[id] < 15) continue;
      const [r, g, b] = L.satAt(x, y);
      if (!(g > r * 1.06 && g > b * 1.02 && r + g + b < 330)) continue;     // yeşil alan (orman, park, koru)
      pts.push([x, y, L.h(x, y)]);
    }
    const tg = new THREE.IcosahedronGeometry(1, 1); tg.translate(0, 0.9, 0);
    const tm = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 1, flatShading: true });
    const ti = new THREE.InstancedMesh(tg, tm, pts.length), M = new THREE.Matrix4(), Q = new THREE.Quaternion(), V = new THREE.Vector3(), S3 = new THREE.Vector3(), Y = new THREE.Vector3(0, 1, 0);
    const tc = ['#2f4a25', '#3b5a2b', '#4a6a34', '#2a3f22', '#56743a'].map(c => new THREE.Color(c));
    pts.forEach(([x, y, h], k) => { const s = 3.5 + R() * 4.5; Q.setFromAxisAngle(Y, R() * 6); M.compose(V.set(x, h - 1.5, -y), Q, S3.set(s, s * (1.1 + R() * 0.9), s));
      ti.setMatrixAt(k, M); ti.setColorAt(k, tc[Math.floor(R() * tc.length)]); });
    ti.frustumCulled = false; this.scene.add(ti); this.treeMat = tm;
  }

  _landCanvas() {      // 2D harita için kara görüntüsü
    const L = this.land, c = document.createElement('canvas'); c.width = L.nx; c.height = L.ny;
    const g = c.getContext('2d'), im = g.createImageData(L.nx, L.ny);
    for (let k = 0; k < L.nx * L.ny; k++) { const land = L.H[k] > 0;
      im.data[4 * k] = land ? 44 : 0; im.data[4 * k + 1] = land ? 50 : 0; im.data[4 * k + 2] = land ? 58 : 0; im.data[4 * k + 3] = land ? 255 : 0; }
    g.putImageData(im, 0, 0); return c;
  }

  // ---------- asma köprü ----------
  addBridge(b, toX, toY) {
    const grp = new THREE.Group(), bx = toX(b.lon), by = toY(b.lat), h = b.height, span = b.span;
    const ang = (b.heading + 90) * D2R, ux = Math.sin(ang), uy = Math.cos(ang), px = uy, py = -ux;   // u: köprü ekseni, p: boğaz ekseni
    const yavuz = /Yavuz/i.test(b.name || ''), top = yavuz ? 322 : h + 0.1 * span, deckW = yavuz ? 58 : 33;
    const white = new THREE.MeshStandardMaterial({ color: '#e4e6e8', roughness: 0.6, metalness: 0.2 });
    const steel = new THREE.MeshStandardMaterial({ color: '#b9bec5', roughness: 0.4, metalness: 0.6 });
    const at = (u, p, z) => W(bx + ux * u + px * p, by + uy * u + py * p, z);
    const gh = (u) => this.land ? Math.max(0, this.land.h(bx + ux * u, by + uy * u)) : 0;
    // kuleler (iki bacak + kirişler); Yavuz Sultan Selim: A biçimli kule + eğik askı kabloları
    if (yavuz) for (const s of [-1, 1]) {
      const u = s * span / 2, base = Math.min(gh(u), 40) - 5;
      for (const p of [-deckW / 2 - 10, deckW / 2 + 10]) grp.add(this._cyl(at(u, p, base), at(u, p * 0.12, top), 5.5, white));
      const tb = new THREE.Mesh(new THREE.BoxGeometry(deckW + 22, 7, 10), white); tb.position.copy(at(u, 0, h - 5)); tb.rotation.y = -ang; grp.add(tb);
      const sp = [];
      for (let i = 0; i < 24; i++) {
        const zt = top - 20 - i * 6, du = 40 + i * (span * 0.32 / 24);
        for (const dir of [-1, 1]) for (const p of [-deckW / 2, deckW / 2]) { sp.push(at(u, p * 0.12, zt)); sp.push(at(u + dir * du, p, h + 1)); }
      }
      grp.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(sp), new THREE.LineBasicMaterial({ color: '#e8ecf0' })));
    }
    if (!yavuz) for (const s of [-1, 1]) {
      const u = s * span / 2, base = Math.min(gh(u), 30) - 5;
      for (const p of [-deckW / 2 - 2, deckW / 2 + 2]) {
        const leg = new THREE.Mesh(new THREE.BoxGeometry(7, top - base, 9), white);
        leg.position.copy(at(u, p, (top + base) / 2)); leg.rotation.y = -ang; grp.add(leg);
      }
      for (const z of [h - 6, (h + top) / 2, top - 3]) {
        const bm = new THREE.Mesh(new THREE.BoxGeometry(deckW + 6, 5, 6), white);
        bm.position.copy(at(u, 0, z)); bm.rotation.y = -ang; grp.add(bm);
      }
    }
    // tabliye (karaya kadar uzanır)
    const ext = span / 2 + 700;
    const deck = new THREE.Mesh(new THREE.BoxGeometry(2 * ext, 4.5, deckW), steel);
    deck.position.copy(at(0, 0, h)); deck.rotation.y = -ang + Math.PI / 2; grp.add(deck);
    const under = new THREE.Mesh(new THREE.BoxGeometry(2 * ext, 1, deckW - 6), new THREE.MeshStandardMaterial({ color: '#5d6268' }));
    under.position.copy(at(0, 0, h - 2.6)); under.rotation.y = -ang + Math.PI / 2; grp.add(under);
    // ana kablolar + askılar
    const led = new THREE.Group(); led.visible = false;
    const ledMat = new THREE.MeshBasicMaterial({ color: '#66ccff' }); this.bridgeLed = this.bridgeLed || []; this.bridgeLed.push(ledMat);
    const cableZ = (u) => { const k = u / (span / 2); if (Math.abs(k) <= 1) return h + 4 + (top - h - 4) * k * k;
      const e = (Math.abs(k) - 1) * span / 2; return Math.max(gh(u) + 2, top - e * 0.45); };
    for (const p of [-deckW / 2, deckW / 2]) {
      const pts = []; for (let u = -ext; u <= ext; u += 20) pts.push(at(u, p, cableZ(u)));
      const curve = new THREE.CatmullRomCurve3(pts);
      grp.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 240, 0.8, 6), steel));
      led.add(new THREE.Mesh(new THREE.TubeGeometry(curve, 240, 1.4, 6), ledMat));
      const hp = [];
      for (let u = -span / 2 + 20; u < span / 2; u += 20) { hp.push(at(u, p, cableZ(u))); hp.push(at(u, p, h + 2)); }
      grp.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(hp), new THREE.LineBasicMaterial({ color: '#c9ced6' })));
    }
    // tabliye lambaları
    const lp = []; for (let u = -ext; u <= ext; u += 30) for (const p of [-deckW / 2, deckW / 2]) lp.push(at(u, p, h + 3));
    led.add(new THREE.Points(new THREE.BufferGeometry().setFromPoints(lp), new THREE.PointsMaterial({ color: '#ffd28a', size: 6, map: this.glowTex, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending })));
    grp.add(led); grp.userData.led = led;
    this.scene.add(grp); this.bridges.push(grp); return grp;
  }

  // ---------- gemi modelleri ----------
  makeShip(L, B, type, kind = 'ship') {
    const R = rng(Math.round(L * 131 + B * 17 + (type || 0)));
    const g = new THREE.Group(), d = shipDims(L, B, kind);
    const cat = kind === 'own' ? 'tanker' : kind === 'ghost' ? 'tanker' : shipCat(type, L);
    const hullCol = { tanker: ['#2b2f36', '#7a1f1a', '#3d2622'][Math.floor(R() * 3)], cargo: ['#1f3a5f', '#2d2d2d', '#5b1e1e', '#24453a'][Math.floor(R() * 4)],
      passenger: '#f4f4f2', small: ['#f2f2f0', '#d84a2b', '#e0e0d8'][Math.floor(R() * 3)], other: '#3a4048' }[cat];
    const std = (c, o = {}) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.7, metalness: 0.1, ...o });
    const hl = L / 2, hb = B / 2, bow = Math.min(B * 1.3, L * 0.22);
    const sh = new THREE.Shape();
    sh.moveTo(-hb * 0.8, -hl); sh.quadraticCurveTo(-hb, -hl, -hb, -hl + B * 0.25); sh.lineTo(-hb, hl - bow);
    sh.quadraticCurveTo(-hb * 0.95, hl - bow * 0.15, 0, hl); sh.quadraticCurveTo(hb * 0.95, hl - bow * 0.15, hb, hl - bow);
    sh.lineTo(hb, -hl + B * 0.25); sh.quadraticCurveTo(hb, -hl, hb * 0.8, -hl); sh.closePath();
    const ext = (depth) => { const ge = new THREE.ExtrudeGeometry(sh, { depth, bevelEnabled: false, curveSegments: 10 }); ge.rotateX(-Math.PI / 2); return ge; };
    // su hattı kırmızı şerit + borda
    const boot = new THREE.Mesh(ext(d.fb * 0.18 + 1.5), std(cat === 'small' ? '#7a2018' : '#8c2a22')); boot.position.y = -1.5; g.add(boot);
    const hull = new THREE.Mesh(ext(d.fb * 0.82), std(hullCol)); hull.position.y = d.fb * 0.18; g.add(hull);
    const deck = new THREE.Mesh(new THREE.ShapeGeometry(sh, 10).rotateX(-Math.PI / 2),
      std(cat === 'tanker' ? (kind === 'own' ? '#7a2a22' : '#5a6b4c') : cat === 'passenger' ? '#c9c4b8' : '#6b6f74', { roughness: 0.9 }));
    deck.position.y = d.fb + 0.05; g.add(deck);
    // korkuluk hissi: güverte kenarı ince açık şerit
    if (cat !== 'small') { const rl = new THREE.LineSegments(new THREE.EdgesGeometry(ext(1.0), 30), new THREE.LineBasicMaterial({ color: '#cfcfcf' })); rl.position.y = d.fb; g.add(rl); }
    const sup = new THREE.Group(); g.add(sup); sup.userData.sup = true;
    const white = std('#eef0f2', { roughness: 0.5 }), glass = std('#1a232c', { roughness: 0.15, metalness: 0.5 });
    if (cat === 'small') {
      const cab = new THREE.Mesh(new THREE.BoxGeometry(B * 0.6, d.hs, L * 0.3), white); cab.position.set(0, d.fb + d.hs / 2, -L * 0.05); sup.add(cab);
      const win = new THREE.Mesh(new THREE.BoxGeometry(B * 0.62, d.hs * 0.3, L * 0.31), glass); win.position.set(0, d.fb + d.hs * 0.72, -L * 0.05); sup.add(win);
    } else if (cat === 'passenger') {
      const nDeck = L > 60 ? 3 : 2;
      for (let k = 0; k < nDeck; k++) { const lw = L * (0.82 - k * 0.12), z = -L * 0.02;
        const blk = new THREE.Mesh(new THREE.BoxGeometry(B * (0.96 - k * 0.08), 2.6, lw), white); blk.position.set(0, d.fb + 1.3 + k * 2.8, z); sup.add(blk);
        const wb = new THREE.Mesh(new THREE.BoxGeometry(B * (0.97 - k * 0.08), 1.0, lw * 0.96), glass); wb.position.set(0, d.fb + 1.6 + k * 2.8, z); sup.add(wb); }
      const fun = new THREE.Mesh(new THREE.CylinderGeometry(B * 0.09, B * 0.11, 3, 10), std('#c8352b')); fun.position.set(0, d.fb + nDeck * 2.8 + 1.5, -L * 0.15); sup.add(fun);
    } else {
      // kıç üstyapı
      const sz = d.supZ;
      const block = new THREE.Mesh(new THREE.BoxGeometry(d.ws, d.hs, d.ls), white); block.position.set(0, d.fb + d.hs / 2, sz); sup.add(block);
      const nLev = Math.max(2, Math.round(d.hs / 2.9));
      for (let k = 1; k <= nLev; k++) { const wb = new THREE.Mesh(new THREE.BoxGeometry(d.ws + 0.1, 0.9, d.ls + 0.1), glass);
        wb.position.set(0, d.fb + k * d.hs / nLev - 1.2, sz); sup.add(wb); }
      const wing = new THREE.Mesh(new THREE.BoxGeometry(B * 1.02, 2.6, d.ls * 0.5), white); wing.position.set(0, d.fb + d.hs + 1.3, sz - d.ls * 0.25); sup.add(wing);
      const bw = new THREE.Mesh(new THREE.BoxGeometry(B * 0.6, 1.3, d.ls * 0.52), glass); bw.position.set(0, d.fb + d.hs + 1.6, sz - d.ls * 0.25); sup.add(bw);
      const fun = new THREE.Mesh(new THREE.BoxGeometry(d.ws * 0.28, d.hs * 0.55, d.ls * 0.4), std(['#222', '#c8352b', '#1d4f8f', '#e2a13a'][Math.floor(R() * 4)]));
      fun.position.set(0, d.fb + d.hs + d.hs * 0.3, sz + d.ls * 0.25); sup.add(fun);
      const band = new THREE.Mesh(new THREE.BoxGeometry(d.ws * 0.29, d.hs * 0.08, d.ls * 0.41), std('#f2f2f2')); band.position.set(0, d.fb + d.hs + d.hs * 0.42, sz + d.ls * 0.25); sup.add(band);
      const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.3, 0.4, d.hs * 0.9, 6), std('#ddd')); mast.position.set(0, d.fb + d.hs + 2.6 + d.hs * 0.45, sz + d.ls * 0.1); sup.add(mast);
      const fm = new THREE.Mesh(new THREE.CylinderGeometry(0.3, 0.4, d.hs * 0.8, 6), std('#ddd')); fm.position.set(0, d.fb + d.hs * 0.4, -(hl - bow * 0.6)); g.add(fm);
      if (cat === 'tanker') {      // boru hattı + manifold + yürüme yolu
        const pipe = std('#c9b46a', { metalness: 0.4 }), cl = (sz - d.ls / 2) + (hl - bow);
        for (const off of [-1.4, 0, 1.4]) { const p = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.35, Math.abs(cl), 6), pipe);
          p.rotation.x = Math.PI / 2; p.position.set(off, d.fb + 0.9, (sz - d.ls / 2 - (hl - bow)) / 2); g.add(p); }
        const man = new THREE.Mesh(new THREE.BoxGeometry(B * 0.7, 1.8, 3), std('#9aa0a6')); man.position.set(0, d.fb + 0.9, -L * 0.02); g.add(man);
        for (let z = sz - d.ls / 2 - 10; z > -hl + bow; z -= Math.max(L / 9, 12)) {   // tank kapakları
          const hc = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 0.9, 0.6, 8), std('#b8b1a1')); hc.position.set(B * 0.22, d.fb + 0.3, z); g.add(hc); }
      } else if (cat === 'cargo' && L > 120) {   // konteyner yığınları
        const cc = ['#b23a2e', '#2f6db0', '#e0a43a', '#2f8a5a', '#d8d8d8', '#8a3fa0', '#c75b1c', '#335'].map(c => std(c));
        const start = sz - d.ls / 2 - 3, end = -hl + bow, bay = 13.5;
        for (let z = start; z - bay > end; z -= bay) {
          const rows = Math.floor(B / 2.5), tiers = 2 + Math.floor(R() * 4);
          for (let t = 0; t < tiers; t++) {
            const cbox = new THREE.Mesh(new THREE.BoxGeometry(rows * 2.45, 2.55, 12.2), cc[Math.floor(R() * cc.length)]);
            cbox.position.set(0, d.fb + 1.3 + t * 2.6, z - bay / 2); g.add(cbox);
          }
        }
      } else if (cat === 'cargo' || cat === 'other') {   // ambar kapakları + vinç
        for (let z = d.supZ - d.ls / 2 - 6; z - 14 > -hl + bow; z -= 18) {
          const hc = new THREE.Mesh(new THREE.BoxGeometry(B * 0.7, 1.4, 12), std('#4a5560')); hc.position.set(0, d.fb + 0.7, z - 7); g.add(hc); }
      }
    }
    // seyir fenerleri (gece)
    const lights = new THREE.Group(); lights.visible = false;
    const lamp = (col, x, y, z, s = 10) => { const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: this.glowTex, color: col, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
      sp.position.set(x, y, z); sp.scale.set(s, s, 1); lights.add(sp); };
    const topY = d.fb + d.hs + (cat === 'small' ? 1 : 3 + d.hs * 0.9);
    lamp('#fff6e0', 0, topY, d.supZ + d.ls * 0.1, cat === 'small' ? 6 : 14);
    lamp('#ff3030', -hb - 0.5, d.fb + d.hs + 1.5, d.supZ - d.ls * 0.3, 9); lamp('#30ff60', hb + 0.5, d.fb + d.hs + 1.5, d.supZ - d.ls * 0.3, 9);
    lamp('#fff6e0', 0, d.fb + 2, hl - 1, 7);
    if (cat !== 'small') lamp('#fff6e0', 0, d.fb + d.hs * 0.8, -hl + bow * 0.6, 12);
    g.add(lights);
    // three: model -z ileri olmalı -> şekil +y (pruva) -> rotateX sonrası -z. Doğru.
    g.userData = { L, B, fb: d.fb, dims: d, lights, sup, cat };
    if (this.night > 0.2) lights.visible = true;
    this.ships.push(g);
    return g;
  }

  // ---------- iz köpüğü ----------
  makeWake() {
    if (!this.wakeMat) this.wakeMat = new THREE.ShaderMaterial({
      uniforms: { time: { value: 0 }, dim: { value: 1 } }, transparent: true, depthWrite: false,
      vertexShader: `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
      fragmentShader: `uniform float time, dim; varying vec2 vUv;
        float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7)))*43758.5453); }
        float vn(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f); return mix(mix(hash(i),hash(i+vec2(1,0)),f.x), mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x), f.y); }
        void main(){ float a = 1. - vUv.y;  // 0 kıç, 1 uzak
          float x = (vUv.x - 0.5) * 2. / (0.3 + 0.7*a);
          if (abs(x) > 1.15) discard;
          float center = exp(-x*x*6.) * (1.-a);                    // pervane köpüğü
          float edge = exp(-pow((abs(x) - 0.8)*7., 2.)) * (1.-a)*0.8; // kelvin kolları
          float n = vn(vec2(vUv.x*14., vUv.y*40. - time*0.6)) * 0.6 + vn(vec2(vUv.x*40., vUv.y*120. - time*1.5))*0.4;
          float al = clamp((center*1.2 + edge) * (0.45 + 0.8*n) * smoothstep(0., 0.04, a), 0., 0.85);
          gl_FragColor = vec4(vec3(0.93,0.97,1.)*dim, al*dim); }`,
    });
    const g = new THREE.PlaneGeometry(1, 1); g.rotateX(-Math.PI / 2); g.translate(0, 0, 0.5);   // kıçtan geriye (+z)
    const m = new THREE.Mesh(g, this.wakeMat); m.renderOrder = 2; m.frustumCulled = false; return m;
  }
  placeWake(wk, x, y, hdg, L, B, sog) {
    if (!(sog > 1)) { wk.visible = false; return; }
    wk.visible = true; const len = L * (0.6 + sog / 5);
    wk.position.copy(W(x - Math.sin(hdg * D2R) * L * 0.48, y - Math.cos(hdg * D2R) * L * 0.48, 0.15));
    wk.rotation.y = -hdg * D2R; wk.scale.set(B * (1.3 + sog / 8), 1, len);
  }

  update(dt, camera) {
    this.time += dt;
    this.waterU.time.value = this.time; if (this.wakeMat) { this.wakeMat.uniforms.time.value = this.time; this.wakeMat.uniforms.dim.value = 1 - 0.75 * this.night; }
    this.skyMesh.position.copy(camera.position);
    this.water.position.set(Math.round(camera.position.x / 100) * 100, 0, Math.round(camera.position.z / 100) * 100);
    this.sun.position.copy(camera.position).addScaledVector(this.sunDir, 5000); this.sun.target.position.copy(camera.position);
    if (this.beacons && this.night > 0.2) this.beacons.forEach((b, i) => { const ph = (this.time * 0.5 + i * 0.3) % 1; b.material.opacity = ph < 0.12 ? 1 : 0.08; });
    if (this.bridgeLed && this.night > 0.2) { const hue = (this.time * 0.03) % 1; this.bridgeLed.forEach((m, i) => m.color.setHSL((hue + i * 0.33) % 1, 0.8, 0.55)); }
  }
}

export function shipCat(t, L) {
  if (L < 45) return 'small';
  if (t >= 80 && t <= 89) return 'tanker'; if (t >= 70 && t <= 79) return 'cargo'; if (t >= 60 && t <= 69) return 'passenger';
  return L < 70 ? 'small' : 'other';
}
// köprüüstü göz konumu için de kullanılır
export function shipDims(L, B, kind = 'ship') {
  const small = kind === 'small' || L < 45;
  const fb = small ? Math.max(1.5, 0.08 * L) : Math.min(Math.max(0.065 * L, 4), 16);
  const hs = small ? Math.max(1.8, 0.07 * L) : Math.max(0.08 * L, 8);
  const ls = Math.max(0.1 * L, 6), ws = B * 0.9;
  const supZ = L / 2 - 0.1 * L - ls / 2;     // three yerelinde +z = kıç
  return { fb, hs, ls, ws, supZ, eye: fb + hs + 2.6 + 1.7, bridgeFrontZ: supZ - ls / 2 };
}

function glowTexture() {
  const c = document.createElement('canvas'); c.width = c.height = 64; const g = c.getContext('2d');
  const gr = g.createRadialGradient(32, 32, 0, 32, 32, 32); gr.addColorStop(0, 'rgba(255,255,255,1)'); gr.addColorStop(0.2, 'rgba(255,255,255,.8)');
  gr.addColorStop(0.5, 'rgba(255,255,255,.15)'); gr.addColorStop(1, 'rgba(255,255,255,0)'); g.fillStyle = gr; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
