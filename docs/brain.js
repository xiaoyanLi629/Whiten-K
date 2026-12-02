// Three.js cortical viewer: both hemispheres of fsaverage6 (inflated), coloured per Schaefer-1000 parcel.
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

export const GAIN = ['#053061', '#2166ac', '#4393c3', '#a6d3e8', '#f2f2f0', '#fdc29b', '#e8704d', '#b2182b', '#67001f'];
export const ACC = ['#1b1034', '#3b0f70', '#8c2981', '#de4968', '#fe9f6d', '#fcfdbf'];
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
export function colormap(stops) {
  const S = stops.map(hex);
  return (t) => {
    t = Math.min(1, Math.max(0, t));
    const x = t * (S.length - 1), i = Math.min(S.length - 2, Math.floor(x)), f = x - i;
    return [0, 1, 2].map((c) => S[i][c] * (1 - f) + S[i + 1][c] * f);
  };
}
export function drawLegend(canvas, cm) {
  const c = canvas.getContext('2d'), w = canvas.width = 360, h = canvas.height = 24;
  for (let x = 0; x < w; x++) { const [r, g, b] = cm(x / (w - 1)); c.fillStyle = `rgb(${r * 255 | 0},${g * 255 | 0},${b * 255 | 0})`; c.fillRect(x, 0, 1, h); }
}

export async function loadMesh(base) {
  const meta = await (await fetch(base + 'mesh.json')).json();
  const buf = await (await fetch(base + 'mesh.bin')).arrayBuffer();
  return meta.hemispheres.map((h) => ({
    hemi: h.hemi, n: h.vertices,
    pos: new Int16Array(buf, h.positions[0], h.vertices * 3),
    parcel: new Uint16Array(buf, h.parcel[0], h.vertices),
    sulc: new Uint8Array(buf, h.sulc[0], h.vertices),
    edge: new Uint8Array(buf, h.netedge[0], h.vertices),
    faces: new Uint16Array(buf, h.faces[0], h.faces[1] / 2),
    scale: meta.scale, centre: meta.centre,
  }));
}

export class BrainView {
  constructor(el, hemis, { onHover = null, onPick = null, autoRotate = false } = {}) {
    this.el = el; this.hemis = hemis; this.onHover = onHover; this.onPick = onPick;
    this.vals = new Float32Array(1000); this.cm = colormap(GAIN); this.vmin = -1; this.vmax = 1; this.outline = true;
    this.netOf = null; this.netFilter = null; this.sel = -1;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    el.prepend(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(28, 1, 10, 3000);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(-460, 0, 0);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true; this.controls.dampingFactor = 0.12; this.controls.enablePan = false;
    this.controls.minDistance = 160; this.controls.maxDistance = 700;
    this.controls.autoRotate = autoRotate; this.controls.autoRotateSpeed = 1.6;
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.78));
    this.head = new THREE.DirectionalLight(0xffffff, 0.85);
    this.scene.add(this.head); this.scene.add(this.head.target);
    this.group = new THREE.Group(); this.scene.add(this.group);
    this.meshes = hemis.map((h, i) => {
      const g = new THREE.BufferGeometry();
      const p = new Float32Array(h.n * 3);
      for (let v = 0; v < h.n * 3; v++) p[v] = h.pos[v] * h.scale + h.centre[v % 3];
      g.setAttribute('position', new THREE.BufferAttribute(p, 3));
      g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(h.n * 3), 3));
      g.setIndex(new THREE.BufferAttribute(h.faces, 1));
      g.computeVertexNormals(); g.computeBoundingBox();
      const m = new THREE.Mesh(g, new THREE.MeshLambertMaterial({ vertexColors: true }));
      m.userData.hemi = i; this.group.add(m); return m;
    });
    const l = this.meshes[0].geometry.boundingBox, r = this.meshes[1].geometry.boundingBox;
    this.edgeL = l.max.x; this.edgeR = r.min.x; this.mid = (this.edgeL + this.edgeR) / 2;
    this.group.position.x = -this.mid;                       // brain centred on the midline
    this.setApart(false);
    this.ray = new THREE.Raycaster(); this.mouse = new THREE.Vector2();
    this.renderer.domElement.addEventListener('pointermove', (e) => this.pick(e));
    this.renderer.domElement.addEventListener('pointerleave', () => this.onHover && this.onHover(null));
    let down = null;                                         // a click is a press and release that did not drag
    this.renderer.domElement.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
    this.renderer.domElement.addEventListener('pointerup', (e) => {
      if (!down || !this.onPick) return;
      const moved = Math.abs(e.clientX - down[0]) + Math.abs(e.clientY - down[1]); down = null;
      if (moved < 6) this.onPick(this.parcelAt(e));
    });
    this.visible = true;
    new IntersectionObserver((en) => { this.visible = en[0].isIntersecting; }).observe(el);
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize(); this.recolor(); this.loop();
  }
  setApart(on) {
    const gap = on ? 78 : 6;                                 // distance between the two medial walls
    this.meshes[0].position.x = -gap / 2 - this.edgeL + this.mid * 0 + (0);
    this.meshes[1].position.x = gap / 2 - this.edgeR;
    this.group.position.x = 0;
  }
  setValues(vals, cm, vmin, vmax) { this.vals = vals; this.cm = cm; this.vmin = vmin; this.vmax = vmax; this.recolor(); }
  setOutline(on) { this.outline = on; this.recolor(); }
  setNets(netOf) { this.netOf = netOf; }                    // network index of each parcel
  setNetFilter(n) { this.netFilter = n; this.recolor(); }   // null shows every network; a number dims all others
  setSelected(p) { this.sel = p; this.recolor(); }
  recolor() {
    const span = this.vmax - this.vmin || 1;
    this.hemis.forEach((h, i) => {
      const col = this.meshes[i].geometry.attributes.color, a = col.array;
      for (let v = 0; v < h.n; v++) {
        const p = h.parcel[v], s = h.sulc[v] / 255;
        let r, g, b;
        if (p >= 1000) { const k = 0.74 - 0.12 * s; r = g = b = k; }
        else if (this.netFilter !== null && this.netOf && this.netOf[p] !== this.netFilter) { const k = 0.84 - 0.14 * s; r = g = b = k; }
        else {
          const c = this.cm((this.vals[p] - this.vmin) / span), k = 1 - 0.2 * s;
          const o = this.outline ? 1 - 0.46 * (h.edge[v] / 255) : 1;
          r = c[0] * k * o; g = c[1] * k * o; b = c[2] * k * o;
          if (p === this.sel) { const m = 0.82; r = r * (1 - m) + 0.07 * m; g = g * (1 - m) + 0.88 * m; b = b * (1 - m) + 0.62 * m; }
        }
        a[3 * v] = r; a[3 * v + 1] = g; a[3 * v + 2] = b;
      }
      col.needsUpdate = true;
    });
  }
  setView(name) {
    const D = 460, T = { left: [-D, 0, 0, 0, 0, 1], right: [D, 0, 0, 0, 0, 1], front: [0, D, 0, 0, 0, 1], back: [0, -D, 0, 0, 0, 1], top: [0, 0, D, 0, 1, 0], bottom: [0, 0, -D, 0, -1, 0] }[name];
    if (!T) return;
    this.camera.position.set(T[0], T[1], T[2]); this.camera.up.set(T[3], T[4], T[5]);
    this.controls.target.set(0, 0, 0); this.controls.update();
  }
  setAutoRotate(on) { this.controls.autoRotate = on; }
  parcelAt(e) {                                              // parcel under the pointer, or null
    const r = this.renderer.domElement.getBoundingClientRect();
    this.mouse.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.ray.setFromCamera(this.mouse, this.camera);
    const hit = this.ray.intersectObjects(this.meshes, false)[0];
    if (!hit) return null;
    const p = this.hemis[hit.object.userData.hemi].parcel[hit.face.a];
    return p >= 1000 ? null : p;
  }
  pick(e) {
    if (!this.onHover) return;
    const p = this.parcelAt(e);
    this.onHover(p, e);
  }
  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight || 380;
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
    this.renderer.render(this.scene, this.camera);
  }
  loop() {
    requestAnimationFrame(() => this.loop());
    if (!this.visible) return;
    this.controls.update();
    this.head.position.copy(this.camera.position); this.head.position.z += 60;
    this.renderer.render(this.scene, this.camera);
  }
}
