import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

const DATA = window.REPLAYS;                 // injected by scripts/build_viewer.py
const $ = (id) => document.getElementById(id);
const COL = { unknown: 0x1b2a33, seen: 0xc9d6c4, wall: 0x5d6b73, wallNew: 0x26343d,
  target: 0xff7a1a, dead: 0xd23b3b, link: 0x7fd4ff };
const DRONE = [0xffd23f, 0x4fc3f7, 0xf48fb1, 0xaed581, 0xffab91, 0xce93d8, 0x80cbc4, 0xfff59d];

const renderer = new THREE.WebGLRenderer({ antialias: true, canvas: $('view') });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0e171d);
scene.fog = new THREE.Fog(0x0e171d, 90, 190);
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 400);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enableDamping = true;
orbit.maxPolarAngle = 1.45;
orbit.minDistance = 12;
orbit.maxDistance = 130;
scene.add(new THREE.HemisphereLight(0xcfe4ee, 0x1a2226, 1.5));
const sun = new THREE.DirectionalLight(0xfff0d8, 2.4);
sun.position.set(-30, 48, 22);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -50, right: 50, top: 40, bottom: -40, far: 140 });
scene.add(sun);

function drone(color) {
  const g = new THREE.Group();
  const paint = new THREE.MeshStandardMaterial({ color, roughness: 0.45, emissive: color, emissiveIntensity: 0.25 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x20262a, roughness: 0.6 });
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.2, 0.5), paint);
  body.castShadow = true;
  g.add(body);
  g.rotors = [];
  for (const [x, z] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) {
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.07, 0.09), dark);
    arm.position.set(x * 0.3, 0, z * 0.3);
    arm.rotation.y = -Math.atan2(z, x);
    const rotor = new THREE.Mesh(new THREE.BoxGeometry(0.72, 0.02, 0.07), paint);
    rotor.position.set(x * 0.52, 0.12, z * 0.52);
    g.add(arm, rotor);
    g.rotors.push(rotor);
  }
  const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.13, depthWrite: false, side: THREE.DoubleSide });
  const cone = new THREE.Mesh(new THREE.ConeGeometry(2.1, 3, 4, 1, true), mat);   // the 3 x 3 sensor footprint
  cone.rotation.y = Math.PI / 4;
  cone.position.y = -1.55;
  g.add(cone);
  g.paint = paint;
  g.cone = cone;
  return g;
}

class Arena {
  constructor(rep, x0) {
    this.rep = rep;
    this.group = new THREE.Group();
    const n = rep.size;
    this.n = n;
    this.group.position.set(x0 - n / 2, 0, -n / 2);
    scene.add(this.group);
    const m = new THREE.Matrix4();
    const free = [], walls = [];
    rep.wall.forEach((w, k) => (w ? walls : free).push(k));
    this.free = free;
    this.walls = walls;
    this.floor = new THREE.InstancedMesh(new THREE.BoxGeometry(0.96, 0.2, 0.96),
      new THREE.MeshStandardMaterial({ roughness: 0.95 }), free.length);
    this.floor.receiveShadow = true;
    free.forEach((k, i) => this.floor.setMatrixAt(i, m.makeTranslation(k % n + 0.5, -0.1, Math.floor(k / n) + 0.5)));
    this.blocks = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({ roughness: 0.9 }), walls.length);
    this.blocks.castShadow = this.blocks.receiveShadow = true;
    walls.forEach((k, i) => {
      const h = 0.7 + ((k * 7919) % 97) / 97 * 0.9;             // rubble: uneven, fixed heights
      m.makeScale(1, h, 1).setPosition(k % n + 0.5, h / 2 - 0.2, Math.floor(k / n) + 0.5);
      this.blocks.setMatrixAt(i, m);
    });
    this.group.add(this.floor, this.blocks);
    this.targets = rep.targets.map(([r, c, when]) => {
      const g = new THREE.Group();
      const mat = new THREE.MeshBasicMaterial({ color: COL.target, transparent: true });
      const pin = new THREE.Mesh(new THREE.OctahedronGeometry(0.34), mat);
      pin.position.y = 0.5;
      const beam = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 7, 8),
        new THREE.MeshBasicMaterial({ color: COL.target, transparent: true, opacity: 0.55 }));
      beam.position.y = 3.5;
      g.add(pin, beam);
      g.position.set(c + 0.5, 0, r + 0.5);
      this.group.add(g);
      return { g, pin, beam, mat, when };
    });
    this.drones = rep.path[0].map((_, i) => {
      const d = drone(DRONE[i % DRONE.length]);
      d.level = 3 + i * 0.35;
      this.group.add(d);
      return d;
    });
    const N = this.drones.length;
    this.linkGeo = new THREE.BufferGeometry();
    this.linkGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(N * N * 3), 3));
    this.links = new THREE.LineSegments(this.linkGeo, new THREE.LineBasicMaterial({ color: COL.link, transparent: true, opacity: 0.7 }));
    this.links.frustumCulled = false;
    this.group.add(this.links);
    this.shown = -1;
    this.nFree = free.length;
  }

  paint(t) {                                   // colour cells the team has scanned by step t
    if (t === this.shown) return;
    this.shown = t;
    const c = new THREE.Color(), { seen } = this.rep;
    let cover = 0;
    this.free.forEach((k, i) => {
      const on = seen[k] >= 0 && seen[k] <= t;
      cover += on;
      c.setHex(on ? COL.seen : COL.unknown);
      if (on && t - seen[k] < 4) c.lerp(new THREE.Color(0xfff3c4), 1 - (t - seen[k]) / 4);
      this.floor.setColorAt(i, c);
    });
    this.walls.forEach((k, i) => this.blocks.setColorAt(i, c.setHex(seen[k] >= 0 && seen[k] <= t ? COL.wall : COL.wallNew)));
    this.floor.instanceColor.needsUpdate = this.blocks.instanceColor.needsUpdate = true;
    this.cover = cover / this.nFree;
  }

  draw(time, clock) {
    const { path, alive, steps, comm } = this.rep;
    const tt = Math.min(time, steps), t = Math.floor(tt), f = tt - t, u = Math.min(t + 1, steps);
    this.paint(t);
    this.found = 0;
    for (const x of this.targets) {
      const ok = x.when >= 0 && x.when <= t;
      this.found += ok;
      x.beam.visible = ok;
      x.mat.opacity = ok ? 1 : 0.32;
      x.pin.scale.setScalar(ok ? 1.25 : 0.7);
      x.pin.rotation.y = clock;
    }
    const up = [];
    this.drones.forEach((d, i) => {
      const a = path[t][i], b = path[u][i], on = alive[t][i];
      d.position.set(a[1] + (b[1] - a[1]) * f + 0.5, on ? d.level + Math.sin(clock * 2 + i) * 0.06 : 0.25, a[0] + (b[0] - a[0]) * f + 0.5);
      d.rotation.z = on ? -(b[1] - a[1]) * 0.18 : 0.5;
      d.rotation.x = on ? (b[0] - a[0]) * 0.18 : 0.2;
      d.cone.visible = !!on;
      d.paint.color.setHex(on ? DRONE[i % DRONE.length] : COL.dead);
      d.paint.emissive.copy(d.paint.color);
      if (on) { up.push(d); d.rotors.forEach((r, k) => { r.rotation.y = clock * 34 * (k % 2 ? 1 : -1); }); }
    });
    const p = this.linkGeo.attributes.position;
    let k = 0;
    for (let i = 0; i < up.length; i++) for (let j = i + 1; j < up.length; j++) {
      const a = up[i].position, b = up[j].position;
      if (comm > 0 && Math.hypot(a.x - b.x, a.z - b.z) <= comm + 0.01) {
        p.setXYZ(k++, a.x, a.y, a.z);
        p.setXYZ(k++, b.x, b.y, b.z);
      }
    }
    this.linkGeo.setDrawRange(0, k);
    p.needsUpdate = true;
  }

  dispose() {
    scene.remove(this.group);
    this.group.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); });
  }
}

let arenas = [], time = 0, playing = true, speed = 8, longest = 1, narrow = false;

function frame() {
  const w = innerWidth, h = innerHeight, n = arenas[0]?.n ?? 30;
  narrow = w < h;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  arenas.forEach((a, i) => {
    const off = (i ? 1 : -1) * (n / 2 + 1.5);
    a.group.position.set((narrow ? 0 : off) - n / 2, 0, (narrow ? off : 0) - n / 2);
  });
  const need = narrow ? Math.max(n * 1.5 / camera.aspect, n * 3.1) : Math.max((2 * n + 8) / camera.aspect, n * 1.35);
  const dist = need / (2 * Math.tan(camera.fov * Math.PI / 360));
  camera.position.set(0, dist * 0.8, dist * 0.68);
  orbit.target.set(0, 0, narrow ? n * 0.42 : 1.5);
  camera.position.z += orbit.target.z;
  scene.fog.near = dist * 1.4;
  scene.fog.far = dist * 3;
  camera.updateProjectionMatrix();
}

function load(i) {
  arenas.forEach((a) => a.dispose());
  const s = DATA[i];
  arenas = [new Arena(s.left, 0), new Arena(s.right, 0)];
  longest = Math.max(s.left.steps, s.right.steps);
  $('nameL').textContent = s.leftName;
  $('nameR').textContent = s.rightName;
  $('about').textContent = s.about;
  $('scrub').max = longest;
  time = 0;
  playing = true;
  $('play').textContent = 'Pause';
  frame();
}

DATA.forEach((s, i) => $('scene').add(new Option(s.title, i)));
$('scene').onchange = (e) => load(+e.target.value);
$('play').onclick = () => {
  if (time >= longest) time = 0;
  playing = !playing;
  $('play').textContent = playing ? 'Pause' : 'Play';
};
$('scrub').oninput = (e) => { time = +e.target.value; playing = false; $('play').textContent = 'Play'; };
$('speed').onchange = (e) => { speed = +e.target.value; };
addEventListener('resize', frame);

const hud = (a, id) => {
  const done = time >= a.rep.steps;
  $('step' + id).textContent = Math.min(Math.floor(time), a.rep.steps);
  $('found' + id).textContent = `${a.found}/${a.rep.targets.length}`;
  $('cover' + id).textContent = `${Math.round(a.cover * 100)}%`;
  $('hud' + id).classList.toggle('done', done);
};
let last = 0;
window.renderAt = (t, clock = t) => {
  time = t;
  arenas.forEach((a) => a.draw(time, clock));
  hud(arenas[0], 'L');
  hud(arenas[1], 'R');
  orbit.update();
  renderer.render(scene, camera);
};
function loop(ms) {
  const dt = Math.min((ms - last) / 1000, 0.1);
  last = ms;
  if (playing) {
    time = Math.min(time + dt * speed, longest);
    if (time >= longest) { playing = false; $('play').textContent = 'Replay'; }
  }
  $('scrub').value = time;
  window.renderAt(time, ms / 1000);
  if (!window.STILL) requestAnimationFrame(loop);
}
load(0);
requestAnimationFrame(loop);
