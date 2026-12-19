// The project page's 3D parts, both replaying real recorded landings:
//  - the scroll descent: your Fusion rocket comes down as you scroll the story;
//  - the viewer: PID and the AI pilot side by side on the same landing.
// Nothing here simulates or grades anything; every number comes from the
// recordings that scripts/export_web_landings.py made with the Python simulation.

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (id) => document.getElementById(id);

// Top bar: just the links over the hero; the name and background after it.
// The current section is marked.
const topbar = $("topbar");
new IntersectionObserver(([e]) => topbar.classList.toggle("shown", !e.isIntersecting))
  .observe($("hero"));
// Sections with no link of their own (the hero and the closing sections)
// clear the mark, so it never points at a section the reader has left.
const navLinks = [...topbar.querySelectorAll('nav a[href^="#"]')];
const marks = navLinks.map((link) => [document.querySelector(link.getAttribute("href")), link]);
for (const el of document.querySelectorAll("#hero, #conclusion, #learned")) marks.push([el, null]);
for (const [target, link] of marks) {
  new IntersectionObserver(([e]) => {
    if (!e.isIntersecting) return;
    navLinks.forEach((a) => a.removeAttribute("aria-current"));
    if (link) link.setAttribute("aria-current", "true");
  }, { rootMargin: "-45% 0px -45% 0px" }).observe(target);
}

function webglAvailable() {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch { return false; }
}

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;
const getJSON = (url) => fetch(url).then((r) => { if (!r.ok) throw new Error(url); return r.json(); });

// Load three.js and the rocket model once; both 3D parts share them.
let kitPromise;
function loadKit() {
  kitPromise ??= (async () => {
    const THREE = await import("three");
    const { STLLoader } = await import("three/addons/loaders/STLLoader.js");
    const { OrbitControls } = await import("three/addons/controls/OrbitControls.js");
    const geometry = await new STLLoader().loadAsync("data/rocket.stl");
    geometry.computeVertexNormals();
    return { THREE, OrbitControls, geometry };
  })();
  return kitPromise;
}

// Ground, light and the landing pad (2 m radius: the "within 2 m" landing rule).
function buildScene({ THREE }, groundRadius) {
  const scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0xedeff0, 18, 42);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xb9c0c6, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(4, 10, 6);
  scene.add(sun);
  const ground = new THREE.Mesh(new THREE.CircleGeometry(groundRadius, 64),
    new THREE.MeshLambertMaterial({ color: 0xd5dadf }));
  ground.rotation.x = -Math.PI / 2;
  scene.add(ground);
  const padMat = new THREE.MeshBasicMaterial({ color: 0x1b2633 });
  const ring = new THREE.Mesh(new THREE.RingGeometry(1.94, 2.0, 96), padMat);
  ring.rotation.x = -Math.PI / 2; ring.position.y = 0.002;
  scene.add(ring);
  for (const r of [0, Math.PI / 2]) {
    const bar = new THREE.Mesh(new THREE.PlaneGeometry(0.9, 0.05), padMat);
    bar.rotation.set(-Math.PI / 2, 0, r); bar.position.y = 0.003;
    scene.add(bar);
  }
  return scene;
}

// Scenery for the side-by-side viewer: trees around the pad and clouds at
// altitude, so height and drift read at a glance. Sizes are real metres (the
// rocket is 1.68 m tall). Positions come from a fixed seed, so every visit sees
// the same landscape, and nothing is placed between the default camera and pad.
function addScenery({ THREE }, scene) {
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const cam = new THREE.Vector2(0.62, 0.78).normalize();
  const trunk = new THREE.MeshLambertMaterial({ color: 0x8b8176 });
  const leaves = new THREE.MeshLambertMaterial({ color: 0x7d9283 });
  for (let n = 0, tries = 0; n < 16 && tries < 400; tries++) {
    const a = rand() * Math.PI * 2, r = 16 + rand() * 40;
    const x = Math.cos(a) * r, z = Math.sin(a) * r;
    if (new THREE.Vector2(x, z).normalize().dot(cam) > -0.2) continue; // only beyond the pad: the view stays open
    const h = 3 + rand() * 3.5;
    const tree = new THREE.Group();
    const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.18, h * 0.35, 6), trunk);
    stem.position.y = h * 0.175;
    const crown = new THREE.Mesh(new THREE.ConeGeometry(h * 0.22, h * 0.75, 8), leaves);
    crown.position.y = h * 0.35 + h * 0.375;
    tree.add(stem, crown);
    tree.position.set(x, 0, z);
    scene.add(tree);
    n++;
  }
  const cloudMat = new THREE.MeshLambertMaterial({ color: 0xffffff, transparent: true, opacity: 0.9 });
  for (let n = 0; n < 7; n++) {
    const a = Math.atan2(-cam.y, -cam.x) + (rand() - 0.5) * 2.4; // behind the pad, seen from the camera
    const r = 45 + rand() * 50;
    const cloud = new THREE.Group();
    for (let k = 0; k < 5; k++) {
      const puff = new THREE.Mesh(new THREE.SphereGeometry(1.6 + rand() * 1.6, 12, 8), cloudMat);
      puff.position.set((k - 2) * 2.1 + rand(), rand() * 0.8, rand() * 1.2);
      puff.scale.y = 0.6;
      cloud.add(puff);
    }
    cloud.position.set(Math.cos(a) * r, 10 + rand() * 30, Math.sin(a) * r);
    cloud.rotation.y = rand() * Math.PI;
    scene.add(cloud);
  }
}

// The rocket: Fusion's STL is in millimetres with its origin at the nozzle exit.
// The group sits at the recorded centre of mass, so the mesh is shifted down by
// the centre of mass's height above the nozzle. The flame points opposite the
// thrust, which tilts with both gimbal hinges.
function buildRocket({ THREE, geometry }) {
  const group = new THREE.Group();
  const body = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    color: 0xa7afb6, metalness: 0.35, roughness: 0.45 }));
  body.scale.setScalar(0.001);
  group.add(body);
  const flame = new THREE.Group();
  const cone = (r, len, color, opacity) => {
    const g = new THREE.ConeGeometry(r, len, 24, 1, true);
    g.translate(0, -len / 2, 0); // tip down, base at the nozzle
    return new THREE.Mesh(g, new THREE.MeshBasicMaterial({
      color, transparent: true, opacity, depthWrite: false }));
  };
  const outer = cone(0.045, 1, 0xf29b38, 0.75);
  const inner = cone(0.025, 0.6, 0xffe2a8, 0.95);
  flame.add(outer, inner);
  group.add(flame);

  function pose(s, flameScale = 1) {
    group.position.set(...s.pos);
    group.quaternion.copy(s.quat);
    body.position.y = -s.comY;
    flame.position.y = -s.comY - 0.01;
    const [gx, gz] = s.gimbal.map((d) => (d * Math.PI) / 180);
    flame.rotation.set(gx, 0, gz, "ZXY");
    const len = (0.35 + 0.9 * s.throttle) * flameScale;
    flame.visible = len > 0.02;
    outer.scale.set(1, len, 1); inner.scale.set(1, len, 1);
  }
  return { group, pose };
}

// Reads one recording at any time, blending between its 20-per-second frames.
function sampler({ THREE }, f) {
  const last = f.t.length - 1;
  const q = new THREE.Quaternion(), q2 = new THREE.Quaternion();
  const up = new THREE.Vector3(0, 1, 0), axis = new THREE.Vector3();
  function sample(time) {
    let i = 0;
    while (i < last - 1 && f.t[i + 1] < time) i++;
    const a = clamp((time - f.t[i]) / (f.t[i + 1] - f.t[i]));
    const mix = (k) => f[k][i].map((v, j) => lerp(v, f[k][i + 1][j], a));
    const [w, x, y, z] = f.quat[i], [w2, x2, y2, z2] = f.quat[i + 1];
    q.set(x, y, z, w).slerp(q2.set(x2, y2, z2, w2), a);
    const s = {
      pos: mix("pos"), vel: mix("vel"), gimbal: mix("gimbal"),
      throttle: lerp(f.throttle[i], f.throttle[i + 1], a),
      comY: lerp(f.com_y[i], f.com_y[i + 1], a), quat: q,
    };
    s.feet = s.pos[1] - s.comY - 0.1;
    s.tilt = (up.angleTo(axis.set(0, 1, 0).applyQuaternion(q)) * 180) / Math.PI;
    return s;
  }
  return { sample, end: f.t[last] };
}

/* ---------- The scroll descent ---------- */

async function startDescent(kit, descentFile) {
  const { THREE } = kit;
  const flight = await getJSON(`data/${descentFile}`);
  const { sample, end } = sampler(kit, flight.pid);

  document.documentElement.classList.add("has-3d");
  const canvas = $("stage-canvas");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = buildScene(kit, 40);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 200);
  const rocket = buildRocket(kit);
  scene.add(rocket.group);

  // Touchdown dust: a soft ring that spreads after the legs meet the pad.
  const dust = new THREE.Mesh(new THREE.RingGeometry(0.3, 1.0, 64),
    new THREE.MeshBasicMaterial({ color: 0xbfc6cc, transparent: true, opacity: 0, depthWrite: false }));
  dust.rotation.x = -Math.PI / 2; dust.position.y = 0.01;
  scene.add(dust);

  const story = document.querySelector(".story");
  const posters = [...document.querySelectorAll(".poster")];
  const out = { h: $("ro-height"), v: $("ro-speed"), tilt: $("ro-tilt") };
  const LAND_AT = 0.9; // the last tenth of the scroll is touchdown: flame out, dust

  function progress() {
    const r = story.getBoundingClientRect();
    const p = clamp(-r.top / (r.height - window.innerHeight));
    if (!reduceMotion) return p;
    // Reduced motion: no scroll-driven movement, a still for each section.
    const stops = posters.map((el) => Number(el.dataset.at));
    const mid = window.innerHeight / 2;
    let best = 0;
    posters.forEach((el, i) => { if (el.getBoundingClientRect().top < mid) best = i; });
    return stops[best];
  }

  function render() {
    const p = progress();
    const s = sample(end * clamp(p / LAND_AT));
    const after = smooth(LAND_AT, 1, p);
    rocket.pose(s, 1 - after);

    dust.position.x = s.pos[0]; dust.position.z = s.pos[2];
    dust.scale.setScalar(1 + after * 1.6);
    dust.material.opacity = after > 0 ? 0.45 * Math.sin(after * Math.PI) : 0;

    // Camera: frames the whole rocket, nose to flame. Near the ground the
    // frame stretches down to the pad, so the pad rises into view.
    const nozzle = s.pos[1] - s.comY;
    const near = smooth(7, 2, s.pos[1]);
    const hi = nozzle + 1.68 + 0.3;
    const lo = lerp(nozzle - 1.0, -0.4, near);
    const centre = (hi + lo) / 2;
    const dist = ((hi - lo) / 2 / Math.tan((15 * Math.PI) / 180)) * 1.08;
    camera.position.set(s.pos[0] + dist * 0.62, centre + dist * 0.1, s.pos[2] + dist * 0.78);
    camera.lookAt(s.pos[0], centre, s.pos[2]);

    out.h.textContent = Math.max(0, s.feet).toFixed(1);
    out.v.textContent = (after > 0 ? 0 : Math.max(0, -s.vel[1])).toFixed(1);
    out.tilt.textContent = s.tilt.toFixed(1);

    // Each section's text eases in as the rocket reaches it.
    const vh = window.innerHeight;
    posters.forEach((el, i) => {
      // Measured from the heading, so a heading peeking in at the bottom stays readable.
      const r = el.firstElementChild.getBoundingClientRect();
      const d = Math.abs(r.top + r.height / 2 - vh / 2) / (vh * 0.6);
      const v = reduceMotion || (i === 0 && window.scrollY < 10) ? 1 : 1 - smooth(0.45, 1, d);
      el.style.setProperty("--in", v.toFixed(3));
    });

    renderer.render(scene, camera);
  }

  function resize() {
    const r = canvas.getBoundingClientRect();
    renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / r.height;
    camera.updateProjectionMatrix();
    queue();
  }

  let pending = false;
  function queue() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; render(); });
  }

  window.addEventListener("scroll", queue, { passive: true });
  window.addEventListener("resize", resize);
  resize();
}

/* ---------- The viewer: PID and the AI pilot on the same landing ---------- */

function buildView(kit, el, colour) {
  const { THREE, OrbitControls } = kit;
  const canvas = el.querySelector("canvas");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = buildScene(kit, 400);
  addScenery(kit, scene);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 600);
  const rocket = buildRocket(kit);
  scene.add(rocket.group);

  // Flight path so far, in the pilot's colour.
  const trailGeo = new THREE.BufferGeometry();
  const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: colour }));
  scene.add(trail);

  // Drag to look around; the camera keeps following the rocket and the pad.
  const controls = new OrbitControls(camera, canvas);
  controls.enableZoom = false;
  controls.enablePan = false;
  controls.maxPolarAngle = Math.PI * 0.49; // never below the ground
  const HOME = new THREE.Vector3(0.62, 0.35, 0.78).normalize();
  const dir = new THREE.Vector3();
  const rp = new THREE.Vector3(), pad = new THREE.Vector3(0, 0.8, 0), target = new THREE.Vector3();
  camera.position.copy(HOME);

  const out = {
    h: el.querySelector("[data-ro=height]"), v: el.querySelector("[data-ro=speed]"),
    tilt: el.querySelector("[data-ro=tilt]"), banner: el.querySelector(".banner"),
  };
  let rec = null;

  function load(recording) {
    rec = { ...sampler(kit, recording), t: recording.t };
    trailGeo.setAttribute("position", new THREE.Float32BufferAttribute(recording.pos.flat(), 3));
    const o = recording.outcome;
    out.banner.textContent = o.landed
      ? `Landed at ${o.vertical_speed.toFixed(2)} m/s`
      : `Failed: ${o.reason}`;
    out.banner.dataset.result = o.landed ? "landed" : "failed";
  }

  function show(time) {
    const t = Math.min(time, rec.end);
    const s = rec.sample(t);
    const done = time >= rec.end;
    rocket.pose(s, done ? 0 : 1);
    let n = 1;
    while (n < rec.t.length && rec.t[n] <= t) n++;
    trailGeo.setDrawRange(0, n);

    // Frame the rocket and the pad together, so you can see how each pilot
    // steers toward the pad; the view closes in as the rocket comes down.
    rp.set(...s.pos);
    const span = rp.distanceTo(pad);
    target.copy(rp).lerp(pad, 0.5);
    const half = clamp(span * 0.62 + 1.6, 3.2, 28);
    const dist = half / Math.tan((15 * Math.PI) / 180);
    dir.subVectors(camera.position, controls.target);
    if (dir.lengthSq() < 1e-9) dir.copy(HOME);
    dir.normalize();
    controls.target.copy(target);
    camera.position.copy(target).addScaledVector(dir, dist);
    camera.lookAt(target);
    scene.fog.near = dist * 0.9; scene.fog.far = dist * 3;

    out.h.textContent = Math.max(0, s.feet).toFixed(1);
    out.v.textContent = (done ? 0 : Math.max(0, -s.vel[1])).toFixed(1);
    out.tilt.textContent = s.tilt.toFixed(1);
    out.banner.hidden = !done;
    renderer.render(scene, camera);
  }

  function resetView() { camera.position.copy(controls.target).add(HOME); }

  function resize() {
    const r = canvas.getBoundingClientRect();
    if (!r.width || !r.height) return;
    renderer.setSize(r.width, r.height, false);
    camera.aspect = r.width / r.height;
    camera.updateProjectionMatrix();
  }

  return { load, show, resetView, resize, controls, get end() { return rec.end; } };
}

async function startViewer(kit, index) {
  const root = $("viewer");
  const ui = root.querySelector(".viewer-ui");
  const views = [
    buildView(kit, ui.querySelector(".view-pid"), 0x2457a6),
    buildView(kit, ui.querySelector(".view-ai"), 0xb5657e),
  ];
  const play = $("v-play"), slider = $("v-time"), clock = $("v-clock");
  const menu = ui.querySelector(".menu");
  const speeds = [...ui.querySelectorAll("[data-speed]")];

  let time = 0, end = 1, speed = 1, playing = false, visible = false, loaded = false, last = 0;
  const cache = new Map();

  function draw() {
    if (!loaded) return;
    views.forEach((v) => v.show(time));
    slider.value = String(Math.round((time / end) * 1000));
    clock.textContent = `${time.toFixed(1)} s`;
  }

  let pending = false;
  function queue() {
    if (pending || !visible) return;
    pending = true;
    requestAnimationFrame(tick);
  }
  function tick(now) {
    pending = false;
    if (playing) {
      time = Math.min(end, time + (Math.min(now - last, 100) / 1000) * speed);
      last = now;
      if (time >= end) setPlaying(false);
    }
    draw();
    if (playing) queue();
  }
  function setPlaying(on) {
    if (on && time >= end) time = 0;
    playing = on;
    last = performance.now();
    play.textContent = on ? "Pause" : "Play";
    queue();
  }

  async function choose(entry) {
    for (const b of menu.children) b.setAttribute("aria-pressed", String(b.dataset.id === entry.id));
    if (!cache.has(entry.file)) cache.set(entry.file, getJSON(`data/${entry.file}`));
    const landing = await cache.get(entry.file);
    views[0].load(landing.pid);
    views[1].load(landing.ai);
    loaded = true;
    end = Math.max(views[0].end, views[1].end);
    time = reduceMotion ? end : 0;
    setPlaying(!reduceMotion);
  }

  for (const entry of index.landings) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.id = entry.id;
    // "Hard: PID lands, AI tipped over" -> a small tier line over the outcome.
    const [tier, outcome] = entry.label.split(": ");
    for (const [cls, text] of [["m-tier", tier], ["m-out", outcome ?? ""]]) {
      const span = document.createElement("span");
      span.className = cls; span.textContent = text; b.append(span);
    }
    b.addEventListener("click", () => choose(entry));
    menu.append(b);
  }

  play.addEventListener("click", () => setPlaying(!playing));
  $("v-restart").addEventListener("click", () => { time = 0; setPlaying(true); });
  $("v-reset").addEventListener("click", () => { views.forEach((v) => v.resetView()); queue(); });
  slider.addEventListener("input", () => {
    time = (Number(slider.value) / 1000) * end;
    setPlaying(false);
  });
  for (const b of speeds) {
    b.addEventListener("click", () => {
      speed = Number(b.dataset.speed);
      speeds.forEach((s) => s.setAttribute("aria-pressed", String(s === b)));
    });
  }
  views.forEach((v) => v.controls.addEventListener("change", queue));

  // Keyboard, while focus is inside the viewer: Space plays or pauses (except on
  // a button, which Space already presses), R restarts, arrows step 0.5 s.
  ui.addEventListener("keydown", (e) => {
    const onControl = e.target.closest("button, input");
    if (e.key === " " && !onControl) { e.preventDefault(); setPlaying(!playing); }
    else if (e.key === "r" || e.key === "R") { time = 0; setPlaying(true); }
    else if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && e.target !== slider) {
      e.preventDefault();
      time = clamp(time + (e.key === "ArrowRight" ? 0.5 : -0.5), 0, end);
      setPlaying(false);
    }
  });

  ui.hidden = false;
  root.classList.add("viewer-ready");
  const resizeAll = () => { views.forEach((v) => v.resize()); queue(); };
  new ResizeObserver(resizeAll).observe(ui);

  // Start when the viewer comes into view; pause when it leaves.
  let started = false;
  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
    if (!visible) { if (playing) setPlaying(false); return; }
    if (!started) { started = true; choose(index.landings[0]); } else queue();
  }, { threshold: 0.2 }).observe(ui);
}

// Results table: tabs switch between the two training runs. Without JavaScript
// both tables simply show one under the other.
function startRunTabs() {
  const list = document.querySelector(".run-tabs");
  if (!list) return;
  const tabs = [...list.querySelectorAll('[role="tab"]')];
  function select(tab, focus) {
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      $(t.getAttribute("aria-controls")).hidden = !on;
    }
    if (focus) tab.focus();
  }
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => select(tab, false));
    tab.addEventListener("keydown", (e) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (step) { e.preventDefault(); select(tabs[(i + step + tabs.length) % tabs.length], true); }
    });
  });
  list.hidden = false;
  select(tabs[0], false);
}
startRunTabs();

async function start() {
  if (!webglAvailable()) return; // no 3D: the page keeps its plain layout and GIFs
  let kit, index;
  try {
    [kit, index] = await Promise.all([loadKit(), getJSON("data/landings.json")]);
  } catch { return; } // the 3D library or data couldn't load: same plain layout
  startDescent(kit, index.descent).catch(() => {});
  startViewer(kit, index).catch(() => {});
}

start();
