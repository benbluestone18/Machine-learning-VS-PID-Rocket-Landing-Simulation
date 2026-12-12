// The scroll descent: your Fusion rocket replays a real recorded PID landing
// as you scroll from the hero down to the viewer. Scroll position picks the
// moment in the recording; nothing here simulates or grades anything.

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (id) => document.getElementById(id);

// Top bar: hidden over the hero, shown after it; the current section is marked.
const topbar = $("topbar");
new IntersectionObserver(([e]) => topbar.classList.toggle("shown", !e.isIntersecting))
  .observe($("hero"));
const navLinks = [...topbar.querySelectorAll('nav a[href^="#"]')];
for (const link of navLinks) {
  const target = document.querySelector(link.getAttribute("href"));
  new IntersectionObserver(([e]) => {
    if (!e.isIntersecting) return;
    navLinks.forEach((a) => a.removeAttribute("aria-current"));
    link.setAttribute("aria-current", "true");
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

async function startDescent() {
  if (!webglAvailable()) return;
  let THREE, STLLoader;
  try {
    THREE = await import("three");
    ({ STLLoader } = await import("three/addons/loaders/STLLoader.js"));
  } catch { return; } // the 3D library couldn't load: keep the plain layout

  const [flight, geometry] = await Promise.all([
    fetch("data/landing-descent.json").then((r) => r.json()),
    new STLLoader().loadAsync("data/rocket.stl"),
  ]).catch(() => [null, null]);
  if (!flight) return;
  const f = flight.pid;
  const last = f.t.length - 1;

  document.documentElement.classList.add("has-3d");
  const canvas = $("stage-canvas");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  scene.fog = new THREE.Fog(0xedeff0, 18, 42);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 200);

  scene.add(new THREE.HemisphereLight(0xffffff, 0xb9c0c6, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(4, 10, 6);
  scene.add(sun);

  // Ground and the landing pad (2 m radius: the "within 2 m" landing rule).
  const ground = new THREE.Mesh(new THREE.CircleGeometry(40, 64),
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

  // The rocket: Fusion's STL is in millimetres with its origin at the nozzle
  // exit. The group sits at the recorded centre of mass, so the mesh is
  // shifted down by the centre of mass's height above the nozzle.
  geometry.computeVertexNormals();
  const rocket = new THREE.Group();
  const body = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    color: 0xa7afb6, metalness: 0.35, roughness: 0.45 }));
  body.scale.setScalar(0.001);
  rocket.add(body);

  // Flame: points opposite the thrust, which tilts with both gimbal hinges.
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
  rocket.add(flame);
  scene.add(rocket);

  // Touchdown dust: a soft ring that spreads after the legs meet the pad.
  const dust = new THREE.Mesh(new THREE.RingGeometry(0.3, 1.0, 64),
    new THREE.MeshBasicMaterial({ color: 0xbfc6cc, transparent: true, opacity: 0, depthWrite: false }));
  dust.rotation.x = -Math.PI / 2; dust.position.y = 0.01;
  scene.add(dust);

  const q = new THREE.Quaternion(), q2 = new THREE.Quaternion();
  const up = new THREE.Vector3(0, 1, 0), tmp = new THREE.Vector3();
  const quat = (i) => { const [w, x, y, z] = f.quat[i]; return q.set(x, y, z, w); };

  function sample(time) {
    let i = 0;
    while (i < last - 1 && f.t[i + 1] < time) i++;
    const a = clamp((time - f.t[i]) / (f.t[i + 1] - f.t[i]));
    const mix = (k) => f[k][i].map((v, j) => lerp(v, f[k][i + 1][j], a));
    const [w, x, y, z] = f.quat[i + 1];
    quat(i).slerp(q2.set(x, y, z, w), a);
    return {
      pos: mix("pos"), vel: mix("vel"), gimbal: mix("gimbal"),
      throttle: lerp(f.throttle[i], f.throttle[i + 1], a),
      comY: lerp(f.com_y[i], f.com_y[i + 1], a), quat: q.clone(),
    };
  }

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
    const s = sample(f.t[last] * clamp(p / LAND_AT));
    const after = smooth(LAND_AT, 1, p);

    rocket.position.set(...s.pos);
    rocket.quaternion.copy(s.quat);
    body.position.y = -s.comY;
    flame.position.y = -s.comY - 0.01;
    const [gx, gz] = s.gimbal.map((d) => (d * Math.PI) / 180);
    flame.rotation.set(gx, 0, gz, "ZXY");
    const len = (0.35 + 0.9 * s.throttle) * (1 - after);
    flame.visible = len > 0.02;
    outer.scale.set(1, len, 1); inner.scale.set(1, len, 1);

    dust.position.x = s.pos[0]; dust.position.z = s.pos[2];
    dust.scale.setScalar(1 + after * 1.6);
    dust.material.opacity = after > 0 ? 0.45 * Math.sin(after * Math.PI) : 0;

    // Camera: frames the whole rocket, nose to flame. Near the ground the
    // frame stretches down to the pad, so the pad rises into view.
    const h = s.pos[1];
    const nozzle = h - s.comY;
    const near = smooth(7, 2, h);
    const hi = nozzle + 1.68 + 0.3;
    const lo = lerp(nozzle - 1.0, -0.4, near);
    const centre = (hi + lo) / 2;
    const dist = ((hi - lo) / 2 / Math.tan((15 * Math.PI) / 180)) * 1.08;
    camera.position.set(s.pos[0] + dist * 0.62, centre + dist * 0.1, s.pos[2] + dist * 0.78);
    camera.lookAt(s.pos[0], centre, s.pos[2]);

    const feet = nozzle - 0.1;
    out.h.textContent = Math.max(0, feet).toFixed(1);
    out.v.textContent = (after > 0 ? 0 : Math.max(0, -s.vel[1])).toFixed(1);
    const tilt = (up.angleTo(tmp.set(0, 1, 0).applyQuaternion(s.quat)) * 180) / Math.PI;
    out.tilt.textContent = tilt.toFixed(1);

    // Each section's text eases in as the rocket reaches it.
    const vh = window.innerHeight;
    posters.forEach((el, i) => {
      const r = el.getBoundingClientRect();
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

startDescent();
