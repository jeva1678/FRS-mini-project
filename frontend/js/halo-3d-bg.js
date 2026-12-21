/**
 * FRS — Minimal Single Frosted 3D Halo Background (Three.js 0.187.0)
 *
 * Exposes initHaloBackground({ interactive: true | false }):
 *   - interactive: true  (Landing Page '/')
 *       Mounts into a fixed pointer-events:none canvas, runs renderer.setAnimationLoop
 *       with performance.now() delta clamping, gently breathes/rotates at rest, and
 *       tilts toward mouse/touch while sweeping the indigo rim light.
 *   - interactive: false (Teacher Login '/login' & All Dashboard Pages)
 *       Renders one frozen frame of the frosted 3D halo, exports it via
 *       canvas.toDataURL("image/png") onto a fixed background-image layer at soft
 *       opacity (0.36), and immediately disposes the renderer, geometry, materials,
 *       and procedural reflection textures.
 */
import * as THREE from "three";

function createProceduralStudioEnv(renderer) {
  const envCanvas = document.createElement("canvas");
  envCanvas.width = 256;
  envCanvas.height = 128;
  const ctx = envCanvas.getContext("2d");

  const grad = ctx.createLinearGradient(0, 0, 0, 128);
  grad.addColorStop(0.0, "#ffffff");
  grad.addColorStop(0.32, "#f8fafc");
  grad.addColorStop(0.62, "#e0e7ff");
  grad.addColorStop(0.85, "#c7d2fe");
  grad.addColorStop(1.0, "#eef2ff");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 128);

  // Soft studio highlight band + subtle indigo accent
  const keyGlow = ctx.createRadialGradient(175, 36, 4, 175, 36, 56);
  keyGlow.addColorStop(0, "rgba(255, 255, 255, 0.95)");
  keyGlow.addColorStop(1, "rgba(255, 255, 255, 0)");
  ctx.fillStyle = keyGlow;
  ctx.fillRect(0, 0, 256, 128);

  const rimGlow = ctx.createRadialGradient(64, 92, 4, 64, 92, 64);
  rimGlow.addColorStop(0, "rgba(79, 70, 229, 0.55)");
  rimGlow.addColorStop(1, "rgba(79, 70, 229, 0)");
  ctx.fillStyle = rimGlow;
  ctx.fillRect(0, 0, 256, 128);

  const equirectTex = new THREE.CanvasTexture(envCanvas);
  equirectTex.mapping = THREE.EquirectangularReflectionMapping;
  equirectTex.colorSpace = THREE.SRGBColorSpace;

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const renderTarget = pmrem.fromEquirectangular(equirectTex);

  return {
    envMap: renderTarget.texture,
    dispose() {
      equirectTex.dispose();
      renderTarget.dispose();
      pmrem.dispose();
    },
  };
}

function applyHaloPlacement(halo, width) {
  const isMobile = width < 768;
  if (isMobile) {
    halo.position.set(1.55, 1.85, 0);
    halo.scale.setScalar(0.58);
  } else {
    halo.position.set(3.0, 0.2, 0);
    halo.scale.setScalar(1.0);
  }
}

function buildHaloScene(renderer, width, height) {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, Math.max(1, width) / Math.max(1, height), 0.1, 100);
  camera.position.set(0, 0, 9.5);
  camera.lookAt(0, 0, 0);

  const envBundle = createProceduralStudioEnv(renderer);
  scene.environment = envBundle.envMap;

  const hemiLight = new THREE.HemisphereLight(0xffffff, 0xc7d2fe, 1.3);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.6);
  keyLight.position.set(5, 7, 8);
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(0x1d4ed8, 1.8);
  rimLight.position.set(-5, -3, 5);
  scene.add(rimLight);

  const geometry = new THREE.TorusGeometry(2.6, 0.28, 64, 160);
  const material = new THREE.MeshPhysicalMaterial({
    color: 0xf1f5f9,
    roughness: 0.28,
    metalness: 0.08,
    clearcoat: 0.65,
    clearcoatRoughness: 0.22,
    sheen: 0.35,
    sheenColor: new THREE.Color(0xc7d2fe),
    envMapIntensity: 1.15,
    transparent: true,
    opacity: 0.78,
  });

  const halo = new THREE.Mesh(geometry, material);
  const restRotX = 0.42;
  const restRotY = -0.48;
  const restRotZ = 0.16;
  halo.rotation.set(restRotX, restRotY, restRotZ);
  applyHaloPlacement(halo, width);
  scene.add(halo);

  return {
    scene,
    camera,
    halo,
    rimLight,
    geometry,
    material,
    envBundle,
    restRotX,
    restRotY,
    restRotZ,
  };
}

export function initHaloBackground({ interactive = false } = {}) {
  if (typeof window === "undefined") return;

  // Hide or remove any legacy canvas element so nothing overlaps
  const legacyCanvas = document.getElementById("bg-matrix-grid");
  if (legacyCanvas) {
    legacyCanvas.remove();
  }

  if (!interactive) {
    // Constant Mode (/login & All Dashboard Pages):
    // Render 1 frozen frame -> export to data URL -> immediately dispose WebGL
    let staticLayer = document.getElementById("bg-halo-static");
    if (!staticLayer) {
      staticLayer = document.createElement("div");
      staticLayer.id = "bg-halo-static";
      Object.assign(staticLayer.style, {
        position: "fixed",
        inset: "0",
        width: "100%",
        height: "100%",
        zIndex: "0",
        pointerEvents: "none",
        opacity: "0.36",
        backgroundSize: "cover",
        backgroundPosition: "center",
        backgroundRepeat: "no-repeat",
      });
      document.body.prepend(staticLayer);
    }

    function renderStaticFrame() {
      const w = Math.max(1, window.innerWidth);
      const h = Math.max(1, window.innerHeight);
      const offCanvas = document.createElement("canvas");
      let renderer = null;
      let built = null;

      try {
        renderer = new THREE.WebGLRenderer({
          canvas: offCanvas,
          antialias: true,
          alpha: true,
          preserveDrawingBuffer: true,
        });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
        renderer.setSize(w, h, false);
        renderer.setClearColor(0xffffff, 0);

        built = buildHaloScene(renderer, w, h);
        renderer.render(built.scene, built.camera);
        staticLayer.style.backgroundImage = `url("${offCanvas.toDataURL("image/png")}")`;
      } catch (_) {
        // Fail gracefully to plain white background if WebGL is unavailable
        staticLayer.style.backgroundImage = "none";
      } finally {
        built?.geometry?.dispose();
        built?.material?.dispose();
        built?.envBundle?.dispose();
        renderer?.dispose();
      }
    }

    renderStaticFrame();

    let lastW = window.innerWidth;
    let lastH = window.innerHeight;
    let resizeTimer = null;
    window.addEventListener(
      "resize",
      () => {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => {
          const nw = window.innerWidth;
          const nh = window.innerHeight;
          if (Math.abs(nw - lastW) > 60 || Math.abs(nh - lastH) > 60) {
            lastW = nw;
            lastH = nh;
            renderStaticFrame();
          }
        }, 250);
      },
      { passive: true }
    );
    return;
  }

  // Interactive Mode (Landing Page '/' Only)
  let canvas = document.getElementById("bg-halo-canvas");
  if (!canvas) {
    canvas = document.createElement("canvas");
    canvas.id = "bg-halo-canvas";
    document.body.prepend(canvas);
  }

  Object.assign(canvas.style, {
    position: "fixed",
    inset: "0",
    width: "100%",
    height: "100%",
    zIndex: "0",
    pointerEvents: "none",
  });

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
  } catch (_) {
    canvas.remove();
    return;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.setClearColor(0xffffff, 0);

  const built = buildHaloScene(renderer, window.innerWidth, window.innerHeight);

  let targetTiltX = 0;
  let targetTiltY = 0;
  let targetRimX = -5;
  let targetRimY = -3;

  function setPointer(clientX, clientY) {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    const nx = (clientX / w) * 2 - 1;
    const ny = -((clientY / h) * 2 - 1);
    targetTiltX = ny * 0.28;
    targetTiltY = nx * 0.34;
    targetRimX = -5 + nx * 7.5;
    targetRimY = -3 + ny * 6.0;
  }

  function clearPointer() {
    targetTiltX = 0;
    targetTiltY = 0;
    targetRimX = -5;
    targetRimY = -3;
  }

  window.addEventListener("mousemove", (e) => setPointer(e.clientX, e.clientY), { passive: true });
  window.addEventListener(
    "touchstart",
    (e) => {
      if (e.touches && e.touches[0]) setPointer(e.touches[0].clientX, e.touches[0].clientY);
    },
    { passive: true }
  );
  window.addEventListener(
    "touchmove",
    (e) => {
      if (e.touches && e.touches[0]) setPointer(e.touches[0].clientX, e.touches[0].clientY);
    },
    { passive: true }
  );
  window.addEventListener("touchend", clearPointer, { passive: true });
  window.addEventListener("touchcancel", clearPointer, { passive: true });
  window.addEventListener("blur", clearPointer, { passive: true });
  document.addEventListener("mouseleave", clearPointer, { passive: true });

  window.addEventListener(
    "resize",
    () => {
      const w = Math.max(1, window.innerWidth);
      const h = Math.max(1, window.innerHeight);
      built.camera.aspect = w / h;
      built.camera.updateProjectionMatrix();
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
      renderer.setSize(w, h, false);
      applyHaloPlacement(built.halo, w);
    },
    { passive: true }
  );

  let lastTime = performance.now();
  let elapsed = 0;
  let currTiltX = 0;
  let currTiltY = 0;

  renderer.setAnimationLoop(() => {
    if (document.hidden) {
      lastTime = performance.now();
      return;
    }

    const now = performance.now();
    const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
    lastTime = now;
    elapsed += dt;

    currTiltX += (targetTiltX - currTiltX) * 0.06;
    currTiltY += (targetTiltY - currTiltY) * 0.06;

    built.rimLight.position.x += (targetRimX - built.rimLight.position.x) * 0.07;
    built.rimLight.position.y += (targetRimY - built.rimLight.position.y) * 0.07;

    // Gentle breathing & slow rotation at rest + smooth pointer tilt
    const baseY = window.innerWidth < 768 ? 1.85 : 0.2;
    built.halo.position.y = baseY + Math.sin(elapsed * 0.75) * 0.10;
    built.halo.rotation.x = built.restRotX + Math.sin(elapsed * 0.45) * 0.06 + currTiltX;
    built.halo.rotation.y = built.restRotY + Math.cos(elapsed * 0.35) * 0.08 + currTiltY;
    built.halo.rotation.z = built.restRotZ + elapsed * 0.05;

    renderer.render(built.scene, built.camera);
  });
}

window.initHaloBackground = initHaloBackground;
