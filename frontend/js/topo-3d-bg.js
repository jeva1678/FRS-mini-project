/**
 * FRS — Unified 3D Liquid-Glass Topographic Mesh Background (Three.js 0.187.0)
 *
 * Exposes initTopoBackground({ interactive: true | false }):
 *   - interactive: true  (Landing Page '/')
 *       Runs a 60 FPS THREE.Timer + renderer.setAnimationLoop with cursor/touch
 *       raycasting, fluid deep-blue peak (#1d4ed8 -> #4f46e5), concentric ripples,
 *       and gentle camera parallax.
 *   - interactive: false (Teacher Login '/login' & All Dashboard Pages)
 *       Renders a single frozen frame at softer contrast, exports it to a fixed
 *       background-image layer via canvas.toDataURL("image/png"), and immediately
 *       disposes the WebGLRenderer, geometries, and materials so zero WebGL
 *       contexts or rAF loops compete with the webcam / MediaPipe.
 */
import * as THREE from "three";

function applyCssFallback(layer) {
  if (!layer) return;
  layer.style.backgroundImage =
    "radial-gradient(circle at 75% 70%, rgba(199, 210, 254, 0.42), rgba(224, 231, 255, 0.18) 45%, rgba(248, 250, 252, 0) 75%)";
}

function getWaveHeight(x, y, t) {
  const w1 = Math.sin(x * 0.34 + t * 0.55) * Math.cos(y * 0.42 - t * 0.42) * 0.85;
  const w2 = Math.sin((x + y) * 0.28 - t * 0.38) * 0.42;
  const w3 = Math.cos(x * 0.62 - y * 0.48 + t * 0.65) * 0.18;
  return w1 + w2 + w3;
}

function buildTopoScene(width, height, interactive) {
  const isMobile = width < 768;
  const segX = isMobile ? 42 : 72;
  const segY = isMobile ? 28 : 48;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, Math.max(1, width) / Math.max(1, height), 0.1, 100);
  const baseCamPos = new THREE.Vector3(0, 2.2, isMobile ? 11.4 : 9.8);
  camera.position.copy(baseCamPos);
  camera.lookAt(0, -1.0, -1.5);

  const hemiLight = new THREE.HemisphereLight(0xffffff, 0xc7d2fe, 1.2);
  scene.add(hemiLight);

  const dirLight = new THREE.DirectionalLight(0x4f46e5, 1.8);
  dirLight.position.set(6, 9, 7);
  scene.add(dirLight);

  const fillLight = new THREE.DirectionalLight(0xe0e7ff, 0.9);
  fillLight.position.set(-7, 4, 5);
  scene.add(fillLight);

  const geometry = new THREE.PlaneGeometry(24, 16, segX, segY);
  const posAttr = geometry.attributes.position;
  const vCount = posAttr.count;

  const baseX = new Float32Array(vCount);
  const baseY = new Float32Array(vCount);
  const restZ = new Float32Array(vCount);
  const currZ = new Float32Array(vCount);
  const peakEnergy = new Float32Array(vCount);
  const colors = new Float32Array(vCount * 3);

  const restFacetColor = new THREE.Color(0xf8fafc);
  const restWireColor = new THREE.Color(0x94a3b8);
  const midBlueColor = new THREE.Color(0x1d4ed8);
  const deepIndigoColor = new THREE.Color(0x4f46e5);

  for (let i = 0; i < vCount; i += 1) {
    const x = posAttr.getX(i);
    const y = posAttr.getY(i);
    const z = getWaveHeight(x, y, 0);
    baseX[i] = x;
    baseY[i] = y;
    restZ[i] = z;
    currZ[i] = z;
    posAttr.setZ(i, z);

    colors[i * 3] = restFacetColor.r;
    colors[i * 3 + 1] = restFacetColor.g;
    colors[i * 3 + 2] = restFacetColor.b;
  }
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geometry.computeVertexNormals();

  // Wireframe contour geometry shares the displaced positions, with its own vertex colors
  const wireGeometry = geometry.clone();
  const wireColors = new Float32Array(vCount * 3);
  for (let i = 0; i < vCount; i += 1) {
    wireColors[i * 3] = restWireColor.r;
    wireColors[i * 3 + 1] = restWireColor.g;
    wireColors[i * 3 + 2] = restWireColor.b;
  }
  wireGeometry.setAttribute("color", new THREE.BufferAttribute(wireColors, 3));

  const facetMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    vertexColors: true,
    roughness: 0.35,
    metalness: 0.08,
    flatShading: true,
    transparent: true,
    opacity: interactive ? 0.54 : 0.30,
    side: THREE.DoubleSide,
  });

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    vertexColors: true,
    wireframe: true,
    transparent: true,
    opacity: interactive ? 0.34 : 0.22,
  });

  const terrainGroup = new THREE.Group();
  terrainGroup.rotation.x = -Math.PI * 0.34;
  terrainGroup.position.set(0, -1.55, -2.0);

  const facetMesh = new THREE.Mesh(geometry, facetMat);
  const wireMesh = new THREE.Mesh(wireGeometry, wireMat);
  // Shift wireframe slightly upward in local Z to prevent z-fighting
  wireMesh.position.z = 0.028;

  terrainGroup.add(facetMesh);
  terrainGroup.add(wireMesh);
  scene.add(terrainGroup);

  return {
    scene,
    camera,
    baseCamPos,
    geometry,
    wireGeometry,
    facetMat,
    wireMat,
    facetMesh,
    wireMesh,
    terrainGroup,
    posAttr,
    wirePosAttr: wireGeometry.attributes.position,
    colorAttr: geometry.attributes.color,
    wireColorAttr: wireGeometry.attributes.color,
    vCount,
    baseX,
    baseY,
    restZ,
    currZ,
    peakEnergy,
    restFacetColor,
    restWireColor,
    midBlueColor,
    deepIndigoColor,
  };
}

export function initTopoBackground({ interactive = false } = {}) {
  if (typeof window === "undefined") return;

  // Remove any stale background layers from earlier scripts
  const existing = document.getElementById("bg-matrix-grid");

  if (!interactive) {
    // Constant Static Mode: render 1 frame -> export to data URL -> dispose WebGL
    let bgLayer = document.getElementById("bg-topo-static");
    if (!bgLayer) {
      bgLayer = document.createElement("div");
      bgLayer.id = "bg-topo-static";
      Object.assign(bgLayer.style, {
        position: "fixed",
        inset: "0",
        width: "100%",
        height: "100%",
        zIndex: "0",
        pointerEvents: "none",
        backgroundSize: "cover",
        backgroundPosition: "center",
        backgroundRepeat: "no-repeat",
      });
      document.body.prepend(bgLayer);
    }
    if (existing && existing.tagName === "CANVAS") {
      existing.style.display = "none";
    }

    function renderStaticSnapshot() {
      const w = Math.max(1, window.innerWidth);
      const h = Math.max(1, window.innerHeight);
      const offCanvas = document.createElement("canvas");
      let renderer = null;
      let built = null;

      try {
        renderer = new THREE.WebGLRenderer({
          canvas: offCanvas,
          alpha: true,
          antialias: true,
          preserveDrawingBuffer: true,
        });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
        renderer.setSize(w, h, false);
        renderer.setClearColor(0xf8fafc, 0);

        built = buildTopoScene(w, h, false);
        renderer.render(built.scene, built.camera);
        bgLayer.style.backgroundImage = `url("${offCanvas.toDataURL("image/png")}")`;
      } catch (_) {
        applyCssFallback(bgLayer);
      } finally {
        built?.geometry?.dispose();
        built?.wireGeometry?.dispose();
        built?.facetMat?.dispose();
        built?.wireMat?.dispose();
        renderer?.dispose();
      }
    }

    renderStaticSnapshot();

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
            renderStaticSnapshot();
          }
        }, 250);
      },
      { passive: true }
    );
    return;
  }

  // Interactive Mode (Landing Page '/' Only)
  let canvas = existing;
  if (!canvas || canvas.tagName !== "CANVAS") {
    canvas = document.createElement("canvas");
    canvas.id = "bg-matrix-grid";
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
      alpha: true,
      antialias: true,
      powerPreference: "high-performance",
    });
  } catch (_) {
    applyCssFallback(canvas);
    return;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.setClearColor(0xffffff, 0);

  let built = buildTopoScene(window.innerWidth, window.innerHeight, true);

  const timer = new THREE.Timer();
  if (typeof timer.connect === "function") {
    timer.connect(document);
  }

  const raycaster = new THREE.Raycaster();
  const pointerNDC = new THREE.Vector2(0, 0);
  const localHit = new THREE.Vector3();
  const tmpColor = new THREE.Color();

  let pointerActive = false;
  let hasHit = false;
  let hitX = 0;
  let hitY = 0;
  let targetCamOffsetX = 0;
  let targetCamOffsetY = 0;
  let elapsed = 0;

  function updatePointer(clientX, clientY) {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    pointerNDC.x = (clientX / w) * 2 - 1;
    pointerNDC.y = -((clientY / h) * 2 - 1);
    pointerActive = true;
    targetCamOffsetX = pointerNDC.x * 0.55;
    targetCamOffsetY = pointerNDC.y * 0.35;
  }

  function clearPointer() {
    pointerActive = false;
    hasHit = false;
    targetCamOffsetX = 0;
    targetCamOffsetY = 0;
  }

  window.addEventListener("mousemove", (e) => updatePointer(e.clientX, e.clientY), { passive: true });
  window.addEventListener(
    "touchstart",
    (e) => {
      if (e.touches && e.touches[0]) updatePointer(e.touches[0].clientX, e.touches[0].clientY);
    },
    { passive: true }
  );
  window.addEventListener(
    "touchmove",
    (e) => {
      if (e.touches && e.touches[0]) updatePointer(e.touches[0].clientX, e.touches[0].clientY);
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
    },
    { passive: true }
  );

  const INFLUENCE_RADIUS = 3.6;
  const INFLUENCE_RADIUS_SQ = INFLUENCE_RADIUS * INFLUENCE_RADIUS;

  renderer.setAnimationLoop((timestamp) => {
    if (document.hidden) return;

    timer.update(timestamp);
    const dt = Math.min(0.05, Math.max(0.001, timer.getDelta()));
    elapsed += dt;

    // Gentle camera parallax
    built.camera.position.x += (built.baseCamPos.x + targetCamOffsetX - built.camera.position.x) * 0.06;
    built.camera.position.y += (built.baseCamPos.y + targetCamOffsetY - built.camera.position.y) * 0.06;
    built.camera.lookAt(0, -1.0, -1.5);

    if (pointerActive) {
      raycaster.setFromCamera(pointerNDC, built.camera);
      const hits = raycaster.intersectObject(built.facetMesh, false);
      if (hits.length > 0) {
        localHit.copy(hits[0].point);
        built.terrainGroup.worldToLocal(localHit);
        hitX = localHit.x;
        hitY = localHit.y;
        hasHit = true;
      } else {
        hasHit = false;
      }
    } else {
      hasHit = false;
    }

    const liftBlend = 1 - Math.exp(-9.0 * dt);
    const decayBlend = 1 - Math.exp(-4.2 * dt);

    for (let i = 0; i < built.vCount; i += 1) {
      const x = built.baseX[i];
      const y = built.baseY[i];
      const waveZ = getWaveHeight(x, y, elapsed);

      let targetZ = waveZ;
      let targetEnergy = 0;

      if (hasHit) {
        const dx = x - hitX;
        const dy = y - hitY;
        const d2 = dx * dx + dy * dy;
        if (d2 < INFLUENCE_RADIUS_SQ) {
          const dist = Math.sqrt(d2);
          const falloff = Math.pow(1 - dist / INFLUENCE_RADIUS, 2);
          const ripple = Math.sin(dist * 4.2 - elapsed * 7.5) * 0.14 * falloff;
          targetZ += falloff * 1.15 + ripple;
          targetEnergy = Math.min(1, falloff * 1.25);
        }
      }

      const blend = targetEnergy > built.peakEnergy[i] ? liftBlend : decayBlend;
      built.currZ[i] += (targetZ - built.currZ[i]) * blend;
      built.peakEnergy[i] += (targetEnergy - built.peakEnergy[i]) * blend;

      const e = built.peakEnergy[i];
      built.posAttr.setZ(i, built.currZ[i]);
      built.wirePosAttr.setZ(i, built.currZ[i]);

      // Interpolate facet color: pearl-white -> #1d4ed8 -> #4f46e5
      if (e <= 0.5) {
        tmpColor.copy(built.restFacetColor).lerp(built.midBlueColor, e * 2.0);
      } else {
        tmpColor.copy(built.midBlueColor).lerp(built.deepIndigoColor, (e - 0.5) * 2.0);
      }
      built.colorAttr.setXYZ(i, tmpColor.r, tmpColor.g, tmpColor.b);

      // Interpolate wireframe color: slate -> #1d4ed8 -> #4f46e5
      if (e <= 0.5) {
        tmpColor.copy(built.restWireColor).lerp(built.midBlueColor, e * 2.0);
      } else {
        tmpColor.copy(built.midBlueColor).lerp(built.deepIndigoColor, (e - 0.5) * 2.0);
      }
      built.wireColorAttr.setXYZ(i, tmpColor.r, tmpColor.g, tmpColor.b);
    }

    built.posAttr.needsUpdate = true;
    built.wirePosAttr.needsUpdate = true;
    built.colorAttr.needsUpdate = true;
    built.wireColorAttr.needsUpdate = true;
    built.geometry.computeVertexNormals();

    renderer.render(built.scene, built.camera);
  });
}

window.initTopoBackground = initTopoBackground;
