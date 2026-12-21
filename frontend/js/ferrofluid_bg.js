/**
 * FRS — Three.js Liquid Mercury / Ferrofluid Sphere Background (Landing Page '/' Only)
 *
 * Renders a centered organic chrome orb with 3D direction-based harmonic/noise
 * displacement (zero UV seams or pole pinching), procedural studio chrome &
 * indigo/blue (#4f46e5 / #1d4ed8) Fresnel reflections, and magnetic ferrofluid
 * spike + ripple interaction on mouse/touch.
 */
(function () {
  if (typeof window === "undefined" || typeof THREE === "undefined") return;

  const currentPath = window.location ? window.location.pathname : "";
  if (currentPath !== "/" && currentPath !== "/index.html") return;

  let canvas = document.getElementById("bg-matrix-grid");
  if (!canvas) {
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
    return;
  }

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(
    42,
    Math.max(1, window.innerWidth) / Math.max(1, window.innerHeight),
    0.1,
    100
  );
  camera.position.set(0, 0, 7.6);

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight, false);
  renderer.setClearColor(0xffffff, 0);

  const isMobile = window.innerWidth < 768;
  const segments = isMobile ? 64 : 96;
  const geometry = new THREE.SphereGeometry(2.2, segments, segments);

  const vertexShader = /* glsl */ `
    uniform float uTime;
    uniform float uMagnetStrength;
    uniform vec3 uMagnetDir;

    varying vec3 vNormalWorld;
    varying vec3 vViewDir;
    varying float vSpike;
    varying float vFresnelSeed;

    // 3D direction-based organic harmonic/simplex-like displacement (no UV seams)
    float organicNoise(vec3 d, float t) {
      float n1 = sin(d.x * 2.6 + t * 0.85) * cos(d.y * 2.4 - t * 0.72) * sin(d.z * 2.5 + t * 0.63);
      float n2 = sin(d.y * 4.3 - t * 1.15) * cos(d.z * 4.1 + t * 0.95) * 0.45;
      float n3 = cos((d.x + d.z) * 5.8 + t * 1.35) * sin((d.y - d.x) * 5.2 - t * 1.05) * 0.22;
      return (n1 + n2 + n3) * 0.14;
    }

    float evalDisplacement(vec3 d, out float spikeAmount) {
      float baseDisp = organicNoise(d, uTime);

      // Magnetic ferrofluid spikes + concentric liquid ripples toward pointer
      float align = max(0.0, dot(d, normalize(uMagnetDir)));
      float cone = pow(align, 4.0);
      float angleDist = acos(clamp(align, -1.0, 1.0));

      // Sharp ferrofluid lobes + concentric outward ripples
      float spikeLobes = 0.5 + 0.5 * sin(d.x * 13.0 + d.y * 11.0 + uTime * 2.2)
                             * cos(d.z * 13.0 - d.x * 9.0 - uTime * 1.8);
      float spikes = cone * (0.28 + 0.52 * spikeLobes) * uMagnetStrength;

      float rippleMask = smoothstep(0.95, 0.05, angleDist);
      float ripples = sin(angleDist * 22.0 - uTime * 8.5) * 0.065 * rippleMask * uMagnetStrength;

      spikeAmount = cone * uMagnetStrength;
      return baseDisp + spikes + ripples;
    }

    void main() {
      vec3 dir = normalize(position);
      float spikeAmt = 0.0;
      float disp = evalDisplacement(dir, spikeAmt);

      // Compute smooth analytical/finite-difference normal from two orthogonal tangents
      vec3 upRef = abs(dir.y) < 0.92 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
      vec3 t1 = normalize(cross(upRef, dir));
      vec3 t2 = normalize(cross(dir, t1));

      float eps = 0.018;
      float dummy1 = 0.0;
      float dummy2 = 0.0;
      vec3 d1 = normalize(dir + t1 * eps);
      vec3 d2 = normalize(dir + t2 * eps);
      vec3 p0 = dir * (2.2 + disp);
      vec3 p1 = d1 * (2.2 + evalDisplacement(d1, dummy1));
      vec3 p2 = d2 * (2.2 + evalDisplacement(d2, dummy2));

      vec3 perturbedNormal = normalize(cross(p1 - p0, p2 - p0));
      if (dot(perturbedNormal, dir) < 0.0) {
        perturbedNormal = -perturbedNormal;
      }

      vec4 worldPos = modelMatrix * vec4(p0, 1.0);
      vNormalWorld = normalize(mat3(modelMatrix) * perturbedNormal);
      vViewDir = normalize(cameraPosition - worldPos.xyz);
      vSpike = clamp(spikeAmt, 0.0, 1.0);
      vFresnelSeed = disp;

      gl_Position = projectionMatrix * viewMatrix * worldPos;
    }
  `;

  const fragmentShader = /* glsl */ `
    uniform float uTime;
    varying vec3 vNormalWorld;
    varying vec3 vViewDir;
    varying float vSpike;
    varying float vFresnelSeed;

    void main() {
      vec3 N = normalize(vNormalWorld);
      vec3 V = normalize(vViewDir);
      vec3 R = reflect(-V, N);

      // Procedural studio environment reflection (no external HDR)
      float sky = smoothstep(-0.45, 0.85, R.y);
      vec3 silverBase = mix(vec3(0.76, 0.80, 0.88), vec3(0.97, 0.98, 1.00), sky);

      // Soft studio key & fill specular lobes
      vec3 keyDir = normalize(vec3(0.62, 0.72, 0.65));
      vec3 fillDir = normalize(vec3(-0.75, -0.35, 0.58));
      float keySpec = pow(max(dot(R, keyDir), 0.0), 22.0);
      float softBand = pow(max(0.0, 1.0 - abs(R.y - 0.22) * 2.1), 4.0);
      float fillSpec = pow(max(dot(R, fillDir), 0.0), 10.0);

      // Cool slate shadows + crisp Fresnel edge in #1d4ed8 / #4f46e5
      float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.6);
      vec3 deepBlue = vec3(0.114, 0.306, 0.847);  // #1d4ed8
      vec3 indigo = vec3(0.310, 0.275, 0.898);    // #4f46e5
      vec3 rimColor = mix(deepBlue, indigo, 0.5 + 0.5 * sin(R.x * 2.5 + uTime * 0.6));

      vec3 color = silverBase;
      color += vec3(0.99, 0.995, 1.0) * (keySpec * 0.42 + softBand * 0.20);
      color += indigo * (fillSpec * 0.16);
      color = mix(color, rimColor, clamp(fresnel * 0.72 + vSpike * 0.32, 0.0, 0.88));

      // Readability-safe soft opacity: lighter near center behind headline, crisper on Fresnel rim
      float alpha = mix(0.24, 0.62, fresnel) + vSpike * 0.16;
      alpha = clamp(alpha, 0.22, 0.74);

      gl_FragColor = vec4(color, alpha);
    }
  `;

  const uniforms = {
    uTime: { value: 0 },
    uMagnetStrength: { value: 0 },
    uMagnetDir: { value: new THREE.Vector3(0, 0, 1) },
  };

  const material = new THREE.ShaderMaterial({
    vertexShader,
    fragmentShader,
    uniforms,
    transparent: true,
    depthWrite: false,
  });

  const orb = new THREE.Mesh(geometry, material);
  orb.position.set(0, 0.05, 0);
  // Slightly soften scale on mobile so it frames the hero cleanly
  if (isMobile) {
    orb.scale.setScalar(0.84);
  }
  scene.add(orb);

  let pointerNDCX = 0;
  let pointerNDCY = 0;
  let targetMagnetStrength = 0;
  const targetLocalDir = new THREE.Vector3(0, 0, 1);
  const raycaster = new THREE.Raycaster();
  const pointerVec = new THREE.Vector2();
  const worldTarget = new THREE.Vector3();
  let rafId = null;

  function updateMagnetTarget(clientX, clientY) {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    pointerNDCX = (clientX / w) * 2 - 1;
    pointerNDCY = -((clientY / h) * 2 - 1);
    targetMagnetStrength = 1.0;

    pointerVec.set(pointerNDCX, pointerNDCY);
    raycaster.setFromCamera(pointerVec, camera);
    // Project ray to z = 1.5 plane near front face of the orb
    const t = (1.5 - raycaster.ray.origin.z) / (raycaster.ray.direction.z || -1);
    worldTarget.copy(raycaster.ray.origin).addScaledVector(raycaster.ray.direction, Math.max(0.5, t));

    orb.worldToLocal(worldTarget);
    if (worldTarget.lengthSq() > 1e-6) {
      targetLocalDir.copy(worldTarget).normalize();
    }
  }

  function clearMagnetTarget() {
    targetMagnetStrength = 0;
  }

  window.addEventListener("mousemove", (e) => updateMagnetTarget(e.clientX, e.clientY), { passive: true });
  window.addEventListener(
    "touchstart",
    (e) => {
      if (e.touches && e.touches[0]) {
        updateMagnetTarget(e.touches[0].clientX, e.touches[0].clientY);
      }
    },
    { passive: true }
  );
  window.addEventListener(
    "touchmove",
    (e) => {
      if (e.touches && e.touches[0]) {
        updateMagnetTarget(e.touches[0].clientX, e.touches[0].clientY);
      }
    },
    { passive: true }
  );
  window.addEventListener("touchend", clearMagnetTarget, { passive: true });
  window.addEventListener("touchcancel", clearMagnetTarget, { passive: true });
  window.addEventListener("blur", clearMagnetTarget, { passive: true });
  document.addEventListener("mouseleave", clearMagnetTarget, { passive: true });

  function handleResize() {
    const w = Math.max(1, window.innerWidth);
    const h = Math.max(1, window.innerHeight);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(w, h, false);
    orb.scale.setScalar(w < 768 ? 0.84 : 1.0);
  }
  window.addEventListener("resize", handleResize, { passive: true });

  const startTime = performance.now();

  function animate(now) {
    if (document.hidden) {
      rafId = null;
      return;
    }

    const elapsed = (now - startTime) * 0.001;
    uniforms.uTime.value = elapsed;

    // Gentle resting rotation & breathing float
    orb.rotation.y += 0.0022;
    orb.rotation.x = Math.sin(elapsed * 0.35) * 0.14;
    orb.position.y = 0.05 + Math.sin(elapsed * 0.8) * 0.08;

    // Smoothly lerp magnetic strength & local direction back to calm state
    uniforms.uMagnetStrength.value +=
      (targetMagnetStrength - uniforms.uMagnetStrength.value) * 0.08;
    uniforms.uMagnetDir.value.lerp(targetLocalDir, 0.12).normalize();

    renderer.render(scene, camera);
    rafId = requestAnimationFrame(animate);
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden && rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    } else if (!document.hidden && rafId === null) {
      rafId = requestAnimationFrame(animate);
    }
  });

  rafId = requestAnimationFrame(animate);
})();
