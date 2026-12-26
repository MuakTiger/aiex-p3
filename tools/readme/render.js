/* Minimal WebGL2 renderer for the organ and lesion meshes built by mesh.py (used only for README images).
 * Organs are drawn as additive "glass" (order independent), bones and lesions as lit solids. */
'use strict';
window.Phantom = (function () {
  const KIRO = [0x90, 0x46, 0xff].map((x) => x / 255);
  const STYLE = {
    body: { color: [0.50, 0.38, 0.86], alpha: 0.10, glass: true },
    liver: { color: KIRO, alpha: 0.62, glass: true },
    spleen: { color: [0.42, 0.30, 0.80], alpha: 0.30, glass: true },
    kidneys: { color: [0.46, 0.34, 0.84], alpha: 0.30, glass: true },
    pancreas: { color: [0.93, 0.60, 1.0], alpha: 0.75, glass: true },
    vessels: { color: [0.38, 0.62, 1.0], alpha: 0.45, glass: true },
    bones: { color: [0.80, 0.76, 0.95], alpha: 0.22, glass: true },
    lesion: { color: [1.0, 0.70, 0.16], alpha: 1, glass: false },
    fresh: { color: [1.0, 0.30, 0.56], alpha: 1, glass: false },
  };
  const VS = `#version 300 es
  in vec3 p; in vec3 n; uniform mat4 mvp; uniform mat4 mv; out vec3 vn; out vec3 vp;
  void main(){ vn = mat3(mv) * n; vp = (mv * vec4(p,1.)).xyz; gl_Position = mvp * vec4(p,1.); }`;
  const FS = `#version 300 es
  precision highp float; in vec3 vn; in vec3 vp; uniform vec3 color; uniform float alpha; uniform int glass; out vec4 o;
  void main(){
    vec3 n = normalize(vn), v = normalize(-vp); if (dot(n,v) < 0.) n = -n;
    float f = pow(1. - clamp(dot(n,v), 0., 1.), 2.0);
    vec3 l1 = normalize(vec3(-0.5, 0.6, 0.65)), l2 = normalize(vec3(0.8, 0.1, 0.4));
    if (glass == 1) {
      float a = alpha * (0.16 + 0.84 * f) + alpha * 0.10 * max(dot(n,l1), 0.);
      o = vec4(color * (0.75 + 0.55 * f), clamp(a, 0., 1.));
    } else {
      float d = 0.30 + 0.70 * max(dot(n,l1), 0.) + 0.20 * max(dot(n,l2), 0.);
      float s = pow(max(dot(reflect(-l1,n), v), 0.), 24.);
      o = vec4(color * d + vec3(0.45) * s + color * f * 0.55, 1.);
    }
  }`;

  const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer;
  const mul = (a, b) => { const r = new Float32Array(16); for (let c = 0; c < 4; c++) for (let q = 0; q < 4; q++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + q] * b[c * 4 + k]; r[c * 4 + q] = s; } return r; };
  const norm = (v) => { const l = Math.hypot(...v) || 1; return v.map((x) => x / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  function lookAt(eye, at, up) {
    const z = norm([eye[0] - at[0], eye[1] - at[1], eye[2] - at[2]]); const x = norm(cross(up, z)); const y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
  }
  function perspective(fovDeg, aspect, near, far) {
    const f = 1 / Math.tan((fovDeg * Math.PI) / 360);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, (2 * far * near) / (near - far), 0]);
  }

  function normals(pos, idx) {
    const n = new Float32Array(pos.length);
    for (let t = 0; t < idx.length; t += 3) {
      const [a, b, c] = [idx[t] * 3, idx[t + 1] * 3, idx[t + 2] * 3];
      const u = [pos[b] - pos[a], pos[b + 1] - pos[a + 1], pos[b + 2] - pos[a + 2]];
      const v = [pos[c] - pos[a], pos[c + 1] - pos[a + 1], pos[c + 2] - pos[a + 2]];
      const f = cross(u, v);
      for (const i of [a, b, c]) { n[i] += f[0]; n[i + 1] += f[1]; n[i + 2] += f[2]; }
    }
    return n;
  }

  /* opts: {yaw, pitch, dist, target:[x,y,z], parts:[names], visit:'S01_V2', shift:[x,y] (NDC)} */
  function render(canvas, scene, opts) {
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(canvas.clientWidth * dpr); canvas.height = Math.round(canvas.clientHeight * dpr);
    const gl = canvas._gl || (canvas._gl = canvas.getContext('webgl2', { antialias: true, preserveDrawingBuffer: true, premultipliedAlpha: true }));
    if (!canvas._prog) {
      const mk = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
      const p = gl.createProgram();
      gl.attachShader(p, mk(gl.VERTEX_SHADER, VS)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(p);
      canvas._prog = p; canvas._cache = new Map();
    }
    const prog = canvas._prog;
    const upload = (key, mesh) => {
      if (canvas._cache.has(key)) return canvas._cache.get(key);
      const pos = new Float32Array(bytes(mesh.pos)); const idx = new Uint32Array(bytes(mesh.idx));
      const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
      for (const [name, data] of [['p', pos], ['n', normals(pos, idx)]]) {
        const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
        const loc = gl.getAttribLocation(prog, name); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
      }
      const e = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, e); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
      const entry = { vao, count: idx.length }; canvas._cache.set(key, entry); return entry;
    };

    const yaw = (opts.yaw || 0) * Math.PI / 180; const pitch = (opts.pitch == null ? 8 : opts.pitch) * Math.PI / 180;
    const t = opts.target || [0, 0, 10]; const d = opts.dist || 900;
    const eye = [t[0] + d * Math.cos(pitch) * Math.sin(yaw), t[1] + d * Math.cos(pitch) * Math.cos(yaw), t[2] + d * Math.sin(pitch)];
    const mv = lookAt(eye, t, [0, 0, 1]);
    const proj = perspective(24, canvas.width / canvas.height, 10, 4000);
    if (opts.shift) { proj[8] = -opts.shift[0]; proj[9] = -opts.shift[1]; }
    gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(prog);
    const u = (n) => gl.getUniformLocation(prog, n);
    gl.uniformMatrix4fv(u('mvp'), false, mul(proj, mv)); gl.uniformMatrix4fv(u('mv'), false, mv);

    const items = [];
    // part names may carry a scene prefix ("pre:liver"); opts.style overrides a part's look
    const styleOf = (name) => Object.assign({}, STYLE[name.replace(/^.*:/, '')], (opts.style || {})[name.replace(/^.*:/, '')]);
    for (const name of opts.parts) if (name !== 'lesions') items.push({ key: name, mesh: scene.static[name], st: styleOf(name) });
    if (opts.parts.includes('lesions') && opts.visit) {
      scene.visits[opts.visit].lesions.forEach((m, i) => items.push({ key: `${opts.visit}_${i}`, mesh: m, st: m.new ? STYLE.fresh : STYLE.lesion }));
    }
    const draw = (it) => {
      const g = upload(it.key, it.mesh);
      gl.uniform3fv(u('color'), it.st.color); gl.uniform1f(u('alpha'), it.st.alpha); gl.uniform1i(u('glass'), it.st.glass ? 1 : 0);
      gl.bindVertexArray(g.vao); gl.drawElements(gl.TRIANGLES, g.count, gl.UNSIGNED_INT, 0);
    };
    gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.disable(gl.BLEND);
    items.filter((i) => !i.st.glass).forEach(draw);
    // glass pass: additive colour, so the draw order does not matter
    gl.depthMask(false); gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.DEPTH_TEST);
    items.filter((i) => i.st.glass).forEach(draw);
    gl.depthMask(true);
  }
  return { render };
}());
