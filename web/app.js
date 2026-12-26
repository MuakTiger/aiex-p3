/* P3 team03 local 3D viewer.
 * Reads the de-identified demo bundle (data/data.json + data/P0x_Vk_{ct,expert,organ,t3l}.nii.gz) and
 * data/results.json (built by tools/build_results.ps1). Served only by tools/serve_web.ps1 on localhost.
 * All requests are same-origin; nothing is sent anywhere.
 */
'use strict';
(function () {
  const NV = window.niivue;
  const $ = (s, root = document) => root.querySelector(s);
  const $$ = (s, root = document) => Array.from(root.querySelectorAll(s));

  // ------------------------------------------------------------------ small DOM helpers
  function h(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === 'class') e.className = v;
      else if (k === 'style') e.setAttribute('style', v);
      else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v === true ? '' : v);
    }
    for (const c of kids.flat()) if (c != null && c !== false) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
    return e;
  }
  const fmt = (x, d = 1) => (x == null || Number.isNaN(x) ? '-' : Number(x).toLocaleString('ko-KR', { minimumFractionDigits: d, maximumFractionDigits: d }));
  const statusEl = $('#status');
  function setStatus(msg, isErr) { statusEl.textContent = msg || ''; statusEl.classList.toggle('err', !!isErr); }
  window.addEventListener('error', (e) => setStatus('오류: ' + e.message, true));
  window.addEventListener('unhandledrejection', (e) => setStatus('오류: ' + ((e.reason && e.reason.message) || e.reason), true));
  document.addEventListener('securitypolicyviolation', (e) => setStatus('CSP 차단: ' + e.violatedDirective + ' ' + e.blockedURI, true));

  // ------------------------------------------------------------------ constants
  const VOXEL_ML = Math.pow(2.5, 3) / 1000; // demo bundle grid is 2.5 mm isotropic
  const LUT = {
    organ: { R: [0, 60, 175], G: [0, 130, 95], B: [0, 255, 255], A: [0, 255, 255], I: [0, 1, 2], labels: ['', '간', '췌장'] },
    expert: { R: [0, 230, 255], G: [0, 40, 140], B: [0, 40, 0], A: [0, 255, 255], I: [0, 1, 2], labels: ['', '간 병변', '췌장 병변'] },
    t3l: { R: [0, 40], G: [0, 220], B: [0, 90], A: [0, 255], I: [0, 1], labels: ['', '간 병변'] },
    t4l: { R: [0, 0, 170], G: [0, 200, 255], B: [0, 170, 60], A: [0, 255, 255], I: [0, 1, 2], labels: ['', '간 병변', '췌장 병변'] },
    diff: { R: [0, 255, 255, 0], G: [0, 208, 48, 208], B: [0, 0, 48, 255], A: [0, 255, 255, 255], I: [0, 1, 2, 3], labels: ['', '일치', '놓침', '과분할'] },
  };
  const LAYERS = ['organ', 'expert', 't3l', 't4l'];
  const AUTOS = ['t3l', 't4l']; // automatic models; T3L = liver lesions only, T4L = liver + pancreatic lesions
  const AUTO_NAME = { t3l: 'T3L+pp', t4l: 'T4L+pp' };
  const LAYER_NAME = { organ: '장기', expert: '전문가', t3l: 'T3L', t4l: 'T4L', diff: '비교' };
  const WINDOWS = { abd: [-160, 240], liver: [-20, 140], wide: [-600, 600] };
  const PHASE = { arterial_early: '동맥기 초기', arterial_late: '동맥기 후기', portal_venous: '문맥기', non_contrast: '비조영', delayed: '지연기' };
  const COHORT = { C22: '간·담관암 (C22)', C25: '췌장암 (C25)', HCC: '간세포암 (HCC)' };
  const FEAT = {
    liv_n_t: '병변 수', liv_vol_t: '총 병변 부피', liv_max_ld_t: '최대 장경', liv_max_vol_t: '최대 병변 부피', liv_sph_t: '최대 병변 구형도',
    liv_burden_t: '간 대비 병변 비율', liv_n_segments_t: '침범 분절 수', liv_prior_log_vol_ratio: '직전 방문 대비 부피 변화(log)',
    liv_prior_rate_per_100d: '직전 변화 속도(/100일)', liv_sum_ld_t: '표적 장경 합', liv_n_targets: '표적 병변 수', interval_days: '다음 방문까지 간격(일)',
    liver_ml_t: '간 부피', liv_hu_mean_t: '최대 병변 평균 HU', liv_hu_std_t: '최대 병변 HU 표준편차', liv_glcm_contrast_t: '질감 GLCM contrast',
    liv_glcm_energy_t: '질감 GLCM energy', liv_glcm_correlation_t: '질감 GLCM correlation', liv_glcm_homogeneity_t: '질감 GLCM homogeneity',
    age: '나이', sex_m: '남성', phase_pv: '문맥기', phase_art: '동맥기', icd_sub: 'ICD 세부 코드', tx_hist_t: '치료 이력',
  };

  const state = { show: { organ: true, expert: true, auto: true, diff: false }, auto: 't3l', opacity: 0.65, organOpacity: 0.2, slice: 'MULTIPLANAR', win: 'abd', hideCT: false, clip: false };
  let DATA = null;
  let patient = null;
  let pairIdx = null;

  // ------------------------------------------------------------------ one NiiVue panel
  class Viewer {
    constructor(root) {
      this.root = root;
      this.canvas = $('canvas', root);
      this.sel = $('select', root);
      this.meta = $('.vmeta', root);
      this.stats = $('.vstats', root);
      this.loc = $('.vloc', root);
      this.idx = {};
      this.token = 0;
      this.visit = null;
    }

    async init() {
      this.nv = new NV.Niivue({
        backColor: [0.035, 0.02, 0.07, 1], show3Dcrosshair: true, isColorbar: false, crosshairColor: [1, 0.85, 0.2, 0.9],
        multiplanarShowRender: NV.SHOW_RENDER.ALWAYS, multiplanarLayout: 2 /* 2x2 grid in both panels */,
        loadingText: '불러오는 중...', isResizeCanvas: true,
      });
      await this.nv.attachToCanvas(this.canvas);
      this.nv.onLocationChange = (d) => { this.loc.textContent = this.locText(d); };
      this.sel.addEventListener('change', () => this.load(patient, Number(this.sel.value)));
    }

    setVisitOptions(p) {
      this.sel.replaceChildren(...p.visits.map((v) => h('option', { value: v.v }, `V${v.v} · ${v.day}일`)));
    }

    locText(d) {
      if (!d || !d.values) return '';
      const parts = [];
      if (d.mm) parts.push(`mm ${d.mm.slice(0, 3).map((x) => x.toFixed(0)).join(', ')}`);
      const val = (k) => (this.idx[k] != null && d.values[this.idx[k]] ? Math.round(d.values[this.idx[k]].value) : null);
      const ct = val('ct'); if (ct != null) parts.push(`HU ${ct}`);
      for (const k of ['organ', 'expert', ...AUTOS]) {
        const v = val(k);
        if (v != null) parts.push(`${LAYER_NAME[k]}: ${v > 0 ? LUT[k].labels[v] || v : '-'}`);
      }
      return parts.join(' · ');
    }

    async load(p, vnum) {
      const v = p.visits.find((x) => x.v === vnum);
      if (!v) return;
      const my = ++this.token;
      this.visit = v;
      this.sel.value = String(vnum);
      this.meta.textContent = `${v.day}일 · ${PHASE[v.phase] || v.phase || '조영 시기 미상'}`;
      this.stats.replaceChildren(h('span', { class: 'muted' }, '불러오는 중...'));
      const w = WINDOWS[state.win];
      const vols = [{ url: 'data/' + v.files.ct, colormap: 'gray', cal_min: w[0], cal_max: w[1] }];
      const order = LAYERS.filter((k) => v.files[k]);
      for (const k of order) vols.push({ url: 'data/' + v.files[k], opacity: 0 });
      setStatus(`${p.id} V${v.v} 불러오는 중...`);
      await this.nv.loadVolumes(vols);
      if (my !== this.token) return; // a newer request replaced this one
      this.idx = { ct: 0 };
      order.forEach((k, i) => { this.idx[k] = i + 1; this.nv.volumes[i + 1].setColormapLabel(LUT[k]); });
      const st = this.computeStats();
      for (const k of AUTOS) {
        if (!st.diffs[k]) continue;
        const dv = this.nv.volumes[this.idx.expert].clone();
        dv.img = st.diffs[k];
        dv.name = 'diff_' + k;
        dv.setColormapLabel(LUT.diff);
        dv.opacity = 0;
        this.nv.addVolume(dv);
        this.idx['diff_' + k] = this.nv.volumes.length - 1;
      }
      this.renderStats(p, v, st);
      this.apply();
      this.focusLesion();
      setStatus('');
    }

    // put the crosshair on the axial slice with the most lesion voxels (expert, else T3L) so lesions are visible at once
    focusLesion() {
      const pick = ['expert', ...AUTOS].map((k) => (this.idx[k] != null ? this.nv.volumes[this.idx[k]] : null)).find((vol) => vol && vol.img.some((x) => x > 0));
      if (!pick) return;
      const [, nx, ny, nz] = pick.hdr.dims;
      const img = pick.img; const plane = nx * ny;
      let bestK = 0; let bestN = -1;
      for (let k = 0; k < nz; k++) {
        let c = 0; const o = k * plane;
        for (let q = 0; q < plane; q++) if (img[o + q] > 0) c++;
        if (c > bestN) { bestN = c; bestK = k; }
      }
      let si = 0; let sj = 0; const o = bestK * plane;
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) if (img[o + j * nx + i] > 0) { si += i; sj += j; }
      const ci = si / bestN; const cj = sj / bestN;
      let best = null; let bd = Infinity; // snap the centroid to the nearest lesion voxel in that slice
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        if (img[o + j * nx + i] > 0) { const dd = (i - ci) ** 2 + (j - cj) ** 2; if (dd < bd) { bd = dd; best = [i, j, bestK]; } }
      }
      try {
        this.nv.scene.crosshairPos = this.nv.vox2frac(best);
        this.nv.createOnLocationChange();
        this.nv.drawScene();
      } catch (err) { /* keep the default centre position */ }
    }

    // voxel counts on the 2.5 mm grid. Per automatic model: liver-lesion Dice (label 1) and, for T4L,
    // pancreatic-lesion Dice (label 2) against the expert mask. Comparison map: 1 match, 2 miss, 3 extra
    // (T3L only predicts liver lesions, so its map ignores expert pancreatic lesions).
    computeStats() {
      const vol = (k) => (this.idx[k] != null ? this.nv.volumes[this.idx[k]].img : null);
      const e = vol('expert'); const o = vol('organ');
      const autos = AUTOS.filter((k) => vol(k));
      const imgs = autos.map(vol);
      const n = (e || o || imgs[0] || []).length;
      const s = { eLiver: 0, ePan: 0, liver: 0, pancreas: 0, auto: {}, diffs: {} };
      const acc = autos.map((k) => {
        s.auto[k] = { liver: 0, pan: 0, iLiver: 0, iPan: 0 };
        s.diffs[k] = e ? new Uint8Array(n) : null;
        return { k, img: vol(k), c: s.auto[k], d: s.diffs[k], pan: k === 't4l' };
      });
      for (let i = 0; i < n; i++) {
        const a = e ? e[i] : 0;
        if (a === 1) s.eLiver++; else if (a === 2) s.ePan++;
        if (o) { const c = o[i]; if (c === 1) s.liver++; else if (c === 2) s.pancreas++; }
        for (const m of acc) {
          const b = m.img[i];
          if (b === 1) m.c.liver++; else if (b === 2) m.c.pan++;
          const ea = a === 1 || (m.pan && a === 2);
          const hit = b !== 0 && b === a;
          if (hit) { if (a === 1) m.c.iLiver++; else m.c.iPan++; }
          if (m.d) { if (hit) m.d[i] = 1; else if (ea) m.d[i] = 2; else if (b === 1 || (m.pan && b === 2)) m.d[i] = 3; }
        }
      }
      const dice = (i2, x, y) => (x + y > 0 ? (2 * i2) / (x + y) : null);
      for (const k of autos) {
        const c = s.auto[k];
        c.diceLiver = dice(c.iLiver, s.eLiver, c.liver);
        c.dicePan = k === 't4l' ? dice(c.iPan, s.ePan, c.pan) : null;
      }
      return s;
    }

    renderStats(p, v, s) {
      const ml = (c) => fmt(c * VOXEL_ML, 1) + ' mL';
      const dtxt = (d) => (d == null ? '둘 다 병변 없음' : fmt(d, 3));
      const autos = Object.keys(s.auto);
      const hasExpert = !!(v.files && v.files.expert); // public post-treatment scans have no expert labels
      const showPan = p.cohort === 'C25' || s.ePan > 0 || (s.auto.t4l && s.auto.t4l.pan > 0);
      const organKv = h('div', { class: 'kv' },
        h('span', {}, '간 부피 ', h('b', {}, ml(s.liver))),
        s.pancreas ? h('span', {}, '췌장 부피 ', h('b', {}, ml(s.pancreas))) : null);
      const liverKv = h('div', { class: 'kv' },
        h('span', {}, '간 병변: 전문가 ', h('b', {}, hasExpert ? ml(s.eLiver) : '라벨 없음')),
        autos.length ? autos.map((k) => h('span', {}, `${AUTO_NAME[k]} `, h('b', {}, ml(s.auto[k].liver)),
          hasExpert ? [' · Dice ', h('b', {}, dtxt(s.auto[k].diceLiver))] : null))
          : h('span', { class: 'muted' }, '자동 분할 없음'));
      const panKv = showPan ? h('div', { class: 'kv' },
        h('span', {}, '췌장 병변: 전문가 ', h('b', {}, ml(s.ePan))),
        s.auto.t4l ? h('span', {}, 'T4L+pp ', h('b', {}, ml(s.auto.t4l.pan)), ' · Dice ', h('b', {}, dtxt(s.auto.t4l.dicePan)))
          : h('span', { class: 'muted' }, '췌장 자동 분할(T4L) 없음')) : null;
      const kv = h('div', {}, organKv, liverKv, panKv);
      const les = (v.lesions || []);
      const table = les.length
        ? h('table', { class: 'compact' },
          h('thead', {}, h('tr', {}, h('th', {}, '#'), h('th', {}, '장기'), h('th', {}, '분절'), h('th', {}, '부피 mL'), h('th', {}, '최대 장경 mm'))),
          h('tbody', {}, les.map((l) => h('tr', {}, h('td', {}, l.id), h('td', {}, l.organ === 'liver' ? '간' : l.organ === 'pancreas' ? '췌장' : l.organ),
            h('td', {}, l.segment || '-'), h('td', {}, fmt(l.volume_ml, 2)), h('td', {}, fmt(l.ld_mm, 1))))))
        : h('p', { class: 'muted' }, hasExpert ? '전문가 마스크에 병변 없음' : '이 검사에는 전문가 라벨이 없음');
      this.stats.replaceChildren(kv, hasExpert ? h('div', { class: 'muted', style: 'margin:2px 0 4px' }, `전문가 병변 목록 (원 해상도 기준, ${les.length}개)`) : '', h('div', { class: 'ltable' }, table),
        h('p', { class: 'note' }, '위 부피와 Dice는 2.5 mm 재표본 격자로 브라우저에서 바로 계산한 근사값.'));
    }

    apply() {
      const nv = this.nv;
      if (!nv || !nv.volumes.length) return;
      const set = (k, val) => { if (this.idx[k] != null) nv.volumes[this.idx[k]].opacity = val; };
      // the chosen automatic model, falling back to the other one when this visit has no file for it
      const auto = this.idx[state.auto] != null ? state.auto : AUTOS.find((k) => this.idx[k] != null);
      const diffOn = state.show.diff && auto && this.idx['diff_' + auto] != null;
      set('ct', state.hideCT ? 0 : 1);
      set('organ', state.show.organ ? state.organOpacity : 0);
      set('expert', !diffOn && state.show.expert ? state.opacity : 0);
      for (const k of AUTOS) {
        set(k, !diffOn && state.show.auto && k === auto ? state.opacity : 0);
        set('diff_' + k, diffOn && k === auto ? state.opacity : 0);
      }
      const w = WINDOWS[state.win];
      nv.volumes[0].cal_min = w[0];
      nv.volumes[0].cal_max = w[1];
      nv.setSliceType(NV.SLICE_TYPE[state.slice]);
      nv.setClipPlane(state.clip ? [0, 180, 0] : [2, 0, 0]);
      nv.updateGLVolume();
    }
  }

  const viewers = [new Viewer($('#viewA')), new Viewer($('#viewB'))];

  // ------------------------------------------------------------------ patients, pairs, pair details
  function renderPatients() {
    $('#patients').replaceChildren(...DATA.patients.map((p) => h('button', {
      'data-id': p.id, onclick: () => selectPatient(p.id),
    }, p.id, h('small', {}, `${COHORT[p.cohort] || p.cohort} · 방문 ${p.visits.length}회`))));
  }

  let autoPinned = false; // true once the user (or ?auto=) picks a model; otherwise C25 patients default to T4L
  const hasModel = (p, k) => p.visits.some((v) => v.files && v.files[k]);

  async function selectPatient(id) {
    patient = DATA.patients.find((p) => p.id === id);
    $$('#patients button').forEach((b) => b.classList.toggle('active', b.dataset.id === id));
    for (const o of $$('#auto-model option')) o.disabled = !hasModel(patient, o.value);
    if (!autoPinned || !hasModel(patient, state.auto)) {
      state.auto = patient.cohort === 'C25' && hasModel(patient, 't4l') ? 't4l' : (hasModel(patient, 't3l') ? 't3l' : 't4l');
    }
    $('#auto-model').value = state.auto;
    viewers.forEach((v) => v.setVisitOptions(patient));
    const tb = $('#pairs tbody');
    tb.replaceChildren(...patient.pairs.map((pr, i) => h('tr', { 'data-i': i, onclick: () => selectPair(i) },
      h('td', {}, pr.from && pr.to ? `V${pr.from}→V${pr.to}` : '-'), h('td', {}, `${pr.interval_days}일`),
      h('td', {}, pr.recist ? h('span', { class: 'tagpill r-' + pr.recist }, pr.recist) : '-'),
      h('td', {}, pr.pd_prob == null ? '-' : fmt(pr.pd_prob, 2)))));
    const first = patient.pairs.findIndex((pr) => pr.from && pr.to);
    if (first >= 0) await selectPair(first);
    else await Promise.all([viewers[0].load(patient, 1), viewers[1].load(patient, Math.min(2, patient.visits.length))]);
  }

  async function selectPair(i) {
    pairIdx = i;
    const pr = patient.pairs[i];
    $$('#pairs tbody tr').forEach((r) => r.classList.toggle('active', Number(r.dataset.i) === i));
    renderPairInfo(pr);
    if (pr.from && pr.to) await Promise.all([viewers[0].load(patient, pr.from), viewers[1].load(patient, pr.to)]);
  }

  function renderPairInfo(pr) {
    const box = $('#pairinfo');
    const pill = (r) => (r ? h('span', { class: 'tagpill r-' + r }, r) : '-');
    const yes = (x) => (x == null ? '-' : x ? '예' : '아니오');
    if (DATA.public) { // before/after treatment: show model volumes only, RECIST is not the right criterion here
      box.replaceChildren(h('h3', {}, `${patient.id} · V${pr.from}→V${pr.to} (${pr.interval_days}일)`),
        h('div', {}, `자동 분할(T4L+pp) 간 병변 부피: ${fmt(pr.vol_t, 1)} → ${fmt(pr.vol_t1, 1)} mL`),
        h('p', { class: 'muted' }, '색전술(TACE) 전후 검사라 RECIST 판정과 진행 예측은 하지 않음. 시술 후 검사에는 전문가 라벨이 없음.'));
      return;
    }
    const kids = [
      h('h3', {}, `${patient.id} · V${pr.from}→V${pr.to} (${pr.interval_days}일)`),
      h('div', { class: 'grid' },
        h('div', {}, '자동 RECIST (전문가 마스크): ', pill(pr.recist), pr.recist_nadir && pr.recist_nadir !== pr.recist ? h('span', { class: 'muted' }, ` 최저점 기준 ${pr.recist_nadir}`) : null),
        h('div', {}, `표적 장경 합: ${fmt(pr.sum_ld_t, 1)} → ${fmt(pr.sum_ld_t1, 1)} mm`),
        h('div', {}, `간 병변 부피: ${fmt(pr.vol_t, 1)} → ${fmt(pr.vol_t1, 1)} mL`),
        h('div', {}, `새 병변: ${yes(pr.new_lesion)}`),
        h('div', {}, '판독문 키워드 라벨: ', pill(pr.report_label)),
        h('div', {}, `판독문상 치료 중: ${yes(pr.treatment_flag)}`)),
    ];
    if (pr.pd_prob != null) {
      kids.push(h('div', { style: 'margin:6px 0' }, `V${pr.from} 시점 정보로 예측한 V${pr.to} PD 확률: `, h('b', {}, fmt(pr.pd_prob, 2)),
        h('span', { class: 'prob' }, h('span', { style: `width:${Math.round(pr.pd_prob * 100)}%` })),
        h('span', { class: 'muted' }, '  (LightGBM, G1+G2+G3, 학습 환자로만 학습, 이 환자는 테스트셋)')));
    }
    if (pr.shap && pr.shap.length) {
      const m = Math.max(...pr.shap.map((s) => Math.abs(s[1]))) || 1;
      const rows = [];
      for (const [f, s, val] of pr.shap) {
        const wpct = Math.round((Math.abs(s) / m) * 50);
        rows.push(h('span', {}, `${FEAT[f] || f}`, h('span', { class: 'muted' }, ` = ${val == null ? '-' : fmt(val, Math.abs(val) < 10 ? 3 : 1)}`)),
          h('div', { class: 'bar' }, h('span', { class: s >= 0 ? 'pos' : 'neg', style: `width:${wpct}%` }), h('span', { class: 'mid' })),
          h('span', { class: 'muted' }, (s >= 0 ? '+' : '') + fmt(s, 3)));
      }
      kids.push(h('div', { class: 'muted', style: 'margin:8px 0 4px' }, 'SHAP 상위 6개 (빨강 = PD 쪽으로, 파랑 = 반대쪽, 단위 log-odds)'), h('div', { class: 'shap' }, rows));
    } else if (pr.recist === 'NE' || !pr.recist) {
      kids.push(h('p', { class: 'muted' }, 'RECIST 평가 불가(NE) 쌍이라 예측 대상에서 빠짐.'));
    }
    box.replaceChildren(...kids);
  }

  // ------------------------------------------------------------------ controls
  function bindControls() {
    const onChange = () => viewers.forEach((v) => v.apply());
    for (const k of ['organ', 'expert', 'auto', 'diff']) {
      $('#show-' + k).addEventListener('change', (e) => {
        state.show[k] = e.target.checked;
        if (k === 'diff') $('#diff-legend').hidden = !e.target.checked;
        onChange();
      });
    }
    $('#auto-model').addEventListener('change', (e) => { state.auto = e.target.value; autoPinned = true; onChange(); });
    $('#opacity').addEventListener('input', (e) => { state.opacity = Number(e.target.value); onChange(); });
    $('#organ-opacity').addEventListener('input', (e) => { state.organOpacity = Number(e.target.value); onChange(); });
    $('#slice').addEventListener('change', (e) => { state.slice = e.target.value; onChange(); });
    $('#win').addEventListener('change', (e) => { state.win = e.target.value; onChange(); });
    $('#hide-ct').addEventListener('change', (e) => { state.hideCT = e.target.checked; onChange(); });
    $('#clip').addEventListener('change', (e) => { state.clip = e.target.checked; onChange(); });
    $$('nav .tab').forEach((b) => b.addEventListener('click', () => {
      $$('nav .tab').forEach((x) => x.classList.toggle('active', x === b));
      $('#tab-viewer').hidden = b.dataset.tab !== 'viewer';
      $('#tab-results').hidden = b.dataset.tab !== 'results';
      if (b.dataset.tab === 'results') loadResults();
    }));
  }

  // ------------------------------------------------------------------ results tab
  let resultsLoaded = false;
  async function loadResults() {
    if (resultsLoaded) return;
    resultsLoaded = true;
    const box = $('#results');
    try {
      const r = await fetch('data/results.json', { cache: 'no-store' });
      if (!r.ok) throw new Error(`results.json ${r.status} (tools/build_results.ps1 실행 필요)`);
      const R = await r.json();
      const kids = [h('p', { class: 'note' }, `생성 시각 ${R.generated}. 굵은 행 = 각 표의 주요 결과. 원본: docs/results_tables.md`)];
      for (const t of R.tables || []) {
        const hl = new Set(t.highlight || []);
        kids.push(h('h3', {}, t.title),
          h('table', {}, h('thead', {}, h('tr', {}, (t.columns || []).map((c) => h('th', {}, c)))),
            h('tbody', {}, (t.rows || []).map((row) => h('tr', { class: hl.has(row[0]) ? 'hl' : null }, row.map((c) => h('td', {}, c)))))));
        if (t.note) kids.push(h('p', { class: 'note' }, t.note));
      }
      if ((R.figures || []).length) {
        kids.push(h('h3', {}, '그림 (분할 Dice, 예측 AUROC, 실험 5, SHAP; 모두 테스트셋, 막대 위 선은 95% 신뢰구간)'),
          h('div', {}, R.figures.map((f) => h('img', { src: 'data/' + f, alt: f }))));
      }
      box.replaceChildren(...kids);
    } catch (err) {
      resultsLoaded = false;
      box.replaceChildren(h('p', { class: 'note' }, '결과 표를 불러오지 못함: ' + err.message));
    }
  }

  // optional URL settings for presenting a fixed view, e.g. ?p=P03&pair=3&diff=1&hidect=1&slice=RENDER&tab=results
  function readUrlOptions() {
    const q = new URLSearchParams(location.search);
    const setChk = (id, on) => { const e = $('#' + id); if (e) { e.checked = on; e.dispatchEvent(new Event('change')); } };
    if (q.has('diff')) setChk('show-diff', q.get('diff') === '1');
    if (q.has('hidect')) setChk('hide-ct', q.get('hidect') === '1');
    if (q.has('clip')) setChk('clip', q.get('clip') === '1');
    if (q.has('slice') && NV.SLICE_TYPE[q.get('slice')] != null) { $('#slice').value = q.get('slice'); state.slice = q.get('slice'); }
    if (q.has('win') && WINDOWS[q.get('win')]) { $('#win').value = q.get('win'); state.win = q.get('win'); }
    return { patient: q.get('p'), pair: q.has('pair') ? Number(q.get('pair')) - 1 : null, tab: q.get('tab'),
      auto: AUTOS.includes(q.get('auto')) ? q.get('auto') : null };
  }

  // ------------------------------------------------------------------ start
  async function main() {
    if (location.protocol === 'file:') {
      setStatus('파일로 직접 열면 동작하지 않음. start_viewer.cmd (또는 tools/serve_web.ps1)로 실행한 뒤 http://localhost:8000 에서 열 것.', true);
      return;
    }
    if (!NV || !NV.Niivue) { setStatus('NiiVue를 불러오지 못함 (web/vendor/niivue.umd.js 확인).', true); return; }
    bindControls();
    const r = await fetch('data/data.json', { cache: 'no-store' });
    if (!r.ok) { setStatus('data/data.json 없음. 데모 번들을 web/data/ 에 내려받아야 함 (docs/results.md 참고).', true); return; }
    DATA = await r.json();
    if (DATA.synthetic || DATA.public) {
      $('.badge').textContent = DATA.public ? `공개 데이터 · ${DATA.public}` : '합성 모형 데이터 · 실제 환자 영상 아님';
      $('nav .tab[data-tab="results"]').hidden = true; // demo bundles have no results.json
      if (DATA.public) $('footer').textContent = `영상: ${DATA.public} (TCIA). 2.5 mm로 재표본해 화면 속 부피와 Dice는 근사값. 뷰어: NiiVue 0.69 (BSD-2).`;
    }
    const opt = readUrlOptions();
    if (opt.auto) { state.auto = opt.auto; autoPinned = true; }
    await Promise.all(viewers.map((v) => v.init()));
    if (DATA.public) viewers.forEach((v) => v.nv.setRadiologicalConvention(true)); // same left/right as the README figures
    renderPatients();
    const start = DATA.patients.find((p) => p.id === opt.patient) || DATA.patients[0];
    await selectPatient(start.id);
    if (opt.pair != null && patient.pairs[opt.pair]) await selectPair(opt.pair);
    if (opt.tab === 'results') $('nav .tab[data-tab="results"]').click();
    document.body.dataset.ready = '1';
  }
  main();
}());
