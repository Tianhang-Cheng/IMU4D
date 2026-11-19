/* IMU4D pop quiz: read an IMU recording, then pick its motion, description and object. */
(function () {
  'use strict';
  var D = window.IMU_QUIZ, root = document.getElementById('qz');
  if (!D || !root) return;

  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var BASE = './static/quiz/';
  var DUR = D.frames / D.fps;                       // 8 s; every clip has 240 frames at 30 fps
  var LET = 'ABCD';
  var COLORS = ['var(--head)', 'var(--wrist)', 'var(--thigh)'];
  var DEVICE = ['earbud', 'watch', 'phone'];
  var NAME = { 'soccer ball': 'Soccer ball', box: 'Box', mop: 'Mop', stool: 'Stool' };
  var SHORT = { kick: 'Kicking a ball', box: 'Carrying a box', mop: 'Mopping the floor', sit: 'Sitting down, standing up' };
  var HINT = {
    kick: 'Two short, violent bursts about 5&nbsp;s apart, <b>active on the right thigh</b>.',
    box: 'The head and wrist go quiet in the middle while the right thigh keeps a steady walking beat.',
    mop: 'The left wrist moves in a slow, even rhythm, about every 2&nbsp;s, while the head and thigh barely register.',
    sit: 'Four clean peaks about 1.8&nbsp;s apart, hitting the head, wrist and thigh at the same moment, with quiet gaps between.'
  };
  var STEPS = [
    { k: 'motion', label: 'Motion', q: 'Which motion made this recording?' },
    { k: 'text', label: 'Description', q: 'Which sentence describes it?' },
    { k: 'object', label: 'Object', q: 'Which object did they interact with?' }
  ];
  var ICON_PAUSE = '<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M4 2.5h3.4v13H4zM10.6 2.5H14v13h-3.4z" fill="currentColor"/></svg>';
  var ICON_PLAY = '<svg viewBox="0 0 18 18" aria-hidden="true"><path d="M5 2.5v13l11-6.5z" fill="currentColor"/></svg>';

  var byId = {};
  D.samples.forEach(function (s) { byId[s.id] = s; });
  var IDS = D.samples.map(function (s) { return s.id; });

  function shuffle(a) {
    a = a.slice();
    for (var i = a.length - 1; i > 0; i--) { var j = Math.floor(Math.random() * (i + 1)); var t = a[i]; a[i] = a[j]; a[j] = t; }
    return a;
  }
  // an option column never lines up with the recording order, so position gives nothing away
  function shuffleApart(a, ref) {
    var s;
    do { s = shuffle(a); } while (s.some(function (x, i) { return x === ref[i]; }));
    return s;
  }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }

  /* ---------- state ---------- */
  var S;
  function reset() {
    var order = shuffle(IDS);
    S = {
      order: order,
      cols: { motion: shuffleApart(IDS, order), text: shuffleApart(IDS, order), object: shuffleApart(IDS, order) },
      cur: 0, step: 0, view: 0,
      res: {},                                     // id -> [motion, text, object] right on the one pick (true / false)
      used: { motion: {}, text: {}, object: {} },  // option id -> recording index it was matched to
      picked: null, hint: {}                       // option picked on the current step, before Next
    };
    IDS.forEach(function (id) { S.res[id] = [null, null, null]; });
    restartClock();
    render();
  }
  function score() {
    var n = 0;
    IDS.forEach(function (id) { S.res[id].forEach(function (r) { if (r === true) n++; }); });
    return n;
  }
  function solved(id) { return S.res[id].every(function (r) { return r !== null; }); }

  /* ---------- skeleton ---------- */
  root.innerHTML =
    '<div class="qz-top"><div class="qz-sigs" role="group" aria-label="Recordings"></div>' +
    '<p class="qz-score" aria-live="polite">Score <b>0</b>/12</p></div>' +
    '<div class="qz-body">' +
      '<div class="qz-card qz-imu">' +
        '<div class="qz-imu-head"><p class="qz-imu-t"></p></div>' +
        '<div class="qz-plot"></div>' +
        '<div class="qz-ctl"><div class="qz-legend">' +
          D.sensors.map(function (n, k) { return '<span><i style="background:' + COLORS[k] + '"></i>' + esc(n) + ' · ' + DEVICE[k] + '</span>'; }).join('') +
        '</div><button class="qz-play" type="button"></button></div>' +
        '<div class="qz-hintwrap"></div>' +
      '</div>' +
      '<div class="qz-card qz-panel"></div>' +
    '</div>';
  var elSigs = root.querySelector('.qz-sigs'), elScore = root.querySelector('.qz-score b');
  var elBody = root.querySelector('.qz-body'), elImu = root.querySelector('.qz-imu');
  var elTitle = root.querySelector('.qz-imu-t');
  var elPlot = root.querySelector('.qz-plot'), elHint = root.querySelector('.qz-hintwrap');
  var elPanel = root.querySelector('.qz-panel'), elPlay = root.querySelector('.qz-play');

  /* ---------- IMU plot ---------- */
  var NS = 'http://www.w3.org/2000/svg';
  var W = 560, LH = 96, GAP = 12, PX = 10, AXIS = 22, H = 0;
  var playhead = null, plotSample = null;
  function svgEl(tag, a, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in a) e.setAttribute(k, a[k]);
    if (text != null) e.textContent = text;
    return e;
  }
  // drawn at the container's own width, so the labels keep their size on a phone
  function drawPlot(s) {
    plotSample = s;
    W = Math.max(300, Math.round(elPlot.clientWidth || 560));
    LH = W < 480 ? 76 : 96;
    H = 3 * LH + 2 * GAP + AXIS;
    elPlot.textContent = '';
    var svg = svgEl('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img', 'aria-label': 'Acceleration of the head, left wrist and right thigh over 8 seconds, scale 0 to ' + s.ymax + ' m/s².' });
    var T = s.imu[0].length, pw = W - 2 * PX;
    s.imu.forEach(function (sig, k) {
      var y0 = k * (LH + GAP), top = y0 + 24, bot = y0 + LH - 6;
      svg.appendChild(svgEl('rect', { class: 'lane-bg', x: 0, y: y0, width: W, height: LH, rx: 12 }));
      svg.appendChild(svgEl('line', { class: 'gl', x1: PX, x2: W - PX, y1: (top + bot) / 2, y2: (top + bot) / 2 }));
      var pts = sig.map(function (v, t) {
        var x = PX + t / (T - 1) * pw;
        var y = bot - Math.min(v, s.ymax) / s.ymax * (bot - top);
        return x.toFixed(1) + ' ' + y.toFixed(1);
      });
      svg.appendChild(svgEl('path', { d: 'M' + PX + ' ' + bot + 'L' + pts.join('L') + 'L' + (W - PX) + ' ' + bot + 'Z', fill: COLORS[k], 'fill-opacity': '.16' }));
      svg.appendChild(svgEl('path', { d: 'M' + pts.join('L'), fill: 'none', stroke: COLORS[k], 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
      svg.appendChild(svgEl('text', { class: 'ln', x: PX + 2, y: y0 + 17 }, D.sensors[k]));
      svg.appendChild(svgEl('text', { x: W - PX, y: y0 + 17, 'text-anchor': 'end' }, s.ymax + ' m/s²'));
    });
    var yb = 3 * LH + 2 * GAP;
    for (var sec = 0; sec <= DUR; sec += 2) {
      var x = PX + sec / DUR * pw;
      svg.appendChild(svgEl('text', { x: x, y: yb + 16, 'text-anchor': sec === 0 ? 'start' : sec === DUR ? 'end' : 'middle' }, sec + (sec === DUR ? ' s' : '')));
    }
    playhead = svgEl('g', {});
    playhead.appendChild(svgEl('line', { class: 'ph-line', x1: 0, x2: 0, y1: 0, y2: yb }));
    playhead.appendChild(svgEl('circle', { class: 'ph-dot', cx: 0, cy: yb, r: 3.5 }));
    svg.appendChild(playhead);
    elPlot.appendChild(svg);
    setPlayhead(now());
  }
  var lastPlotW = 0, rsz;
  window.addEventListener('resize', function () {
    clearTimeout(rsz);
    rsz = setTimeout(function () {
      if (plotSample && !elImu.hidden && Math.abs(elPlot.clientWidth - lastPlotW) > 24) { lastPlotW = elPlot.clientWidth; drawPlot(plotSample); }
    }, 150);
  });
  function setPlayhead(t) {
    if (playhead) playhead.setAttribute('transform', 'translate(' + (PX + t / DUR * (W - 2 * PX)).toFixed(1) + ' 0)');
  }

  /* ---------- one clock for the playhead and every 8 s video ---------- */
  var playing = !reduce, t0 = performance.now(), tHold = 0, inView = false, raf = 0;
  function now() { return playing ? ((performance.now() - t0) / 1000) % DUR : tHold; }
  function restartClock() { t0 = performance.now(); tHold = 0; }
  function setPlayIcon() {
    elPlay.innerHTML = playing ? ICON_PAUSE : ICON_PLAY;
    elPlay.setAttribute('aria-label', playing ? 'Pause the recording' : 'Play the recording');
  }
  // The first playing 8 s clip on screen is the master: the playhead follows it, so nothing
  // has to seek in the normal case. Other 8 s clips are nudged to it, at most once a second.
  function sync() {
    var master = null, run = playing && inView, stamp = performance.now();
    Array.prototype.forEach.call(root.querySelectorAll('video'), function (v) {
      var shown = v.offsetParent !== null;
      if (!run || !shown) { if (!v.paused) v.pause(); return; }
      if (v.paused) v.play().catch(function () {});
      if (!v.hasAttribute('data-sync') || v.readyState < 2) return;
      if (!master) { master = v; return; }
      var d = Math.abs(v.currentTime - master.currentTime); d = Math.min(d, DUR - d);
      if (d > 0.3 && !v.seeking && stamp - (v._nudged || 0) > 1000) { v._nudged = stamp; v.currentTime = master.currentTime; }
    });
    if (master && run) t0 = stamp - master.currentTime * 1000;   // keep the fallback clock aligned
    return master && run ? master.currentTime : now();
  }
  function frame() {
    setPlayhead(sync());
    raf = inView ? requestAnimationFrame(frame) : 0;
  }
  elPlay.addEventListener('click', function () {
    if (playing) { tHold = now(); playing = false; }
    else { t0 = performance.now() - tHold * 1000; playing = true; }
    setPlayIcon();
    if (!raf) frame();
    if (!playing) sync();
  });
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        inView = e.isIntersecting;
        if (inView && !raf) frame();
        if (!inView) sync();
      });
    }, { threshold: 0.15 }).observe(root);
  } else { inView = true; }

  /* ---------- rendering ---------- */
  function render() {
    elScore.textContent = score();
    renderTabs();
    var summary = S.view === 4;
    elBody.classList.toggle('sum', summary);
    elImu.hidden = summary;
    if (summary) { renderSummary(); }
    else {
      var id = S.order[S.view], s = byId[id];
      elTitle.textContent = 'Recording ' + LET[S.view];
      drawPlot(s);
      renderHint(id);
      if (solved(id)) renderAnswer(id); else renderStep(id);
    }
    setPlayIcon();
    if (!raf) frame();
  }

  function renderTabs() {
    elSigs.textContent = '';
    S.order.forEach(function (id, i) {
      var b = document.createElement('button');
      b.type = 'button'; b.className = 'qz-sig';
      b.disabled = i > S.cur;
      b.setAttribute('aria-current', String(i === S.view));
      b.innerHTML = LET[i] + '<span class="qz-pips" aria-hidden="true">' + S.res[id].map(function (r) {
        return '<i class="' + (r === true ? 'ok' : r === false ? 'no' : '') + '"></i>';
      }).join('') + '</span>';
      b.setAttribute('aria-label', 'Recording ' + LET[i] + (solved(id) ? ', solved' : i === S.cur ? ', current' : ', locked'));
      b.addEventListener('click', function () { S.view = i; render(); });
      elSigs.appendChild(b);
    });
    if (S.cur === 4) {
      var r = document.createElement('button');
      r.type = 'button'; r.className = 'qz-sig'; r.textContent = 'Score';
      r.setAttribute('aria-current', String(S.view === 4));
      r.addEventListener('click', function () { S.view = 4; render(); });
      elSigs.appendChild(r);
    }
  }

  function renderHint(id) {
    elHint.innerHTML = '';
    if (solved(id)) return;
    if (S.hint[id]) { elHint.innerHTML = '<p class="qz-hint"><b>Hint:</b> ' + HINT[id] + '</p>'; return; }
    var b = document.createElement('button');
    b.type = 'button'; b.className = 'qz-hintbtn'; b.textContent = 'Need a hint?';
    b.addEventListener('click', function () { S.hint[id] = true; renderHint(id); });
    elHint.appendChild(b);
  }

  function stepsHtml(step) {
    return '<ol class="qz-steps">' + STEPS.map(function (st, i) {
      return '<li class="' + (i < step ? 'done' : i === step ? 'on' : '') + '"><i>' + (i < step ? '✓' : i + 1) + '</i><span>' + st.label + '</span></li>';
    }).join('') + '</ol>';
  }

  // what this recording's earlier steps already settled, kept in view while answering the next one
  function knownHtml(id) {
    if (S.step === 0) return '';
    var s = byId[id];
    return '<div class="qz-known' + (S.step > 1 ? ' two' : '') + '" role="group" aria-label="Answers so far">' +
      '<figure class="qz-kv"><video data-sync muted loop playsinline preload="auto" disablepictureinpicture poster="' + BASE + id + '/motion.jpg" src="' + BASE + id + '/motion.mp4" aria-label="Motion: ' + esc(SHORT[id]) + '"></video><figcaption>Motion</figcaption></figure>' +
      (S.step > 1 ? '<div class="qz-kt"><span>Description</span><p>' + esc(s.text) + '</p></div>' : '') +
    '</div>';
  }

  function renderStep(id) {
    var st = STEPS[S.step], k = st.k;
    elPanel.innerHTML = '<div class="qz-head">' + stepsHtml(S.step) + '<h3 class="qz-q">' + st.q + '</h3>' + knownHtml(id) + '</div>' +
      '<div class="qz-opts ' + (k === 'text' ? 'txt' : k === 'object' ? 'vid obj' : 'vid') + '"></div>' +
      '<div class="qz-foot"><p class="qz-fb" aria-live="polite"></p><button class="qz-next" type="button" hidden></button></div>';
    var box = elPanel.querySelector('.qz-opts');
    S.cols[k].forEach(function (oid, i) {
      var o = byId[oid], b = document.createElement('button');
      b.type = 'button';
      b.className = 'qz-opt' + (k === 'text' ? ' txt' : '');
      b.dataset.opt = oid;
      var html = '';
      if (k === 'motion') {
        html = '<video data-sync muted loop playsinline preload="none" disablepictureinpicture poster="' + BASE + oid + '/motion.jpg" src="' + BASE + oid + '/motion.mp4"></video><span class="qz-n">' + (i + 1) + '</span>';
        b.setAttribute('aria-label', 'Motion ' + (i + 1));
      } else if (k === 'object') {
        html = '<video muted loop playsinline preload="none" disablepictureinpicture poster="' + BASE + oid + '/object.jpg" src="' + BASE + oid + '/object.mp4"></video><span class="qz-n">' + (i + 1) + '</span><span class="qz-name">' + NAME[o.object] + '</span>';
        b.setAttribute('aria-label', 'Object ' + (i + 1) + ': ' + NAME[o.object]);
      } else {
        html = '<span class="qz-n">' + (i + 1) + '</span><span>' + esc(o.text) + '</span>';
      }
      var usedBy = S.used[k][oid];
      if (usedBy !== undefined) {
        b.disabled = true; b.classList.add('used');
        html += '<span class="qz-usedby">' + LET[usedBy] + '</span>';
      }
      b.innerHTML = html;
      b.addEventListener('click', function () { pick(id, oid); });
      box.appendChild(b);
    });
    if (S.picked) reveal(id);
  }

  // one pick per step: record it, show the right answer, then wait for Next
  function pick(id, oid) {
    if (S.picked) return;
    S.picked = oid;
    S.res[id][S.step] = oid === id;
    S.used[STEPS[S.step].k][id] = S.view;
    elScore.textContent = score();
    renderTabs();
    reveal(id, true);
  }

  function reveal(id, fresh) {
    var oid = S.picked, right = oid === id, last = S.step === STEPS.length - 1;
    Array.prototype.forEach.call(elPanel.querySelectorAll('.qz-opt'), function (o) {
      var v = o.dataset.opt;
      o.disabled = true;
      if (v === id || v === oid) {
        o.classList.remove('used');
        var u = o.querySelector('.qz-usedby'); if (u) u.remove();
        o.classList.add(v === id ? 'ok' : 'no');
        if (v !== id && !fresh) o.classList.add('still');
        o.insertAdjacentHTML('beforeend', '<span class="qz-badge" aria-hidden="true">' + (v === id ? '✓' : '✕') + '</span>');
      } else if (!o.classList.contains('used')) o.classList.add('dim');
    });
    var good = Array.prototype.findIndex.call(elPanel.querySelectorAll('.qz-opt'), function (o) { return o.dataset.opt === id; });
    elPanel.querySelector('.qz-fb').textContent = right ? 'Right.' : 'Wrong. The answer was option ' + (good + 1) + '.';
    if (!right && !S.hint[id]) { S.hint[id] = true; renderHint(id); }
    var nx = elPanel.querySelector('.qz-next');
    nx.textContent = last ? 'See the answer ›' : 'Next: ' + STEPS[S.step + 1].label.toLowerCase() + ' ›';
    nx.hidden = false;
    nx.addEventListener('click', function () { S.step++; S.picked = null; render(); });
    if (fresh) nx.focus({ preventScroll: true });
  }

  function renderAnswer(id) {
    var s = byId[id], i = S.order.indexOf(id), r = S.res[id];
    var rights = r.filter(function (x) { return x === true; }).length;
    var last = S.cur === 3 && S.view === 3, reviewing = S.view < S.cur;
    var nextLabel = reviewing ? (S.cur === 4 ? 'Back to your score ›' : 'Back to recording ' + LET[S.cur] + ' ›') : last ? 'See your score ›' : 'Next recording ›';
    elPanel.innerHTML =
      '<div class="qz-ans">' +
        '<video data-sync muted loop playsinline preload="auto" disablepictureinpicture poster="' + BASE + id + '/answer.jpg" src="' + BASE + id + '/answer.mp4" aria-label="The answer: ' + esc(SHORT[id]) + ', with the ' + esc(s.object) + ' and the three sensors."></video>' +
        '<div>' +
          '<h4>Recording ' + LET[i] + ' · ' + rights + ' of 3 right</h4>' +
          '<p class="qz-cap">' + esc(s.text) + '</p>' +
          '<dl><dt>Object</dt><dd>' + NAME[s.object] + '</dd></dl>' +
          '<div class="qz-legend">' + D.sensors.map(function (n, k) { return '<span><i style="background:' + COLORS[k] + '"></i>' + DEVICE[k].charAt(0).toUpperCase() + DEVICE[k].slice(1) + ', ' + n.toLowerCase() + '</span>'; }).join('') + '</div>' +
          '<button class="qz-next" type="button">' + nextLabel + '</button>' +
        '</div>' +
      '</div>';
    elPanel.querySelector('.qz-next').addEventListener('click', function () {
      if (reviewing) { S.view = S.cur; }
      else { S.cur++; S.step = 0; S.view = S.cur; restartClock(); }
      render();
      root.scrollIntoView({ block: 'nearest', behavior: reduce ? 'auto' : 'smooth' });
    });
  }

  function renderSummary() {
    var n = score();
    var msg = n === 12 ? 'A perfect read. You matched every motion, description and object.'
      : n >= 9 ? 'A sharp eye for acceleration. Only a few slipped past you.'
      : n >= 5 ? 'Not bad for squiggly lines. The hints are where the clues live.'
      : 'Reading raw IMU is hard, which is the point.';
    elPanel.innerHTML =
      '<div class="qz-sum">' +
        '<span class="big">' + n + '/12</span>' +
        '<p>' + msg + ' <b>IMU4D reads all three from the IMU signal alone, in one model.</b></p>' +
        '<div class="qz-grid">' + S.order.map(function (id, i) {
          return '<figure><video data-sync muted loop playsinline preload="auto" disablepictureinpicture poster="' + BASE + id + '/answer.jpg" src="' + BASE + id + '/answer.mp4"></video><figcaption>' + LET[i] + ' · ' + SHORT[id] + '</figcaption></figure>';
        }).join('') + '</div>' +
        '<button class="qz-next" type="button">Play again</button><a class="qz-sec" href="#loop">See how IMU4D does it</a>' +
      '</div>';
    elPanel.querySelector('.qz-next').addEventListener('click', reset);
  }

  /* number keys pick an option */
  root.addEventListener('keydown', function (e) {
    if (e.altKey || e.ctrlKey || e.metaKey || !/^[1-4]$/.test(e.key)) return;
    var opts = elPanel.querySelectorAll('.qz-opt');
    var b = opts[Number(e.key) - 1];
    if (b && !b.disabled) { e.preventDefault(); b.click(); b.focus(); }
  });

  reset();
})();
