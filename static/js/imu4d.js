/* IMU4D project page: reveal, nav, hero, highlights, charts, toggles, tabs, FAQ, film. */
(function () {
  'use strict';
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var phone = window.matchMedia('(max-width: 734px)');
  var PAUSE = 'M4 2.5h3.4v13H4zM10.6 2.5H14v13h-3.4z';
  var PLAY = 'M5 2.5v13l11-6.5z';
  function setIcon(btn, playing) {
    var p = btn.querySelector('path');
    if (p) p.setAttribute('d', playing ? PAUSE : PLAY);
    btn.setAttribute('aria-label', (playing ? 'Pause' : 'Play') + (btn.dataset.what ? ' ' + btn.dataset.what : ' the video'));
  }
  function io(cb, opts) { return 'IntersectionObserver' in window ? new IntersectionObserver(cb, opts) : null; }

  /* ---------- reveal ---------- */
  var rvObs = io(function (es) {
    es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add('in'); rvObs.unobserve(e.target); } });
  }, { rootMargin: '0px 0px -8% 0px' });
  $$('.rv, .cx').forEach(function (el) { rvObs ? rvObs.observe(el) : el.classList.add('in'); });

  /* ---------- nav explore menu ---------- */
  var exBtn = $('#exploreBtn'), exMenu = $('#exploreMenu');
  function menu(open) { exMenu.hidden = !open; exBtn.setAttribute('aria-expanded', String(open)); }
  exBtn.addEventListener('click', function (e) { e.stopPropagation(); menu(exMenu.hidden); });
  exMenu.addEventListener('click', function (e) { if (e.target.closest('a')) menu(false); });
  document.addEventListener('click', function (e) { if (!exMenu.hidden && !e.target.closest('.explore')) menu(false); });
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape' && !exMenu.hidden) { menu(false); exBtn.focus(); } });

  /* ---------- hero: filmstrip scrolling right to left ---------- */
  (function () {
    var reel = $('#heroMedia'), track = $('#reelTrack');
    if (!reel || !track) return;
    // a second copy of the tiles makes the loop seamless (the track moves by exactly half its width)
    $$('.reel-tile', track).forEach(function (t) { track.appendChild(t.cloneNode(true)); });
    var vids = $$('video', track), inView = true, seen = new Map();
    vids.forEach(function (v) { v.src = v.dataset.src; v.preload = 'auto'; });
    function speed() {
      var px = track.scrollWidth / 2;
      track.style.setProperty('--reel-dur', Math.round(px / (phone.matches ? 32 : 44)) + 's');
    }
    speed();
    window.addEventListener('resize', speed);
    function running() { return inView && !reduce; }
    function sync() {
      reel.classList.toggle('paused', !running());
      vids.forEach(function (v) {
        if (running() && seen.get(v) !== false) v.play().catch(function () {});
        else v.pause();
      });
    }
    if (reduce) reel.classList.add('static');
    // decode only the tiles that are on screen
    var vObs = io(function (es) {
      es.forEach(function (e) {
        seen.set(e.target, e.isIntersecting);
        if (e.isIntersecting && running()) e.target.play().catch(function () {});
        else if (!e.isIntersecting) e.target.pause();
      });
    }, { rootMargin: '0px 120px 0px 120px' });
    if (vObs) vids.forEach(function (v) { vObs.observe(v); });
    var rObs = io(function (es) { es.forEach(function (e) { inView = e.isIntersecting; sync(); }); });
    if (rObs) rObs.observe(reel);
    sync();
  })();

  /* ---------- highlights carousel ---------- */
  (function () {
    var track = $('#hlTrack'); if (!track) return;
    var cards = $$('.hcard', track), pager = $('#hlPager'), playBtn = $('#hlPlay');
    var vids = cards.map(function (c) { return $('video', c); });
    var cur = 0, auto = !reduce, inView = false, raf = 0;
    playBtn.dataset.what = 'highlights';
    var dots = cards.map(function (c, i) {
      var b = document.createElement('button');
      b.type = 'button'; b.className = 'dot'; b.setAttribute('aria-label', 'Highlight ' + (i + 1));
      b.innerHTML = '<i></i>';
      b.addEventListener('click', function () { go(i, true); });
      pager.appendChild(b); return b;
    });
    function load(v) { if (!v.src) { v.src = v.dataset.src; v.preload = 'auto'; } }
    function tick() {
      var v = vids[cur];
      dots[cur].style.setProperty('--p', v.duration ? (v.currentTime / v.duration).toFixed(4) : 0);
      raf = requestAnimationFrame(tick);
    }
    function playCur() {
      var v = vids[cur]; load(v);
      if (auto && inView) v.play().catch(function () {});
      cancelAnimationFrame(raf); raf = requestAnimationFrame(tick);
    }
    function mark(i) {
      dots.forEach(function (d, k) { d.classList.toggle('on', k === i); if (k !== i) d.style.setProperty('--p', 0); d.setAttribute('aria-current', k === i ? 'true' : 'false'); });
    }
    function go(i, scroll) {
      i = (i + cards.length) % cards.length;
      if (i !== cur) { vids[cur].pause(); vids[cur].currentTime = 0; }
      cur = i; mark(i);
      if (scroll) track.scrollTo({ left: cards[i].offsetLeft - track.firstElementChild.offsetLeft, behavior: reduce ? 'auto' : 'smooth' });
      if (vids[(i + 1) % cards.length]) load(vids[(i + 1) % cards.length]);
      playCur();
    }
    vids.forEach(function (v, i) {
      v.addEventListener('ended', function () { if (i === cur) { if (auto) go(cur + 1, true); } });
    });
    var st;
    track.addEventListener('scroll', function () {
      clearTimeout(st);
      st = setTimeout(function () {
        var x = track.scrollLeft, best = 0, bd = Infinity;
        cards.forEach(function (c, k) { var d = Math.abs(c.offsetLeft - track.firstElementChild.offsetLeft - x); if (d < bd) { bd = d; best = k; } });
        if (best !== cur) go(best, false);
      }, 120);
    }, { passive: true });
    playBtn.addEventListener('click', function () {
      auto = !auto; setIcon(playBtn, auto);
      if (auto) playCur(); else vids[cur].pause();
    });
    setIcon(playBtn, auto);
    var o = io(function (es) {
      es.forEach(function (e) { inView = e.isIntersecting; if (inView) playCur(); else { vids[cur].pause(); cancelAnimationFrame(raf); } });
    }, { threshold: 0.35 });
    mark(0);
    if (o) o.observe(track); else { inView = true; playCur(); }
  })();

  /* ---------- carousels with arrows ---------- */
  $$('.arrows[data-for]').forEach(function (bar) {
    var track = document.getElementById(bar.dataset.for);
    var btns = $$('.arrow', bar);
    function upd() {
      btns[0].disabled = track.scrollLeft < 4;
      btns[1].disabled = track.scrollLeft + track.clientWidth > track.scrollWidth - 4;
    }
    btns.forEach(function (b) {
      b.addEventListener('click', function () {
        var step = (track.firstElementChild ? track.firstElementChild.getBoundingClientRect().width : 300) + 20;
        track.scrollBy({ left: step * Number(b.dataset.dir), behavior: reduce ? 'auto' : 'smooth' });
      });
    });
    track.addEventListener('scroll', upd, { passive: true });
    window.addEventListener('resize', upd);
    upd();
  });

  /* ---------- charts (inline SVG bars) ---------- */
  var NS = 'http://www.w3.org/2000/svg';
  function el(tag, attrs, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }
  // groups: [{label, bars:[{name, v, cls, us}]}]
  function hbars(host, groups, opt) {
    opt = opt || {};
    var W = opt.width || Math.max(320, Math.round(host.clientWidth || 1000)), labelW = opt.labelW || 0, barH = opt.barH || 26, gap = opt.gap || 8, gGap = opt.groupGap || 34;
    var nameW = opt.nameW || 120, valW = 70;
    var max = opt.max || Math.max.apply(null, groups.reduce(function (a, g) { return a.concat(g.bars.map(function (b) { return b.v; })); }, []));
    var plotX = labelW + nameW, plotW = W - plotX - valW;
    var y = 0, rows = [];
    groups.forEach(function (g, gi) {
      if (g.label) { rows.push({ t: 'g', y: y + 16, label: g.label }); y += 28; }
      g.bars.forEach(function (b) { rows.push({ t: 'b', y: y, b: b }); y += barH + gap; });
      y += gi < groups.length - 1 ? gGap - gap : 0;
    });
    var H = y;
    var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, 'aria-hidden': 'true', preserveAspectRatio: 'xMinYMin meet' });
    rows.forEach(function (r, i) {
      if (r.t === 'g') { svg.appendChild(el('text', { class: 'g', x: 0, y: r.y }, r.label)); return; }
      var w = Math.max(2, r.b.v / max * plotW);
      svg.appendChild(el('text', { x: plotX - 12, y: r.y + barH / 2 + 4.5, 'text-anchor': 'end' }, r.b.name));
      var rect = el('rect', { class: 'bar ' + (r.b.cls || 'b0'), x: plotX, y: r.y, width: w, height: barH, rx: 6 });
      rect.style.transitionDelay = (i * 0.05).toFixed(2) + 's';
      svg.appendChild(rect);
      svg.appendChild(el('text', { class: 'v' + (r.b.us ? ' us' : ''), x: plotX + w + 10, y: r.y + barH / 2 + 4.5 }, r.b.label || r.b.v.toFixed(2)));
    });
    host.appendChild(svg);
  }
  // grouped vertical bars: groups [{label, bars:[{v, cls, us}]}], opt {max, ticks, height}
  function fmtV(v, d) { var f = Math.pow(10, d); return (Math.round(v * f + 1e-6) / f).toFixed(d); }
  function vbars(host, groups, opt) {
    var W = Math.max(opt.minWidth || 240, Math.round(host.clientWidth || 600)), narrow = W < 460;
    var H = opt.height || (narrow ? 260 : 330), padL = 30, padR = 4, padT = 22, padB = opt.padB || 34;
    var max = opt.max, plotW = W - padL - padR, plotH = H - padT - padB, base = padT + plotH;
    var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, 'aria-hidden': 'true' });
    (opt.ticks || []).forEach(function (t) {
      var y = base - t / max * plotH;
      svg.appendChild(el('line', { class: t ? 'gl' : 'ax', x1: padL, x2: W - padR, y1: y, y2: y }));
      svg.appendChild(el('text', { x: padL - 8, y: y + 4, 'text-anchor': 'end' }, t));
    });
    var gw = plotW / groups.length, gap = narrow ? 4 : 8;
    var n = Math.max.apply(null, groups.map(function (g) { return g.bars.length; }));
    var bw = Math.min(narrow ? 30 : 48, (gw * 0.82 - gap * (n - 1)) / n);
    groups.forEach(function (g, gi) {
      var m = g.bars.length, x0 = padL + gw * gi + (gw - (bw * m + gap * (m - 1))) / 2;
      g.bars.forEach(function (b, bi) {
        var h = Math.max(2, b.v / max * plotH), x = x0 + bi * (bw + gap);
        var rect = el('rect', { class: 'vbar ' + (b.cls || 'b0'), x: x, y: base - h, width: bw, height: h, rx: 5 });
        rect.style.transitionDelay = ((gi * n + bi) * 0.05).toFixed(2) + 's';
        svg.appendChild(rect);
        svg.appendChild(el('text', { class: 'v' + (b.us ? ' us' : ''), x: x + bw / 2, y: base - h - 7, 'text-anchor': 'middle' }, fmtV(b.v, opt.decimals == null ? 1 : opt.decimals)));
      });
      // a label with \n becomes two lines; the first line sits where a one-line label would
      var gx = padL + gw * gi + gw / 2, gl = el('text', { class: 'g', x: gx, y: base + 24, 'text-anchor': 'middle' });
      String(g.label).split('\n').forEach(function (line, li) { gl.appendChild(el('tspan', { x: gx, dy: li ? 16 : 0 }, line)); });
      svg.appendChild(gl);
    });
    host.appendChild(svg);
  }
  var real = $('#chartReal');
  if (real) {
    var mk = function (a, b, c) { return [{ v: a, cls: 'b0' }, { v: b, cls: 'b1' }, { v: c, cls: 'b2', us: true }]; };
    var drawReal = function () {
      real.textContent = '';
      vbars(real, [
        { label: 'DIP-IMU', bars: mk(64.25, 62.91, 47.31) },
        { label: 'IMUPoser', bars: mk(66.86, 61.96, 42.45) },
        { label: 'IMU4D-Real', bars: mk(94.83, 87.46, 37.12) }
      ], { max: 100, ticks: [0, 25, 50, 75, 100] });
    };
    drawReal();
    var lastW = real.clientWidth, rt;
    window.addEventListener('resize', function () {
      clearTimeout(rt);
      rt = setTimeout(function () { if (Math.abs(real.clientWidth - lastW) > 40) { lastW = real.clientWidth; drawReal(); } }, 150);
    });
  }
  // one small chart per metric; static: SUMMON, Pose2Room, IMU4D; moving: Object Pop-up, TriDi, IMU4D
  var OBJ = {
    'humoto-idr': { max: 40, ticks: [0, 20, 40], groups: [{ label: 'ID Recall (%) ↑', bars: [{ v: 14.14, cls: 'b0' }, { v: 16.16, cls: 'b1' }, { v: 36.36, cls: 'b2', us: true }] }] },
    'humoto-iou': { max: 12, ticks: [0, 6, 12], groups: [{ label: '3D-IoU (%) ↑', bars: [{ v: 1.65, cls: 'b0' }, { v: 4.61, cls: 'b1' }, { v: 10.75, cls: 'b2', us: true }] }] },
    'omomo-idr': { max: 60, ticks: [0, 30, 60], groups: [{ label: 'ID Recall (%) ↑', bars: [{ v: 40.42, cls: 'b0' }, { v: 40.42, cls: 'b1' }, { v: 54.27, cls: 'b2', us: true }] }] },
    'omomo-f1': { max: 30, ticks: [0, 15, 30], groups: [{ label: 'Tracking F1 (%) ↑', bars: [{ v: 9.73, cls: 'b0' }, { v: 13.55, cls: 'b1' }, { v: 24.35, cls: 'b2', us: true }] }] },
    'hiphi-idr': { max: 60, ticks: [0, 30, 60], groups: [{ label: 'ID Recall (%) ↑', bars: [{ v: 42.70, cls: 'b0' }, { v: 42.70, cls: 'b1' }, { v: 50.64, cls: 'b2', us: true }] }] },
    'hiphi-f1': { max: 30, ticks: [0, 15, 30], groups: [{ label: 'Tracking F1 (%) ↑', bars: [{ v: 15.33, cls: 'b0' }, { v: 16.08, cls: 'b1' }, { v: 26.85, cls: 'b2', us: true }] }] }
  };
  // "Why it works" cards (paper Tables 7, 8, 9)
  OBJ['why-joint-text'] = { max: 200, ticks: [0, 100, 200], padB: 50, groups: [
    { label: 'CIDEr ↑\nHumanML', bars: [{ v: 137.20, cls: 'b0' }, { v: 127.70, cls: 'b1' }, { v: 197.96, cls: 'b2', us: true }] }] };
  OBJ['why-joint-obj'] = { max: 12, ticks: [0, 6, 12], padB: 50, groups: [
    { label: '3D-IoU (%) ↑\nHUMOTO', bars: [{ v: 1.76, cls: 'b0' }, { v: 1.09, cls: 'b1' }, { v: 10.75, cls: 'b2', us: true }] }] };
  OBJ['why-scale'] = { max: 40, ticks: [0, 20, 40], padB: 50, groups: [
    { label: 'MPJPE (mm) ↓\nHumanML', bars: [{ v: 36.30, cls: 'b0' }, { v: 26.52, cls: 'b1' }, { v: 23.60, cls: 'b2', us: true }] }] };
  OBJ['why-scale-mte'] = { max: 120, ticks: [0, 60, 120], padB: 50, groups: [
    { label: 'MTE (mm) ↓\nHumanML', bars: [{ v: 115.20, cls: 'b0' }, { v: 67.49, cls: 'b1' }, { v: 63.55, cls: 'b2', us: true }] }] };
  OBJ['why-pretrain'] = { max: 120, ticks: [0, 60, 120], padB: 50, groups: [
    { label: 'MTE (mm) ↓\nOMOMO', bars: [{ v: 116.39, cls: 'b0' }, { v: 59.23, cls: 'b2', us: true }] }] };
  OBJ['why-pretrain-obj'] = { max: 30, ticks: [0, 15, 30], padB: 50, groups: [
    { label: 'Tracking F1 (%) ↑\nOMOMO', bars: [{ v: 14.65, cls: 'b0' }, { v: 24.35, cls: 'b2', us: true }] }] };
  var objHosts = $$('.cx[data-vchart]');
  function drawObj() {
    objHosts.forEach(function (h) {
      var c = OBJ[h.dataset.vchart]; if (!c) return;
      h.textContent = '';
      vbars(h, c.groups, { max: c.max, ticks: c.ticks, decimals: c.decimals, padB: c.padB, height: 230 + (c.padB ? c.padB - 34 : 0), minWidth: 120 });
    });
  }
  if (objHosts.length) {
    drawObj();
    var objW = objHosts[0].clientWidth, ot;
    window.addEventListener('resize', function () {
      clearTimeout(ot);
      ot = setTimeout(function () { if (Math.abs(objHosts[0].clientWidth - objW) > 30) { objW = objHosts[0].clientWidth; drawObj(); } }, 150);
    });
  }
  var small = { width: 360, nameW: 104, barH: 22, gap: 8, groupGap: 22 };
  $$('.cx[data-chart]').forEach(function (host) {
    var k = host.dataset.chart;
    if (k === 'joint') hbars(host, [{ label: '3D-IoU on HUMOTO (%)', bars: [
      { name: 'Objects alone', v: 1.76, cls: 'b0' }, { name: 'Motion → objects', v: 1.09, cls: 'b1' }, { name: 'Joint', v: 10.75, cls: 'b2', us: true }] }], small);
    if (k === 'scale') hbars(host, [{ label: 'MPJPE on HumanML (mm)', bars: [
      { name: 'GPT-2 · 355M', v: 36.30, cls: 'b0' }, { name: 'Qwen3 · 0.6B', v: 26.52, cls: 'b1' }, { name: 'Phi-1.5 · 1.3B', v: 23.60, cls: 'b2', us: true }] }], small);
    if (k === 'pretrain') hbars(host, [
      { label: 'MTE (mm), HUMOTO', bars: [{ name: 'No pretraining', v: 230.54, cls: 'b0' }, { name: 'Pretrained', v: 61.67, cls: 'b2', us: true }] },
      { label: 'OMOMO', bars: [{ name: 'No pretraining', v: 116.39, cls: 'b0' }, { name: 'Pretrained', v: 59.23, cls: 'b2', us: true }] },
      { label: 'HiPhi', bars: [{ name: 'No pretraining', v: 80.68, cls: 'b0' }, { name: 'Pretrained', v: 52.11, cls: 'b2', us: true }] }
    ], small);
  });

  /* ---------- joint vs cascade toggle ---------- */
  (function () {
    var root = $('#cmp'); if (!root) return;
    var D = {
      humanml: { mte: [48.50, 275.39], mpjpe: [14.69, 43.70], cider: [197.96, 133.15] },
      humoto: { mte: [61.67, 277.02], mpjpe: [31.41, 50.08], cider: [104.85, 88.27] },
      omomo: { mte: [59.23, 235.57], mpjpe: [31.25, 43.06], cider: [619.57, 537.99] },
      hiphi: { mte: [52.11, 228.42], mpjpe: [21.59, 43.52], cider: [186.81, 115.94] }
    };
    var f1 = function (x) { return x.toFixed(1); };
    function set(k, v) { var e = $('[data-k="' + k + '"]', root); if (e) e.textContent = v; }
    function show(b) {
      var d = D[b];
      ['mte', 'mpjpe'].forEach(function (m) {
        set(m, f1(d[m][0]));
        set(m + '0', f1(d[m][1]));
        set(m + 'R', (d[m][1] / d[m][0]).toFixed(1) + '× lower');
      });
      set('cider', f1(d.cider[0]));
      set('cider0', f1(d.cider[1]));
      set('ciderR', '+' + Math.round((d.cider[0] / d.cider[1] - 1) * 100) + '%');
    }
    $$('.seg button', root).forEach(function (btn, _, all) {
      btn.addEventListener('click', function () {
        all.forEach(function (o) { o.setAttribute('aria-pressed', String(o === btn)); });
        show(btn.dataset.b);
      });
    });
  })();

  /* ---------- dataset tabs for the comparison viewers ---------- */
  $$('.mc-root[data-tabs]').forEach(function (root) {
    var labels; try { labels = JSON.parse(root.dataset.tabs); } catch (e) { return; }
    var groups = $$('.mc-carousel', root);
    if (groups.length < 2) return;
    root.classList.add('has-tabs');
    var seg = document.createElement('div');
    seg.className = 'seg vtabs'; seg.setAttribute('role', 'group'); seg.setAttribute('aria-label', 'Dataset');
    var btns = groups.map(function (g, i) {
      var b = document.createElement('button');
      b.type = 'button';
      b.textContent = labels[i] || $('.mc-carousel-title', g).textContent.replace(/\s*\(.*\)$/, '');
      b.setAttribute('aria-pressed', String(i === 0));
      b.addEventListener('click', function () { pick(i); });
      seg.appendChild(b); return b;
    });
    function pick(i) {
      groups.forEach(function (g, k) {
        if (k !== i) { var v = $('.mc-card:not([hidden]) video', g); if (v) v.pause(); }
        g.hidden = k !== i;
      });
      btns.forEach(function (b, k) { b.setAttribute('aria-pressed', String(k === i)); });
    }
    var tb = $('.mc-toolbar', root);
    if (tb) tb.insertBefore(seg, tb.firstChild); else root.insertBefore(seg, $('.mc-samples', root));
    pick(0);
  });

  /* ---------- explore tabs ---------- */
  (function () {
    var tabs = $$('.xp-chip');
    if (!tabs.length) return;
    function sel(t, focus) {
      tabs.forEach(function (o) {
        var on = o === t, panel = document.getElementById(o.getAttribute('aria-controls'));
        o.setAttribute('aria-selected', String(on));
        o.tabIndex = on ? 0 : -1;
        if (!on) $$('video', panel).forEach(function (v) { v.pause(); });
        panel.hidden = !on;
      });
      if (focus) t.focus();
      t.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: reduce ? 'auto' : 'smooth' });
    }
    tabs.forEach(function (t, i) {
      t.addEventListener('click', function () { sel(t); });
      t.addEventListener('keydown', function (e) {
        var d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
        if (d) { e.preventDefault(); sel(tabs[(i + d + tabs.length) % tabs.length], true); }
      });
    });
  })();

  /* ---------- sticky CTA ---------- */
  (function () {
    var cta = $('#stickyCta'), side = $('#side'); if (!cta || !side) return;
    var o = io(function (es) { es.forEach(function (e) { cta.classList.toggle('show', e.isIntersecting); }); }, { rootMargin: '0px 0px -40% 0px' });
    if (o) o.observe(side); else cta.classList.add('show');
  })();

  /* ---------- FAQ expand all ---------- */
  (function () {
    var btn = $('#faqAll'), list = $$('#faqList details'); if (!btn) return;
    function sync() {
      var all = list.every(function (d) { return d.open; });
      btn.setAttribute('aria-expanded', String(all));
      btn.firstChild.nodeValue = all ? 'Collapse all ' : 'Expand all ';
    }
    btn.addEventListener('click', function () {
      var open = btn.getAttribute('aria-expanded') !== 'true';
      list.forEach(function (d) { d.open = open; });
      sync();
    });
    list.forEach(function (d) { d.addEventListener('toggle', sync); });
  })();

  /* ---------- BibTeX copy ---------- */
  (function () {
    var btn = $('#bibCopy'), pre = $('#bibText'); if (!btn) return;
    btn.addEventListener('click', function () {
      var done = function () { btn.textContent = 'Copied'; setTimeout(function () { btn.textContent = 'Copy'; }, 1600); };
      if (navigator.clipboard) navigator.clipboard.writeText(pre.textContent).then(done, function () {});
      else { var r = document.createRange(); r.selectNodeContents(pre); var s = getSelection(); s.removeAllRanges(); s.addRange(r); document.execCommand('copy'); s.removeAllRanges(); done(); }
    });
  })();

  /* ---------- film: the Video button scrolls to the inline film and starts it ---------- */
  (function () {
    var v = $('#filmV'); if (!v) return;
    $$('[data-film]').forEach(function (b) {
      b.addEventListener('click', function (e) {
        e.preventDefault();
        v.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'center' });
        v.play().catch(function () {});
      });
    });
  })();
})();
