(function () {
  'use strict';

  var data = window.DARK_SRC_FILE;
  var viewport = document.getElementById('src-viewport');
  var spacer = document.getElementById('src-spacer');
  var win = document.getElementById('src-window');
  var countEl = document.getElementById('src-line-count');
  var rangePill = document.getElementById('src-range-pill');
  var gotoForm = document.getElementById('goto-line-form');
  var gotoInput = document.getElementById('goto-line-input');
  var copyLinkBtn = document.getElementById('copy-link-btn');

  if (!data || !Array.isArray(data.lines) || !viewport || !spacer || !win) return;

  var lines = data.lines;
  var total = lines.length;
  var ROW_H = 22;
  var OVERSCAN = 24;

  var rangeStart = null;
  var rangeEnd = null;
  var renderedStart = -1;
  var renderedEnd = -1;
  var rafPending = false;

  if (countEl) {
    countEl.textContent = total + (total === 1 ? ' line' : ' lines');
  }
  if (gotoInput) {
    gotoInput.max = String(total);
  }

  spacer.style.height = (total * ROW_H + 40) + 'px';

  function parseHash() {
    var h = (window.location.hash || '').replace(/^#/, '');
    var m = /^L(\d+)(?:-L?(\d+))?$/i.exec(h);
    if (!m) {
      rangeStart = null;
      rangeEnd = null;
      return;
    }
    var a = Math.max(1, Math.min(total, parseInt(m[1], 10)));
    var b = m[2] ? Math.max(1, Math.min(total, parseInt(m[2], 10))) : a;
    rangeStart = Math.min(a, b);
    rangeEnd = Math.max(a, b);
  }

  function updateRangePill() {
    if (!rangePill) return;
    if (rangeStart == null) {
      rangePill.hidden = true;
      return;
    }
    rangePill.hidden = false;
    rangePill.textContent = rangeEnd && rangeEnd !== rangeStart
      ? 'L' + rangeStart + '–L' + rangeEnd
      : 'L' + rangeStart;
  }

  function isHighlighted(lineNum) {
    return rangeStart != null && lineNum >= rangeStart && lineNum <= rangeEnd;
  }

  function renderWindow(force) {
    var scrollTop = viewport.scrollTop;
    var viewH = viewport.clientHeight || 640;
    var first = Math.max(0, Math.floor(scrollTop / ROW_H) - OVERSCAN);
    var last = Math.min(total - 1, Math.ceil((scrollTop + viewH) / ROW_H) + OVERSCAN);

    if (!force && first === renderedStart && last === renderedEnd) return;
    renderedStart = first;
    renderedEnd = last;

    win.style.transform = 'translateY(' + (first * ROW_H) + 'px)';

    var frag = document.createDocumentFragment();
    for (var i = first; i <= last; i++) {
      var lineNum = i + 1;
      var row = document.createElement('div');
      row.className = 'src-row' + (isHighlighted(lineNum) ? ' is-highlighted' : '');
      row.setAttribute('data-line', String(lineNum));

      var ln = document.createElement('a');
      ln.className = 'src-ln';
      ln.href = '#L' + lineNum;
      ln.textContent = String(lineNum);
      ln.setAttribute('data-line', String(lineNum));

      var code = document.createElement('span');
      code.className = 'src-code';
      code.innerHTML = lines[i] || ' ';

      row.appendChild(ln);
      row.appendChild(code);
      frag.appendChild(row);
    }
    win.innerHTML = '';
    win.appendChild(frag);
  }

  function scrollToLine(lineNum) {
    var clamped = Math.max(1, Math.min(total, lineNum));
    var viewH = viewport.clientHeight || 640;
    var targetTop = Math.max(0, (clamped - 1) * ROW_H - Math.floor(viewH * 0.25));
    viewport.scrollTop = targetTop;
    renderWindow(true);
  }

  function applyHash(shouldScroll) {
    parseHash();
    updateRangePill();
    if (shouldScroll && rangeStart != null) {
      scrollToLine(rangeStart);
    } else {
      renderWindow(true);
    }
  }

  viewport.addEventListener('scroll', function () {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(function () {
      rafPending = false;
      renderWindow(false);
    });
  }, { passive: true });

  window.addEventListener('resize', function () { renderWindow(true); });
  window.addEventListener('hashchange', function () { applyHash(true); });

  win.addEventListener('click', function (e) {
    var a = e.target && e.target.closest ? e.target.closest('.src-ln') : null;
    if (!a) return;
    e.preventDefault();
    var num = parseInt(a.getAttribute('data-line'), 10);
    if (!num) return;
    if (e.shiftKey && rangeStart != null) {
      var lo = Math.min(rangeStart, num);
      var hi = Math.max(rangeStart, num);
      rangeStart = lo;
      rangeEnd = hi;
      history.replaceState(null, '', lo === hi ? '#L' + lo : '#L' + lo + '-L' + hi);
    } else {
      rangeStart = num;
      rangeEnd = num;
      history.replaceState(null, '', '#L' + num);
    }
    updateRangePill();
    renderWindow(true);
  });

  if (gotoForm && gotoInput) {
    gotoForm.addEventListener('submit', function (e) {
      e.preventDefault();
      var num = parseInt(gotoInput.value, 10);
      if (!num || num < 1) return;
      num = Math.min(total, num);
      rangeStart = num;
      rangeEnd = num;
      history.replaceState(null, '', '#L' + num);
      updateRangePill();
      scrollToLine(num);
      gotoInput.blur();
    });
  }

  document.addEventListener('keydown', function (e) {
    var tag = (e.target && e.target.tagName) || '';
    var editing = tag === 'INPUT' || tag === 'TEXTAREA' || (e.target && e.target.isContentEditable);
    if (!editing && !e.metaKey && !e.ctrlKey && e.key.toLowerCase() === 'g' && gotoInput) {
      e.preventDefault();
      gotoInput.focus();
      gotoInput.select();
    }
  });

  if (copyLinkBtn) {
    copyLinkBtn.addEventListener('click', function () {
      if (!navigator.clipboard) return;
      navigator.clipboard.writeText(window.location.href).then(function () {
        var prev = copyLinkBtn.textContent;
        copyLinkBtn.textContent = 'Copied';
        setTimeout(function () { copyLinkBtn.textContent = prev; }, 1400);
      }).catch(function () {});
    });
  }

  applyHash(true);
})();
