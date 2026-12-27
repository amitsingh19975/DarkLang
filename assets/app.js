(function () {
  'use strict';

  // ---- Theme Toggle ----
  var themeBtn = document.getElementById('theme-toggle');
  if (themeBtn) {
    themeBtn.addEventListener('click', function () {
      var cur = document.documentElement.getAttribute('data-theme') || 'dark';
      var next = cur === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      try { localStorage.setItem('dark-doc-theme', next); } catch (_) {}
    });
  }

  // ---- Mobile Sidebar Drawer ----
  var menuBtn = document.getElementById('menu-toggle');
  var sidebar = document.getElementById('sidebar');
  var backdrop = document.getElementById('sidebar-backdrop');
  function setSidebar(open) {
    if (!sidebar || !backdrop) return;
    sidebar.classList.toggle('is-open', open);
    backdrop.classList.toggle('is-open', open);
  }
  if (menuBtn) menuBtn.addEventListener('click', function () { setSidebar(!sidebar.classList.contains('is-open')); });
  if (backdrop) backdrop.addEventListener('click', function () { setSidebar(false); });

  // ---- Command-Palette Search (Cmd+K / Ctrl+K / '/') ----
  var modal = document.getElementById('search-modal');
  var openBtn = document.getElementById('search-open');
  var closeBtn = document.getElementById('search-close');
  var input = document.getElementById('search-input');
  var resultsEl = document.getElementById('search-results');
  var emptyEl = document.getElementById('search-empty');
  var INDEX = Array.isArray(window.DARK_DOC_INDEX) ? window.DARK_DOC_INDEX : [];
  var ROOT_PREFIX = (document.body && document.body.getAttribute('data-root')) || '';
  var selectedIdx = 0;
  var currentMatches = [];

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function highlight(text, q) {
    if (!q) return escapeHtml(text);
    var lower = text.toLowerCase();
    var idx = lower.indexOf(q);
    if (idx < 0) return escapeHtml(text);
    return (
      escapeHtml(text.slice(0, idx)) +
      '<mark>' + escapeHtml(text.slice(idx, idx + q.length)) + '</mark>' +
      escapeHtml(text.slice(idx + q.length))
    );
  }

  function scoreItem(item, q) {
    var name = item.name.toLowerCase();
    var shortName = name.split('.').pop() || name;
    var sum = (item.summary || '').toLowerCase();
    if (shortName === q) return 100;
    if (shortName.startsWith(q)) return 85;
    if (name === q) return 80;
    if (name.includes(q)) return 60;
    if (sum.includes(q)) return 25;
    return 0;
  }

  function renderResults(query) {
    if (!resultsEl || !emptyEl) return;
    var q = query.trim().toLowerCase();
    if (!q) {
      currentMatches = INDEX.filter(function (x) { return x.kind === 'module'; }).slice(0, 12);
    } else {
      currentMatches = INDEX
        .map(function (item) { return { item: item, score: scoreItem(item, q) }; })
        .filter(function (x) { return x.score > 0; })
        .sort(function (a, b) { return b.score - a.score || a.item.name.length - b.item.name.length; })
        .slice(0, 24)
        .map(function (x) { return x.item; });
    }
    selectedIdx = 0;
    resultsEl.innerHTML = '';
    emptyEl.hidden = currentMatches.length > 0;

    currentMatches.forEach(function (item, idx) {
      var li = document.createElement('li');
      var a = document.createElement('a');
      a.className = 'search-result-link' + (idx === 0 ? ' is-selected' : '');
      a.href = ROOT_PREFIX + item.href;
      a.innerHTML =
        '<div class="search-result-top">' +
          '<span class="kind" data-kind="' + escapeHtml(item.kind) + '">' + escapeHtml(item.kind) + '</span>' +
          '<span class="search-result-name">' + highlight(item.name, q) + '</span>' +
        '</div>' +
        (item.summary ? '<span class="search-result-summary">' + escapeHtml(item.summary) + '</span>' : '');
      a.addEventListener('click', function () { closeSearch(); });
      li.appendChild(a);
      resultsEl.appendChild(li);
    });
  }

  function updateSelection(next) {
    if (!resultsEl || currentMatches.length === 0) return;
    selectedIdx = (next + currentMatches.length) % currentMatches.length;
    var links = resultsEl.querySelectorAll('.search-result-link');
    links.forEach(function (el, i) {
      el.classList.toggle('is-selected', i === selectedIdx);
      if (i === selectedIdx) el.scrollIntoView({ block: 'nearest' });
    });
  }

  function openSearch() {
    if (!modal || !input) return;
    modal.hidden = false;
    input.value = '';
    renderResults('');
    setTimeout(function () { input.focus(); }, 10);
  }

  function closeSearch() {
    if (!modal) return;
    modal.hidden = true;
  }

  if (openBtn) openBtn.addEventListener('click', openSearch);
  if (closeBtn) closeBtn.addEventListener('click', closeSearch);
  if (modal) {
    modal.addEventListener('click', function (e) {
      if (e.target === modal) closeSearch();
    });
  }
  if (input) {
    input.addEventListener('input', function () { renderResults(input.value); });
    input.addEventListener('keydown', function (e) {
      if (e.key === 'ArrowDown') { e.preventDefault(); updateSelection(selectedIdx + 1); }
      else if (e.key === 'ArrowUp') { e.preventDefault(); updateSelection(selectedIdx - 1); }
      else if (e.key === 'Enter' && currentMatches[selectedIdx]) {
        e.preventDefault();
        window.location.href = ROOT_PREFIX + currentMatches[selectedIdx].href;
        closeSearch();
      } else if (e.key === 'Escape') {
        closeSearch();
      }
    });
  }

  document.addEventListener('keydown', function (e) {
    var tag = (e.target && e.target.tagName) || '';
    var editing = tag === 'INPUT' || tag === 'TEXTAREA' || (e.target && e.target.isContentEditable);
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      if (modal && !modal.hidden) closeSearch(); else openSearch();
    } else if (e.key === '/' && !editing && modal && modal.hidden) {
      e.preventDefault();
      openSearch();
    } else if (e.key === 'Escape' && modal && !modal.hidden) {
      closeSearch();
    }
  });

  // ---- Copy Code Buttons ----
  document.querySelectorAll('.copy-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var wrap = btn.closest('.code-wrap');
      var code = wrap && wrap.querySelector('code');
      if (!code || !navigator.clipboard) return;
      navigator.clipboard.writeText(code.textContent || '').then(function () {
        var prev = btn.textContent;
        btn.textContent = 'Copied';
        setTimeout(function () { btn.textContent = prev; }, 1400);
      }).catch(function () {});
    });
  });

  // ---- Scroll Active Left-Sidebar Item into View ----
  var activeNav = sidebar && sidebar.querySelector('.nav-link.is-active');
  if (activeNav && sidebar) {
    var navRect = activeNav.getBoundingClientRect();
    var sbRect = sidebar.getBoundingClientRect();
    if (navRect.top < sbRect.top + 16 || navRect.bottom > sbRect.bottom - 16) {
      sidebar.scrollTop += (navRect.top - sbRect.top) - sbRect.height * 0.35;
    }
  }

  // ---- Scroll-Spy for "On This Page" TOC or Type Sidebar Outline ----
  var tocEl = document.querySelector('.toc');
  var tocLinks = Array.prototype.slice.call(document.querySelectorAll('.toc-link'));
  var spyContainer = tocEl;
  if (tocLinks.length === 0) {
    tocLinks = Array.prototype.slice.call(document.querySelectorAll('.type-nav-link'));
    spyContainer = sidebar;
  }
  if (tocLinks.length > 0) {
    var targets = tocLinks
      .map(function (link) {
        var id = (link.getAttribute('href') || '').replace(/^#/, '');
        return { link: link, el: document.getElementById(id) };
      })
      .filter(function (x) { return !!x.el; });

    var lastActive = null;
    function onScroll() {
      var active = targets[0];
      var atBottom = (window.innerHeight + window.scrollY) >= (document.documentElement.scrollHeight - 6);
      if (atBottom && targets.length > 0) {
        active = targets[targets.length - 1];
      } else {
        var threshold = 115;
        for (var i = 0; i < targets.length; i++) {
          if (targets[i].el.getBoundingClientRect().top <= threshold) {
            active = targets[i];
          }
        }
      }
      if (active === lastActive) return;
      lastActive = active;
      tocLinks.forEach(function (l) { l.classList.remove('is-active'); });
      if (active) {
        active.link.classList.add('is-active');
        if (spyContainer) {
          var lRect = active.link.getBoundingClientRect();
          var tRect = spyContainer.getBoundingClientRect();
          if (lRect.top < tRect.top + 28 || lRect.bottom > tRect.bottom - 28) {
            spyContainer.scrollTop += (lRect.top - tRect.top) - tRect.height * 0.35;
          }
        }
      }
    }
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
  }
})();
