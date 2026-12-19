---
layout: home
title: "Bonjour — I'm Antoine"
---

<div class="hero-grid intro">
  <img class="avatar" src="/assets/img/me.jpg" alt="Antoine Gonon" width="144" height="144" loading="lazy" decoding="async">

  <div>
    <ul class="roles">
      <li>
        <div class="role">
          <span>
            Researcher @
            <a href="{{ site.links.apple_mlr }}" target="_blank" rel="noopener">Apple ML Research</a>, Paris
          </span>
          <span class="dates">Oct 2026 – present</span>
        </div>
      </li>
      <li>
        <div class="role">
          <span>
            Postdoc @
            <a href="{{ site.links.epfl }}" target="_blank" rel="noopener">EPFL</a>
            (with
            <a href="{{ site.people.boumal.url }}" target="_blank" rel="noopener">{{ site.people.boumal.name }}</a>)
          </span>
          <span class="dates">Dec 2024 – Oct 2026</span>
        </div>
      </li>
      <li>
        <div class="role">
          <span>
            PhD @
            <a href="{{ site.links.enslyon }}" target="_blank" rel="noopener">ENS Lyon</a>
            (with
            <a href="{{ site.people.gribonval.url }}" target="_blank" rel="noopener">{{ site.people.gribonval.name }}</a>,
            <a href="{{ site.people.riccietti.url }}" target="_blank" rel="noopener">{{ site.people.riccietti.name }}</a>,
            <a href="{{ site.people.brisebarre.url }}" target="_blank" rel="noopener">{{ site.people.brisebarre.name }}</a>)
          </span>
          <span class="dates">2021 – 2024</span>
        </div>
      </li>
    </ul>
    <div class="cta-row">
      <a class="btn" href="/papers/" id="btn-papers">Latest work</a>
      <a class="btn subtle" href="https://dimension-one.github.io/" target="_blank" rel="noopener" style="margin-left:8px;">
        dimension one
      </a>    
    </div>
  </div>
</div>
<div id="dynamic-sections" class="dynamic-sections" aria-live="polite"></div>

<div id="tpl-papers" hidden>
  {% include btn-papers.html %}
</div>

<script>
(function() {
  var root = document.getElementById('dynamic-sections');
  document.getElementById('btn-papers').addEventListener('click', function(e) {
    e.preventDefault();
    root.innerHTML = document.getElementById('tpl-papers').innerHTML;
    if (window.MathJax && typeof window.MathJax.typesetPromise === 'function') {
      window.MathJax.typesetPromise([root]);
    }
    root.scrollIntoView({ behavior: 'smooth', block: 'start' });
  });
})();
</script>
