// Gives the ticker tape a subtle "live" feel: every few seconds it jitters the
// numeric values a touch and re-colours them up/down. Purely cosmetic — the
// real numbers come from the toxicity stack's /toxicity endpoint.
(function () {
  "use strict";

  var track = document.getElementById("ticker-track");
  if (!track) return;

  function jitter() {
    var values = track.querySelectorAll(".ticker__value");
    values.forEach(function (el) {
      var raw = el.textContent.trim();
      var num = parseFloat(raw);
      if (isNaN(num)) return; // skip labels like HIGH / AVOID

      var decimals = (raw.split(".")[1] || "").length;
      var drift = (Math.random() - 0.5) * Math.max(Math.abs(num) * 0.03, 0.02);
      var next = num + drift;
      if (next < 0) next = 0;

      el.textContent = next.toFixed(decimals);
      el.classList.remove("ticker__value--up", "ticker__value--down", "ticker__value--flat");
      el.classList.add(drift > 0 ? "ticker__value--up" : "ticker__value--down");
    });
  }

  setInterval(jitter, 2600);
})();
