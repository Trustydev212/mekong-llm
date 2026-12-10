// "Mê" — the Mekong mascot: a rounded river creature with a fin flick and cut-out eyes.
// One SVG builder for every spot it appears (intro hero, floating header badge, dialog), so
// each copy animates on its own through a state class on its wrapper (styles in app.css):
//   .is-idle (float, glance, blink), .is-thinking (bubbles), .is-talking (nods), .is-sad.
// Each copy gets its own mask id: ids are document-global and the copies must not share one.
let mascotCount = 0;
window.mascotSVG = (label = "") => {
  const m = `meEyes${++mascotCount}`;
  return `
<svg class="mascot" viewBox="0 0 24 24" role="img" aria-label="${label || "Mascot Mê"}">
  <defs>
    <mask id="${m}" maskUnits="userSpaceOnUse" x="0" y="0" width="24" height="24">
      <rect width="24" height="24" fill="white"/>
      <g class="me-gaze" fill="black">
        <g class="me-eyes">
          <ellipse cx="8.7" cy="13" rx="1.2" ry="1.55"/>
          <ellipse cx="14.2" cy="13" rx="1.2" ry="1.55"/>
        </g>
      </g>
    </mask>
  </defs>
  <g class="me-bubbles" fill="none" stroke="currentColor" stroke-width=".45">
    <circle class="b1" cx="4.6" cy="6.6" r=".9"/><circle class="b2" cx="2.9" cy="4" r=".65"/><circle class="b3" cx="5.2" cy="1.9" r=".5"/>
  </g>
  <path class="me-body" fill="currentColor" mask="url(#${m})"
        d="M3.55 13.45C3.55 8.65 7.36 5.13 12.55 5.35C15.75 5.49 18.26 5.44 20.41 3.50Q21.07 2.90 21.12 3.79C21.27 6.390 20.18 8.75 18.71 10.05C19.79 11.26 20.31 12.58 20.15 14.29C19.75 18.57 16.31 21.06 11.61 20.75C7.03 20.45 3.55 17.95 3.55 13.45Z"/>
</svg>`;
};
