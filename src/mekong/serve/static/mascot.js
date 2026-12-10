// "Mê" — the Mekong mascot: a stylised Irrawaddy dolphin, the river dolphin of the Mekong.
// One SVG builder used for the header, the welcome hero and every bot message, so each
// copy can be animated on its own through a state class on its wrapper:
//   .is-idle (float + blink), .is-thinking (bubbles), .is-talking (mouth + tail), .is-sad.
// Each copy gets its own gradient id: a shared id breaks when the first copy sits in a
// hidden element (a closed dialog), because browsers skip gradients in undisplayed SVGs.
let mascotCount = 0;
window.mascotSVG = (size = 40, label = "") => {
  const g = `mBody${++mascotCount}`;
  return `
<svg class="mascot" width="${size}" height="${size}" viewBox="0 0 128 112" role="img" aria-label="${label || "Cá heo Mê"}">
  <defs>
    <linearGradient id="${g}" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="var(--m-top)"/><stop offset="1" stop-color="var(--m-bot)"/>
    </linearGradient>
  </defs>
  <g class="m-bubbles" fill="none" stroke="var(--m-bubble)" stroke-width="2.2">
    <circle class="b1" cx="40" cy="22" r="4"/><circle class="b2" cx="50" cy="14" r="3"/><circle class="b3" cx="33" cy="10" r="2.4"/>
  </g>
  <g class="m-body">
    <g class="m-tail">
      <path d="M100 66 C106 62 110 56 116 46 C118 54 117 60 113 65 C119 67 123 73 124 80 C116 78 109 75 104 72 Z" fill="url(#${g})"/>
    </g>
    <path d="M18 62 C16 42 32 30 54 30 C78 30 96 42 104 60 C106 66 104 72 98 76 C86 84 68 88 50 86 C30 84 19 76 18 62 Z" fill="url(#${g})"/>
    <path d="M26 70 C34 80 52 84 70 82 C82 80 92 76 98 72 C88 76 72 78 56 77 C42 76 32 74 26 70 Z" fill="var(--m-belly)" opacity=".9"/>
    <path d="M66 31 C70 21 77 17 83 19 C79 23 77 28 79 34 Z" fill="var(--m-top)"/>
    <path class="m-fin" d="M50 76 C47 85 51 92 59 95 C59 88 59 81 57 76 Z" fill="var(--m-bot)"/>
    <ellipse cx="44" cy="62" rx="5" ry="3" fill="var(--m-blush)" opacity=".55"/>
    <g class="m-eye"><circle cx="38" cy="50" r="5" fill="var(--m-ink)"/><circle cx="40" cy="48" r="1.8" fill="#fff"/></g>
    <path class="m-mouth" d="M24 60 Q30 66 37 62" fill="none" stroke="var(--m-ink)" stroke-width="2.4" stroke-linecap="round"/>
  </g>
  <path class="m-ripple" d="M10 102 Q26 96 42 102 T74 102 T106 102" fill="none" stroke="var(--m-bubble)" stroke-width="2.4" stroke-linecap="round" opacity=".6"/>
</svg>`;
};
