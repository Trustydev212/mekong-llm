// "Mê" — the Mekong mascot: a flat, single-colour river dolphin leaping over a wave.
// One SVG builder for every spot it appears (intro hero, floating header badge), so each
// copy animates on its own through a state class on its wrapper:
//   .is-idle (float + blink), .is-thinking (bubbles), .is-talking (quick nods), .is-sad.
// Each copy gets its own gradient id: a shared id breaks when the first copy sits in a
// hidden element, because browsers skip gradients in undisplayed SVGs.
let mascotCount = 0;
window.mascotSVG = (label = "") => {
  const g = `mFill${++mascotCount}`;
  return `
<svg class="mascot" viewBox="290 300 660 540" role="img" aria-label="${label || "Cá heo Mê"}">
  <defs>
    <linearGradient id="${g}" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="var(--m-top)"/><stop offset="1" stop-color="var(--m-bot)"/>
    </linearGradient>
  </defs>
  <g class="m-bubbles" fill="none" stroke="var(--m-top)" stroke-width="9">
    <circle class="b1" cx="410" cy="440" r="18"/><circle class="b2" cx="370" cy="385" r="13"/><circle class="b3" cx="420" cy="340" r="10"/>
  </g>
  <g class="m-body" fill="url(#${g})">
    <path d="M312 642C300 625 320 610 342 600C352 540 400 470 480 445C530 428 585 425 628 432C660 405 720 380 790 386C800 388 800 395 795 400C775 422 752 448 750 470C752 478 756 482 760 485C830 530 865 610 862 680C861 695 859 708 856 718C840 722 822 722 812 714C770 660 700 628 640 628C570 628 510 655 440 675C395 688 345 685 322 668C312 660 308 650 312 642Z"/>
    <circle class="m-eye" cx="470" cy="572" r="19" fill="var(--m-ink)"/>
  </g>
  <path class="m-wave" fill="url(#${g})" d="M410 766C470 712 560 700 640 740C690 765 730 780 772 778C800 760 830 735 858 722C895 742 920 780 928 812C928 818 922 818 918 818C880 818 850 800 836 782C815 795 790 802 770 800C700 820 640 800 590 775C530 745 470 745 410 766Z"/>
</svg>`;
};
