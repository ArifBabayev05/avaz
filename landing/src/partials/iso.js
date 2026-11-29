// Pure (DOM-free) isometric scene generator. Used at build time by the Vite
// partials plugin so the "Necə işləyir" illustration is real SVG in the HTML
// (visible even without JavaScript). The runtime animation only adds motion.

export const PIPELINE_STEPS = [
  {
    id: 'call',
    title: 'Zəng və ya səs yazısı',
    text: 'Müştəri zəng edir və ya hazır səs yazısı yüklənir. Adi telefon xəttinin 8 kHz keyfiyyəti kifayətdir.',
    icon: 'M5 4h3l2 5-2.5 1.5a11 11 0 0 0 6 6L15 14l5 2v3a2 2 0 0 1-2 2A16 16 0 0 1 3 6a2 2 0 0 1 2-2z',
  },
  {
    id: 'asr',
    title: 'Danışığı tanıma (8 kHz)',
    text: 'Danışıq Azərbaycan dilində mətnə çevrilir. Model 270+ saat real Azərbaycan danışığı üzərində öyrədilib.',
    icon: 'M3 10v4M7 7v10M11 4v16M15 8v8M19 6v12M23 11v2',
  },
  {
    id: 'roles',
    title: 'Rolların ayrılması',
    text: 'Kimin operator, kimin müştəri olduğu müəyyənləşir. Hər replika vaxtı ilə birlikdə ayrıca qeyd olunur.',
    icon: 'M8 11a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM2 20a6 6 0 0 1 12 0M16 11a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM14.5 14.3A6 6 0 0 1 22 20',
  },
  {
    id: 'ai',
    title: 'Süni intellekt: cavab və təhlil',
    text: 'Canlı agent cavabı hazırlayır. Yazılmış zəng üçün isə xülasə, müştərinin məqsədi, əhvalı və operator balı çıxarılır.',
    icon: 'M12 2.5l1.9 5.6 5.6 1.9-5.6 1.9L12 17.5l-1.9-5.6L4.5 10l5.6-1.9zM19 15.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z',
  },
  {
    id: 'tts',
    title: 'Avaz səsi',
    text: 'Cavab təbii kişi və ya qadın səsi ilə oxunur. Hər cümlə yenidən dinlənilir: söz itibsə, cümlə yenidən yaradılır.',
    icon: 'M3 9h4l5-4v14l-5-4H3zM15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13',
  },
  {
    id: 'systems',
    title: 'Sizin sistemləriniz',
    text: 'Nəticələr CRM-ə, çağrı mərkəzi panelinə və ya öz API-nizə ötürülür. Telefon xətti ilə canlı agent ilk cavabı təxminən 3 saniyəyə verir.',
    icon: 'M12 3c4.4 0 8 1.3 8 3s-3.6 3-8 3-8-1.3-8-3 3.6-3 8-3zM4 6v6c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6',
  },
];

const C = Math.cos(Math.PI / 6); // 0.866
const S = 40; // px per world unit
const r = (n) => Math.round(n * 100) / 100;

function P(x, y, z = 0) {
  return [r((x - y) * C * S), r((x + y) * 0.5 * S - z * S)];
}
const pts = (arr) => arr.map((p) => p.join(',')).join(' ');

function box(cx, cy, hx, hy, z0, t) {
  const z1 = z0 + t;
  const top = [P(cx - hx, cy - hy, z1), P(cx + hx, cy - hy, z1), P(cx + hx, cy + hy, z1), P(cx - hx, cy + hy, z1)];
  const left = [P(cx - hx, cy + hy, z1), P(cx + hx, cy + hy, z1), P(cx + hx, cy + hy, z0), P(cx - hx, cy + hy, z0)];
  const right = [P(cx + hx, cy - hy, z1), P(cx + hx, cy + hy, z1), P(cx + hx, cy + hy, z0), P(cx + hx, cy - hy, z0)];
  return { top: pts(top), left: pts(left), right: pts(right) };
}

// matrix that maps a 24x24 icon onto the top face of a tile
function decal(cx, cy, z, size) {
  const k = size / 24;
  const a = k * C * S;
  const b = k * 0.5 * S;
  const [e, f0] = P(cx, cy, z);
  const f = f0 - 12 * b - 12 * b;
  return `matrix(${r(a)} ${r(b)} ${r(-a)} ${r(b)} ${r(e)} ${r(f)})`;
}

const TILE_POS = [
  [-3.3, -1.65],
  [0, -1.65],
  [3.3, -1.65],
  [3.3, 1.65],
  [0, 1.65],
  [-3.3, 1.65],
];

export function renderIsoSvg() {
  const H = 1.12; // tile half size
  const parts = [];

  // platform
  const plat = box(0, 0, 5.5, 3.65, -0.32, 0.32);
  parts.push(`<g class="iso-platform">
    <polygon class="iso-face iso-face--left" points="${plat.left}"/>
    <polygon class="iso-face iso-face--right" points="${plat.right}"/>
    <polygon class="iso-face iso-face--plate" points="${plat.top}"/>`);
  // grid on platform surface
  const grid = [];
  for (let gx = -5.5 + 1.1; gx < 5.5 - 0.01; gx += 1.1) {
    const [a, b] = [P(gx, -3.65, 0), P(gx, 3.65, 0)];
    grid.push(`M${a}L${b}`);
  }
  for (let gy = -3.65 + 1.0428; gy < 3.65 - 0.01; gy += 1.0428) {
    const [a, b] = [P(-5.5, gy, 0), P(5.5, gy, 0)];
    grid.push(`M${a}L${b}`);
  }
  parts.push(`<path class="iso-grid" d="${grid.join('')}"/>`);
  // dashed outline slightly outside the platform
  const o = [P(-6.1, -4.25), P(6.1, -4.25), P(6.1, 4.25), P(-6.1, 4.25)];
  parts.push(`<polygon class="iso-outline" points="${pts(o)}"/></g>`);

  // shadows (on platform)
  parts.push('<g class="iso-shadows">');
  TILE_POS.forEach(([x, y], i) => {
    const s = [P(x - H + 0.25, y - H + 0.35, 0), P(x + H + 0.25, y - H + 0.35, 0), P(x + H + 0.25, y + H + 0.35, 0), P(x - H + 0.25, y + H + 0.35, 0)];
    parts.push(`<polygon class="iso-shadow" data-step="${i}" points="${pts(s)}"/>`);
  });
  parts.push('</g>');

  // flow connectors (on platform surface)
  parts.push('<g class="iso-flow">');
  const flowPts = TILE_POS.map(([x, y]) => P(x, y, 0.01));
  for (let i = 1; i < flowPts.length; i++) {
    parts.push(`<path class="iso-flow__base" d="M${flowPts[i - 1]}L${flowPts[i]}"/>`);
    parts.push(`<path class="iso-flow__line" data-step="${i}" pathLength="1" d="M${flowPts[i - 1]}L${flowPts[i]}"/>`);
  }
  const full = 'M' + flowPts.map((p) => p.join(',')).join('L');
  parts.push(`<path id="iso-flow-path" class="iso-flow__ghost" d="${full}"/>`);
  parts.push(`<circle class="iso-packet" r="5"><animateMotion dur="7s" repeatCount="indefinite" rotate="auto"><mpath href="#iso-flow-path"/></animateMotion></circle>`);
  parts.push('</g>');

  // tiles, painter's order (back to front)
  const order = TILE_POS.map((p, i) => i).sort((a, b) => TILE_POS[a][0] + TILE_POS[a][1] - (TILE_POS[b][0] + TILE_POS[b][1]));
  parts.push('<g class="iso-tiles">');
  for (const i of order) {
    const [x, y] = TILE_POS[i];
    const t = i === 3 ? 0.78 : 0.42;
    const b = box(x, y, H, H, 0, t);
    const step = PIPELINE_STEPS[i];
    const [nx, ny] = P(x - H, y + H, t * 0.5);
    parts.push(`<g class="iso-tile" data-step="${i}"><g class="iso-tile__body">
      <polygon class="iso-face iso-face--left" points="${b.left}"/>
      <polygon class="iso-face iso-face--right" points="${b.right}"/>
      <polygon class="iso-face iso-face--top" points="${b.top}"/>
      <g transform="${decal(x, y, t, H * 1.25)}"><path class="iso-icon" d="${step.icon}"/></g>
      <text class="iso-num" x="${r(nx + 10)}" y="${r(ny + 4)}" transform="skewY(30)" transform-origin="${r(nx + 10)} ${r(ny + 4)}">0${i + 1}</text>
    </g></g>`);
  }
  parts.push('</g>');

  // floating decorative mini tiles
  const floaters = [
    [-1.2, -4.6, 2.4, 0.42],
    [5.3, -2.2, 2.9, 0.36],
    [-5.6, 3.4, 2.2, 0.32],
  ];
  parts.push('<g class="iso-floaters" aria-hidden="true">');
  floaters.forEach(([x, y, z, h], k) => {
    const b = box(x, y, h, h, z, 0.14);
    parts.push(`<g class="iso-floater" data-k="${k}">
      <polygon class="iso-face iso-face--left" points="${b.left}"/>
      <polygon class="iso-face iso-face--right" points="${b.right}"/>
      <polygon class="iso-face iso-face--top" points="${b.top}"/></g>`);
  });
  parts.push('</g>');

  return `<svg class="iso" viewBox="-345 -300 690 520" role="img" aria-label="Avaz axını: zəng, danışığı tanıma, rolların ayrılması, süni intellekt, Avaz səsi, sizin sistemləriniz">${parts.join('')}</svg>`;
}

export function renderPipelineSteps() {
  return PIPELINE_STEPS.map(
    (s, i) => `<li class="acc__item" data-step="${i}">
      <button class="acc__head" type="button" aria-expanded="true" aria-controls="acc-${s.id}">
        <span class="acc__dot" aria-hidden="true"></span>
        <span class="acc__num">0${i + 1}</span>
        <span class="acc__title">${s.title}</span>
        <svg class="acc__chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 6l4 4 4-4"/></svg>
      </button>
      <div class="acc__body" id="acc-${s.id}"><p>${s.text}</p></div>
    </li>`
  ).join('');
}
