// The hero's drawn tissue field: nuclei on a pink ground, and right of the divider each one is
// outlined. Drawn from fixed random numbers; nothing here is a real slide or a model's result.
function random(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const r = random(7);
const nuclei = Array.from({ length: 170 }, () => {
  const large = r() < 0.3;
  const x = r(), y = r(), rx = large ? 9 + r() * 4 : 5 + r() * 2.5;
  const angle = r() * Math.PI;
  const edge = Array.from({ length: 6 }, () => 0.85 + r() * 0.3);
  return { x, y, rx, ry: rx * (0.65 + r() * 0.3), angle, edge, dark: 0.65 + r() * 0.35, large };
});
const fibres = Array.from({ length: 26 }, () => ({ x: r(), y: r(), len: 0.2 + r() * 0.4, angle: -0.4 + r() * 0.8, width: 3 + r() * 8 }));

const stage = document.querySelector<HTMLElement>('.landing .stage');
const canvas = stage?.querySelector('canvas');
const range = stage?.querySelector('input');
const ctx = canvas?.getContext('2d');
if (stage && canvas && range && ctx) {
  const outline = (n: (typeof nuclei)[number], w: number, h: number) => {
    ctx.beginPath();
    for (let k = 0; k <= 36; k++) {
      const th = (k / 36) * Math.PI * 2;
      const e = (n.edge[k % 6] + n.edge[(k + 1) % 6]) / 2;
      const x = Math.cos(th) * n.rx * e, y = Math.sin(th) * n.ry * e;
      ctx.lineTo(n.x * w + x * Math.cos(n.angle) - y * Math.sin(n.angle), n.y * h + x * Math.sin(n.angle) + y * Math.cos(n.angle));
    }
    ctx.closePath();
  };
  const draw = () => {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const style = getComputedStyle(stage);
    const cut = (Number(range.value) / 100) * w;
    // The stain's own colours, the same in both themes
    ctx.fillStyle = '#f2c9da';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(214,120,160,0.35)';
    for (const f of fibres) {
      ctx.lineWidth = f.width;
      ctx.beginPath();
      ctx.moveTo(f.x * w, f.y * h);
      ctx.lineTo((f.x + Math.cos(f.angle) * f.len) * w, f.y * h + Math.sin(f.angle) * f.len * w);
      ctx.stroke();
    }
    for (const n of nuclei) {
      outline(n, w, h);
      ctx.fillStyle = `rgba(78,52,138,${n.dark})`;
      ctx.fill();
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(cut, 0, w - cut, h);
    ctx.clip();
    ctx.fillStyle = 'rgba(255,255,255,0.28)';
    ctx.fillRect(cut, 0, w - cut, h);
    ctx.lineWidth = 1.6;
    for (const n of nuclei) {
      outline(n, w, h);
      ctx.strokeStyle = n.large ? '#c2410c' : '#0f766e';
      ctx.stroke();
    }
    ctx.restore();
    ctx.fillStyle = style.getPropertyValue('--sl-color-accent').trim();
    ctx.fillRect(cut - 1, 0, 2, h);
    ctx.beginPath();
    ctx.arc(cut, h / 2, 12, 0, 7);
    ctx.fill();
    ctx.fillStyle = style.getPropertyValue('--sl-color-text-invert').trim();
    ctx.font = 'bold 12px system-ui';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('↔', cut, h / 2 + 0.5);
  };
  const large = nuclei.filter((n) => n.large).length;
  stage.querySelector('[data-count]')!.textContent = `${nuclei.length - large} small · ${large} large nuclei`;
  range.addEventListener('input', draw);
  new ResizeObserver(draw).observe(canvas);
  new MutationObserver(draw).observe(document.documentElement, { attributeFilter: ['data-theme'] });
  draw();
}

// The copy button appears only where copying works
const copy = document.querySelector<HTMLButtonElement>('.landing .copy');
if (copy && navigator.clipboard) {
  copy.hidden = false;
  let timer = 0;
  copy.addEventListener('click', async () => {
    const shown = [...document.querySelectorAll<HTMLElement>('.landing pre')].find((p) => p.offsetParent !== null);
    try {
      await navigator.clipboard.writeText(shown?.dataset.copy ?? '');
    } catch {
      return;
    }
    copy.classList.add('copied');
    copy.setAttribute('aria-label', 'Copied');
    clearTimeout(timer);
    timer = window.setTimeout(() => {
      copy.classList.remove('copied');
      copy.setAttribute('aria-label', 'Copy command');
    }, 1500);
  });
}
