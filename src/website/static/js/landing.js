/* Ambient particle constellation for the landing page.
   Palette-tinted, GPU-light (~70 particles), fully disabled when the user
   prefers reduced motion. */
(function () {
  const canvas = document.getElementById("landing-particles");
  if (!canvas) return;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    canvas.remove();
    return;
  }

  const ctx = canvas.getContext("2d");
  let width = 0;
  let height = 0;
  let particles = [];

  function accent() {
    const value = getComputedStyle(document.documentElement).getPropertyValue("--primary").trim();
    return value || "#f0b451";
  }

  function resize() {
    width = canvas.width = window.innerWidth;
    height = canvas.height = window.innerHeight;
    const count = Math.min(90, Math.floor((width * height) / 22000));
    particles = Array.from({ length: count }, () => ({
      x: Math.random() * width,
      y: Math.random() * height,
      vx: (Math.random() - 0.5) * 0.25,
      vy: (Math.random() - 0.5) * 0.25,
      r: Math.random() * 1.6 + 0.4,
    }));
  }

  function step() {
    ctx.clearRect(0, 0, width, height);
    const color = accent();
    for (const p of particles) {
      p.x += p.vx;
      p.y += p.vy;
      if (p.x < 0 || p.x > width) p.vx *= -1;
      if (p.y < 0 || p.y > height) p.vy *= -1;
      ctx.globalAlpha = 0.5;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fill();
    }
    // Constellation lines between nearby particles.
    for (let i = 0; i < particles.length; i += 1) {
      for (let j = i + 1; j < particles.length; j += 1) {
        const a = particles[i];
        const b = particles[j];
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const dist2 = dx * dx + dy * dy;
        if (dist2 < 130 * 130) {
          ctx.globalAlpha = 0.12 * (1 - dist2 / (130 * 130));
          ctx.strokeStyle = color;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.stroke();
        }
      }
    }
    ctx.globalAlpha = 1;
    window.requestAnimationFrame(step);
  }

  window.addEventListener("resize", resize);
  resize();
  window.requestAnimationFrame(step);
})();
