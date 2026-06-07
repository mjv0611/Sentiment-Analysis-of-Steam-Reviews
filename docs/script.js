document.addEventListener('DOMContentLoaded', () => {

  // ── Copy buttons ──
  document.querySelectorAll('.copy-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const target = document.querySelector(btn.dataset.target);
      if (!target) return;
      navigator.clipboard.writeText(target.innerText).then(() => {
        btn.textContent = 'Copied!';
        btn.classList.add('copied');
        setTimeout(() => {
          btn.textContent = 'Copy';
          btn.classList.remove('copied');
        }, 2000);
      });
    });
  });

  // ── Lightweight lightbox ──
  const overlay = document.createElement('div');
  overlay.id = 'lightbox';
  overlay.style.cssText = `
    display:none; position:fixed; inset:0; z-index:999;
    background:rgba(0,0,0,0.88); cursor:zoom-out;
    align-items:center; justify-content:center;
  `;

  const img = document.createElement('img');
  img.style.cssText = `
    max-width:92vw; max-height:90vh; border-radius:6px;
    box-shadow:0 8px 40px rgba(0,0,0,0.6);
  `;

  const caption = document.createElement('p');
  caption.style.cssText = `
    position:absolute; bottom:1.5rem; left:50%; transform:translateX(-50%);
    color:#8ba3b8; font-size:0.85rem; text-align:center; pointer-events:none;
  `;

  overlay.appendChild(img);
  overlay.appendChild(caption);
  document.body.appendChild(overlay);

  overlay.addEventListener('click', () => {
    overlay.style.display = 'none';
  });

  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') overlay.style.display = 'none';
  });

  document.querySelectorAll('.gallery-item').forEach(item => {
    item.addEventListener('click', () => {
      const src = item.querySelector('img').src;
      const cap = item.querySelector('.gallery-caption')?.textContent || '';
      img.src = src;
      caption.textContent = cap;
      overlay.style.display = 'flex';
    });
  });

  // ── Active nav link on scroll ──
  const sections = document.querySelectorAll('section[id], div[id]');
  const navLinks = document.querySelectorAll('.nav-links a');

  const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        navLinks.forEach(a => {
          a.style.color = a.getAttribute('href') === '#' + entry.target.id
            ? 'var(--accent)' : '';
        });
      }
    });
  }, { rootMargin: '-40% 0px -55% 0px' });

  sections.forEach(s => observer.observe(s));

});
