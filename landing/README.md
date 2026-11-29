# Avaz landing page

Claude sessiyasında hazırlanmış original brief əsasında tamamlanan Vite landing page-dir.

```bash
npm install
npm run dev -- --host 127.0.0.1
npm run build
npm run preview
```

- Landing: `/`
- Admin: `/admin.html`
- Audio və demo məlumatları: `public/samples/`
- API ünvanı: `src/api.js`; lokal test üçün `?api=http://...` override mümkündür.

Qeydiyyat, analitika, müraciət və admin sorğuları AzCall Studio Cloudflare Worker API-sinə gedir.
