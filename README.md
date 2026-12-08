# IRMA blog post

This branch contains the IRMA presentation site. The training code and datasets
are on [`main`](https://github.com/clemtarge/irma/tree/main).

- `docs/`: the page, styles, JavaScript and animation assets.
- `site-tools/`: animation renderer and editing notes.

## Preview

From this worktree, run:

```bash
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open http://localhost:8000; forward port 8000 when working remotely.

## Edit and publish

Edit `docs/index.html`, `docs/style.css` and `docs/site.js`.
See [the animation tools](site-tools/README.md) to regenerate the GIFs and videos.

For GitHub Pages, use the `blog-post` branch and the `/docs` folder.
