# dionhaefner.github.io

This personal website is built with Pelican and hosted on GitHub Pages. Site content lives in `content/` and the Maxwell theme lives in `maxwell/`.

## Preview locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and start the local preview with these commands.

```sh
uv run --locked make html
uv run --locked make serve
```

Open [localhost:8000](http://localhost:8000). To generate the production site in `output/`, run `uv run --locked make publish`.

## Publish

Pull requests targeting `pelican` run the production build. Pushes to `pelican` also publish the build to GitHub Pages. To redeploy the current revision, run **Website** from the **Actions** tab with `pelican` selected.
