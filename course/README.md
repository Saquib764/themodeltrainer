# Course site

Quarto website for this repository. Training code stays in the repo root. Pages for the course live in this folder.

The live course is at [https://saquib764.github.io/themodeltrainer/](https://saquib764.github.io/themodeltrainer/).

## Prerequisites

- [Quarto CLI](https://quarto.org/docs/get-started/)
- Git

Check that both are available:

```bash
quarto --version
git --version
```

## Run locally

From this folder:

```bash
cd course
quarto preview
```

That renders the site and opens it in a browser. It rebuilds when you save a `.qmd` file.

To render once without a preview server:

```bash
quarto render
```

Output goes to `_site/`. That folder and `.quarto/` are gitignored. Do not commit them.

## Publish to GitHub Pages

The repository is already connected to `https://github.com/Saquib764/themodeltrainer`. The site is a project site, so GitHub serves it from the `gh-pages` branch at `https://saquib764.github.io/themodeltrainer/`.

### First publish

Run this once from the `course` folder, on the `main` branch:

```bash
cd course
quarto publish gh-pages
```

Quarto renders the site, creates a `gh-pages` branch, pushes the HTML to GitHub, and writes `_publish.yml` in this folder. Commit and push `_publish.yml`. The GitHub Action needs that file.

GitHub usually sets Pages to the `gh-pages` branch and the `/` folder on its own. If the site does not appear, open the repository **Settings → Pages** and set the source branch to `gh-pages` and the folder to `/` (root).

### Automatic updates

`.github/workflows/publish.yml` (at the repository root) publishes this folder when you push to `main` and the change is under `course/`, or when you run the **Quarto Publish** workflow by hand.

Before the first automatic run:

1. Finish the local `quarto publish gh-pages` step above so `_publish.yml` exists on `main`.
2. In the repository, open **Settings → Actions → General** and set workflow permissions to **Read and write**.

After that, edit pages here, commit, and push to `main`. GitHub rebuilds and deploys the site.

## Add a page

The site layout follows the fast.ai course site: a primary navbar, a floating sidebar, and one page per lesson.

1. Add a lesson as `Lessons/lessonN.qmd`, or a resource page under `Resources/`.
2. List it in `sidebar.yml` under the matching section.
3. Preview with `quarto preview`, then commit and push.

`README.md` is not rendered as a site page.
