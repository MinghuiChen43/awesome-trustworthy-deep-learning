# Contributing

Thank you for contributing to Awesome Trustworthy Deep Learning!

## Please Open a Pull Request Directly

To recommend a paper, add a resource, or fix paper metadata, please **open a pull request directly** against `README.md` instead of opening an issue. Pull requests are much easier and faster to review and merge, and every merged PR to `master` automatically rebuilds the [website](https://minghuichen43.github.io/awesome-trustworthy-deep-learning/).

Please do not open an issue for paper recommendations or minor Markdown edits. For general questions, feel free to email `ming_hui.chen@outlook.com`.

## How to Add a Paper

1. Edit `README.md` directly on GitHub or from a fork (do not edit `FULL_LIST.md` or `site/data/`).
2. Check that the paper is not already listed in `README.md`.
3. Insert the entry under the single best-fitting category under `# Paper List`, sorted newest-first by initial arXiv submission date (within the matching `### YYYY` subsection if that category uses year headings).
4. Follow this format:

```markdown
- Paper Title. [[paper]](https://arxiv.org/abs/xxxx.xxxxx)
  - Author One, Author Two, Author Three.
  - Key Word: Keyword One; Keyword Two; Keyword Three.
  - <details><summary>Digest</summary> Concise 2-4 sentence summary derived from the abstract.</details>
```

Notes:
- Use the canonical arXiv URL (`https://arxiv.org/abs/<id>` without version suffixes like `v2`).
- Add `[[code]](...)` only for official repositories.
- Keep `Key Word` to 3-6 semicolon-separated phrases.
- Close `</details>` on the same line.
- Do not include AI tool attribution trailers or footers in commits or pull requests.

## Using a Coding Agent

See [`AGENTS.md`](AGENTS.md) for the exact workflow used with Codex, Claude, and other coding agents. Agents should edit `README.md`, validate the entry, and open a pull request directly rather than opening an issue.

## Local Validation

If you edit locally, verify that the entry parses cleanly before opening your pull request:

```bash
python3 scripts/build_site.py --check
```
