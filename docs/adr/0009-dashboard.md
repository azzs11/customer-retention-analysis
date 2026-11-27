# 0009 · Dashboard design

**Status:** accepted · November 2026

1. **Streamlit, themed to read like a Notion page.** Warm greys, Inter for text, a serif only for
   verdicts, callouts instead of metric-tile walls, status as coloured pills that always carry
   the word. Light and dark are both specified in `.streamlit/config.toml`, not auto-inverted.
2. **A case file, not a dashboard of charts.** Case 001 presents exhibits with evidence and a
   verdict; the Briefing answers one question (whom to call) before showing anything else.
3. **The app reads `results/` only.** It never imports training code (a test parses every app file
   to enforce this), so it starts fast and cannot drift from the published numbers.
4. **Honest states.** A missing results file names the command that creates it. If the leakage
   audit failed, the Briefing shows a red callout and no list.
5. **Charts follow a validated palette:** one hue plus grey baselines for single-measure
   comparisons, the reference categorical order for model series, recessive axes, tooltips on
   every mark, a table view behind each chart, titles that state the finding.
6. **Deployment reads `requirements.txt` generated from `uv.lock`** (`make reqs`), so the hosted
   app installs exactly the locked versions.
