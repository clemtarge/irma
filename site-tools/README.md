# IRMA website

Edit docs/index.html, docs/style.css and docs/site.js.
The paper buttons in docs/index.html link to https://arxiv.org/abs/2612.07212.
The final paper section contains the arXiv citation.

Results use the manuscript's frozen forecast/classification summary CSVs and
B=64 inference summaries (Tables 3, 4, 13–16). Baselines are the top three by
mean MSE or AUROC; IRMA means the big single model in these comparisons.
Forecasting percentages and classification percentage-point gaps use unrounded
means; speedups divide baseline time by IRMA time. Tables sort by MSE ascending
or AUROC descending. The variant table includes geometric-mean parameter counts
for each task, summed over all ten members for ensembles.
The forecasting cohort is test-selected in the source manifest, so those
comparisons are descriptive. Small models and ensembles remain at the end.

Preview from this worktree:

    python3 -m http.server 8000 --bind 127.0.0.1 --directory docs

Both animations start with three observation tokens containing time, value and
channel. Forecasting asks for v₄ three hours ahead, opens a horizon row
between time and value, then introduces a second request for v₅ eight hours ahead.
Each prompt appears in empty space to the right before its request token appears.
The request introduction lasts 7.5 seconds (25% longer), with a shared
"Request for future values" heading. Later animation speeds are unchanged.
After the first request, the four-token sequence shifts left to make room for the
second. Underbraces label observations and requests through the final output.
The requests brace expands and recenters during the full-sequence alignment,
not while the second request appears.
All forecasting tokens have
the same width and gap below the Transformer.
The Transformer sits above the sequence; after a short pause, one arrow fades in
from each token to the model. Tokens stay visible and stationary below it through
the final output. Its forecasting width matches the full token sequence;
the two output distributions sit above the request columns, with the second slightly inset.
Forecasting produces two illustrative bell-shaped, mildly asymmetric value distributions,
one per request, which collapse to their probability-weighted means. Each mean
then travels from the plot's x-axis into the final predicted-value label. The displayed
forecasts are computed from those distributions. Classification illustrates a
three-class readout with probabilities 0.12, 0.65 and 0.23 above the bars; this is
not a change to the binary classification experiments reported on the page.
Clips last 21.5 and 10 seconds, respectively; forecasting
is 720×576 and classification uses a shorter 720×496 canvas with its blocks higher.
Fields are stacked vertically: time, horizon (forecasting only), value, channel.
The arrows appear in observation order followed by the requests, with overlapping timing.
Tokens and the Transformer share the image center; field labels sit to the left.
Outputs grow upward from the Transformer, and stage subtitles fade quickly.
The ∅ symbol denotes the learned missing-field embedding.

GIF downloads and seekable MP4 playback are rendered from the same frames.
Forecasting and classification each have their own explanation and player,
with icon-only Play/Pause and Replay buttons above the animation.
The left-hand explanation groups the two requests into one stage; the current stage is
highlighted during playback. Each heading and its subtext form one clickable,
keyboard-accessible block:
they seek to their stage and start playback, including on the first click before
the video has loaded. There are no numbered controls or captions below.
Clips display 10% smaller while preserving their aspect ratio and full content.
The page caches the small videos as blob URLs so seeking also works with
Python's simple HTTP server, without byte-range support.
Versioned asset URLs prevent older cached animations or posters from being shown.
Playback starts paused, resumes at the paused frame, and
restarts with Replay or a click on the first stage. Reduced motion and hiding
the page pause playback.
To regenerate the assets, run the following with Pillow and FFmpeg installed:

    python site-tools/render_method.py

No build step or Python dependency is needed to serve the website.
For GitHub Pages, publish the docs/ folder of the blog-post branch.

Light/dark mode follows the system until the visitor chooses a theme.
Scrolling moves and shrinks only the hero title into the center of a plain top bar.
The original GitHub/Paper buttons scroll normally; header copies fade in on the
left once the originals pass behind the bar. The theme button stays on the right.
On narrow screens, header links use icons to keep the title clear.
The settled title and header buttons stay still during further scrolling.
Reduced motion replaces the title travel with a direct switch.
Brand icon paths are from Simple Icons (GitHub and arXiv).
