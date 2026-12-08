const ASSET_VERSIONS = { forecast: "method-23", classification: "method-21" };
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

function setupPlayer(panel) {
  const task = panel.dataset.player;
  const name = task === "forecast" ? "forecasting" : "classification";
  const video = panel.querySelector("video");
  const playButton = panel.querySelector("[data-play]");
  const stages = [...panel.closest(".task-section").querySelectorAll("[data-start]")];
  const status = panel.querySelector(".player-status");
  let playing = false;
  let playRequest = 0;
  let clip;

  function updateButton() {
    playButton.title = playing ? "Pause" : "Play";
    playButton.setAttribute("aria-label", `${playing ? "Pause" : "Play"} ${name} animation`);
    playButton.setAttribute("aria-pressed", String(playing));
    playButton.classList.toggle("is-playing", playing);
  }

  function updateExplanation() {
    const active = stages.findLastIndex(stage => video.currentTime >= Number(stage.dataset.start));
    stages.forEach((stage, index) => {
      stage.classList.toggle("is-current", index === active);
      if (index === active) stage.setAttribute("aria-current", "step");
      else stage.removeAttribute("aria-current");
    });
  }

  function pause() {
    playing = false;
    playRequest += 1;
    video.pause();
    updateButton();
  }

  function showError() {
    pause();
    status.textContent = "Could not load the animation. Try Play again or download the GIF.";
    status.hidden = false;
  }

  function loadClip() {
    // Blob URLs support replay even on Python's server without range requests.
    if (!clip) {
      clip = fetch(`assets/${task}.mp4?v=${ASSET_VERSIONS[task]}`)
        .then(response => {
          if (!response.ok) throw new Error("Animation could not be loaded");
          return response.blob();
        })
        .then(blob => new Promise((resolve, reject) => {
          // Nonzero seeking must wait for metadata, including on the first click.
          const cleanup = () => {
            video.removeEventListener("loadedmetadata", ready);
            video.removeEventListener("error", failed);
          };
          const ready = () => { cleanup(); status.hidden = true; resolve(); };
          const failed = () => { cleanup(); reject(new Error("Animation could not be decoded")); };
          video.addEventListener("loadedmetadata", ready);
          video.addEventListener("error", failed);
          video.src = URL.createObjectURL(blob);
          video.load();
        }))
        .catch(error => {
          clip = null;
          throw error;
        });
    }
    return clip;
  }

  async function play(startTime = null) {
    const request = ++playRequest;
    playing = true;
    updateButton();
    try {
      await loadClip();
      if (!playing || request !== playRequest) return;
      if (startTime !== null) video.currentTime = startTime;
      await video.play();
    } catch (error) {
      if (error.name !== "AbortError") showError();
    }
  }

  playButton.addEventListener("click", () => playing ? pause() : play());
  panel.querySelector("[data-replay]").addEventListener("click", () => play(0));
  stages.forEach((stage, index) => {
    const button = stage.querySelector("[data-seek]");
    const description = stage.querySelector("p");
    description.id = `${task}-stage-${index}-description`;
    button.setAttribute("aria-label", `Play ${name} from: ${button.textContent}`);
    button.setAttribute("aria-describedby", description.id);
    button.addEventListener("click", () => play(Number(stage.dataset.start)));
  });
  reducedMotion.addEventListener("change", event => { if (event.matches) pause(); });
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  video.addEventListener("error", showError);
  video.addEventListener("timeupdate", updateExplanation);
  video.addEventListener("seeked", updateExplanation);
  // Each animation starts paused and keeps its own playback position.
  updateButton();
  updateExplanation();
  loadClip().catch(showError);
}
document.querySelectorAll("[data-player]").forEach(setupPlayer);


const heroActions = document.querySelector(".hero-actions");
const stickyActions = document.querySelector(".sticky-actions");
stickyActions.append(...[...heroActions.children].map(button => button.cloneNode(true)));

const copyButton = document.querySelector("#copy-bibtex");
const copyToast = document.querySelector("#copy-toast");
const copyStatus = document.querySelector("#copy-status");
let copyResetTimer;
copyButton.addEventListener("click", async () => {
  clearTimeout(copyResetTimer);
  copyToast.hidden = true;
  copyToast.classList.remove("is-fading");
  copyToast.textContent = "";
  copyStatus.hidden = true;
  copyStatus.textContent = "";
  const citation = document.querySelector("#bibtex");
  const text = citation.textContent.trim();
  let copied = false;
  try {
    await navigator.clipboard.writeText(text);
    copied = true;
  } catch (_) {
    // HTTP previews may not expose the Clipboard API; use a selected text field.
    const field = document.createElement("textarea");
    field.value = text;
    field.style.cssText = "position:fixed;left:-9999px;top:0";
    document.body.append(field);
    field.select();
    try { copied = document.execCommand("copy"); } catch (_) { /* Select below. */ }
    field.remove();
    copyButton.focus({ preventScroll: true });
  }
  if (copied) {
    copyToast.textContent = "Copied";
    copyToast.hidden = false;
    copyResetTimer = setTimeout(() => {
      copyToast.classList.add("is-fading");
      copyResetTimer = setTimeout(() => {
        copyToast.hidden = true;
        copyToast.textContent = "";
      }, 500);
    }, 1500);
  } else {
    const range = document.createRange();
    range.selectNodeContents(citation);
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    copyStatus.textContent = "Copy was blocked. The text is selected; press Ctrl+C or ⌘C.";
    copyStatus.hidden = false;
  }
});

// Only the title travels. Header links appear after the originals scroll away.
const siteControls = document.querySelector(".site-controls");
const heroTitle = document.querySelector("#hero-title");
const titleSlot = document.querySelector("#sticky-identity .brand");
const titlePlaceholder = document.createElement("span");
titlePlaceholder.className = "hero-placeholder";
titlePlaceholder.hidden = true;
titlePlaceholder.setAttribute("aria-hidden", "true");
heroTitle.before(titlePlaceholder);
let headerGeometry;
let headerScrollEnd = 1;
let headerFrame = 0;
const mix = (a, b, p) => a + (b - a) * p;
const clamp = value => Math.max(0, Math.min(1, value));

function measureHeader() {
  heroTitle.classList.remove("header-item");
  heroTitle.style.transform = heroTitle.style.left = heroTitle.style.top = "";
  titlePlaceholder.hidden = true;
  const source = heroTitle.getBoundingClientRect();
  const target = titleSlot.getBoundingClientRect();
  const scale = target.width / source.width;
  headerGeometry = {
    left: source.left, top: source.top + scrollY, targetLeft: target.left,
    targetTop: target.top + (target.height - source.height * scale) / 2, scale
  };
  headerScrollEnd = Math.max(1, heroActions.getBoundingClientRect().bottom + scrollY - siteControls.offsetHeight);
  titlePlaceholder.style.width = `${source.width}px`;
  titlePlaceholder.style.height = `${source.height}px`;
  titlePlaceholder.hidden = false;
  heroTitle.style.setProperty("--item-width", `${source.width}px`);
  heroTitle.style.setProperty("--item-height", `${source.height}px`);
  heroTitle.classList.add("header-item");
  updateHeader();
}

function updateHeader() {
  headerFrame = 0;
  let progress = clamp(scrollY / headerScrollEnd);
  if (reducedMotion.matches) progress = progress === 1 ? 1 : 0;
  const box = headerGeometry;
  // Fixed coordinates keep the settled title still even before a scroll callback.
  heroTitle.style.left = `${mix(box.left, box.targetLeft, progress)}px`;
  heroTitle.style.top = `${mix(box.top, box.targetTop, progress) - (reducedMotion.matches && !progress ? scrollY : 0)}px`;
  heroTitle.style.transform = `scale(${mix(1, box.scale, progress)})`;
  siteControls.style.setProperty("--bar-opacity", clamp((progress - .65) / .35));
  const showLinks = heroActions.getBoundingClientRect().bottom <= siteControls.offsetHeight;
  stickyActions.classList.toggle("is-visible", showLinks);
  stickyActions.inert = !showLinks;
  stickyActions.setAttribute("aria-hidden", String(!showLinks));
  document.querySelectorAll(".hero-meaning, .hero-authors, .hero-affiliations, .hero-keywords").forEach(item => {
    item.style.opacity = 1 - clamp(progress * 2.5);
  });
}
addEventListener("scroll", () => {
  if (!headerFrame) headerFrame = requestAnimationFrame(updateHeader);
}, { passive: true });
addEventListener("resize", measureHeader);
reducedMotion.addEventListener("change", measureHeader);


const themeButton = document.querySelector("#theme-toggle");
const systemTheme = matchMedia("(prefers-color-scheme: dark)");
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  const next = theme === "dark" ? "light" : "dark";
  document.querySelector("#theme-label").textContent = next === "dark" ? "Dark" : "Light";
  themeButton.setAttribute("aria-label", "Switch to " + next + " theme");
  document.querySelector('meta[name="theme-color"]').content = theme === "dark" ? "#111820" : "#ffffff";
}
themeButton.addEventListener("click", () => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  setTheme(theme);
  try { localStorage.setItem("irma-theme", theme); } catch (_) { /* Session-only choice. */ }
});
systemTheme.addEventListener("change", event => {
  try { if (localStorage.getItem("irma-theme")) return; } catch (_) { /* Use system preference. */ }
  setTheme(event.matches ? "dark" : "light");
});
setTheme(document.documentElement.dataset.theme || "light");
measureHeader();
document.fonts.ready.then(measureHeader);
