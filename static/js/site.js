const page = {
  links: { arxiv: "https://arxiv.org/abs/2612.01437", code: "https://github.com/g1239/DeepSink", data: "https://github.com/g1239/DeepSink/releases/tag/data-v1", video: "" },
  showVideo: false,
  animationVariant: "-web",
  animations: { flip: true, aging: true },
};

for (const link of document.querySelectorAll("[data-link]")) {
  const name = link.dataset.link;
  const url = page.links[name];
  if (name === "video" && (!page.showVideo || !url)) continue;
  if (url && !url.startsWith("<")) {
    link.href = url;
    link.hidden = false;
    link.removeAttribute("aria-disabled");
  }
}

function loadAnimation(figure) {
  const name = figure.dataset.animation;
  const image = figure.querySelector("img");
  const video = document.createElement("video");
  video.hidden = true;
  video.autoplay = true;
  video.muted = true;
  video.defaultMuted = true;
  video.loop = true;
  video.playsInline = true;
  video.preload = "metadata";
  video.width = Number(image.getAttribute("width"));
  video.height = Number(image.getAttribute("height"));
  video.setAttribute("aria-label", image.alt);
  video.addEventListener("loadedmetadata", () => {
    video.hidden = false;
    image.hidden = true;
  }, { once: true });
  video.addEventListener("error", () => {
    image.hidden = false;
    video.remove();
  }, { once: true });
  video.poster = `./static/media/${name}${page.animationVariant}-poster.png`;
  video.src = `./static/media/${name}${page.animationVariant}.mp4`;
  image.after(video);
}

const animations = new IntersectionObserver((entries) => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    animations.unobserve(entry.target);
    loadAnimation(entry.target);
  }
}, { rootMargin: "200px" });
for (const figure of document.querySelectorAll("[data-animation]")) {
  if (page.animations[figure.dataset.animation]) animations.observe(figure);
}

const copy = document.getElementById("copy-bibtex");
const citation = document.getElementById("citation");
let copyTimer;
copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(citation.textContent);
    copy.textContent = "Copied";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(citation);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    copy.textContent = "BibTeX selected";
  }
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => { copy.textContent = "Copy BibTeX"; }, 2400);
});
