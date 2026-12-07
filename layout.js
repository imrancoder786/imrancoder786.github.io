document.addEventListener("DOMContentLoaded", () => {
  const page = location.pathname.split("/").pop() || "index.html";
  const navigation = [
    ["Home", "index.html"],
    ["Research", "research.html"],
    ["CV", "cv.html"]
  ];
  const current = ["blog.html", "blog-post.html"].includes(page) ? "index.html" : page;
  const nav = navigation.map(([label, path]) => {
    const state = path === current ? ' aria-current="page"' : "";
    return `<a href="${path}"${state}>${label}</a>`;
  }).join("\n");
  const header = document.querySelector("header");
  header.className = "masthead";
  header.innerHTML = `<a class="brand" href="index.html">Imran Khan</a>
    <nav aria-label="Main navigation">${nav}</nav>`;
  const footer = document.querySelector("footer");
  footer.className = "site-footer";
  footer.innerHTML = `<a href="mailto:laptop14072024@gmail.com">Email</a>
    <a href="https://github.com/imrancoder786">GitHub</a>
    <a href="https://www.linkedin.com/in/imrankhan-developer/">LinkedIn</a>
    <a href="https://x.com/Imrankhan163180">X</a>
    <span>Updated December 2026</span>`;
});
