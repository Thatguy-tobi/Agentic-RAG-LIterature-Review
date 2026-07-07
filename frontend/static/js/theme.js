(function () {
  const storageKey = "academic-rag-theme";
  const mediaQuery = window.matchMedia("(prefers-color-scheme: light)");

  function preferredTheme() {
    const storedTheme = window.localStorage.getItem(storageKey);
    if (storedTheme === "light" || storedTheme === "dark") {
      return storedTheme;
    }
    return mediaQuery.matches ? "light" : "dark";
  }

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    // The script runs in <head> for a flash-free first paint, so document.body
    // may not exist yet on the very first call. Guard it; the DOMContentLoaded
    // pass below re-applies once the body is available.
    if (document.body) {
      document.body.dataset.theme = theme;
    }
    document.querySelectorAll("[data-theme-toggle]").forEach((button) => {
      const nextTheme = theme === "dark" ? "day" : "night";
      button.setAttribute("aria-label", `Switch to ${nextTheme} mode`);
      button.setAttribute("title", `Switch to ${nextTheme} mode`);
    });
  }

  applyTheme(preferredTheme());

  window.addEventListener("DOMContentLoaded", () => {
    applyTheme(preferredTheme());
    document.querySelectorAll("[data-theme-toggle]").forEach((button) => {
      button.addEventListener("click", () => {
        const nextTheme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        window.localStorage.setItem(storageKey, nextTheme);
        applyTheme(nextTheme);
      });
    });
  });
})();
