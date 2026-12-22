// mostly from https://css-tricks.com/a-complete-guide-to-dark-mode-on-the-web

(function() {
    const root = document.documentElement;

    // This script is loaded in <head>, so the theme is applied before the first paint
    const prefersDarkScheme = window.matchMedia("(prefers-color-scheme: dark)");
    const storedTheme = localStorage.getItem("theme");
    if (storedTheme == "dark" || (prefersDarkScheme.matches && storedTheme != "light")) {
        root.classList.add("dark-theme");
    }

    function currentTheme() {
        return root.classList.contains("dark-theme") ? "dark" : "light";
    }

    window.addEventListener("DOMContentLoaded", function() {
        const btn = document.querySelector(".btn-toggle");

        function updateIcon() {
            btn.classList.toggle("fa-sun-o", currentTheme() == "dark");
            btn.classList.toggle("fa-moon-o", currentTheme() == "light");
        }
        updateIcon();

        btn.addEventListener("click", function() {
            root.classList.toggle("dark-theme");
            updateIcon();
            localStorage.setItem("theme", currentTheme());
        });
    });

    addEventListener("message", event => {
        if (event.origin !== "https://utteranc.es") {
            return;
        }
        const message = {
            type: "set-theme",
            theme: currentTheme() == "light" ? "github-light" : "github-dark",
        };
        event.source.postMessage(message, "https://utteranc.es");
    });
})();
