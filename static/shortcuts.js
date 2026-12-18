/* GARVIS — CSP-Safe Atelier Tactical Console Interactions (Zero eval / inline JS)
 * Implements WCAG 2.1.4 toggleable keyboard shortcuts (`j/k/a/Enter/?`), dark/light
 * theme switch, dry-run draft reply clipboard copy, and accessible modal control.
 */

(function () {
  "use strict";

  var THEME_KEY = "garvis_theme";
  var KEYS_KEY = "garvis_shortcuts_enabled";

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch (_e) {
      /* ignore storage restrictions */
    }
  }

  function initialTheme() {
    try {
      var saved = localStorage.getItem(THEME_KEY);
      if (saved === "light" || saved === "dark") {
        return saved;
      }
    } catch (_e) {
      /* ignore */
    }
    if (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches) {
      return "light";
    }
    return "dark";
  }

  function initialKeysEnabled() {
    try {
      var saved = localStorage.getItem(KEYS_KEY);
      if (saved === "false") {
        return false;
      }
    } catch (_e) {
      /* ignore */
    }
    return true;
  }

  function announceToast(message) {
    var region = document.getElementById("toast-region");
    if (!region) {
      return;
    }
    var toast = document.createElement("div");
    toast.className = "toast";
    toast.setAttribute("role", "status");
    toast.textContent = message;
    region.appendChild(toast);
    window.setTimeout(function () {
      if (toast.parentNode) {
        toast.parentNode.removeChild(toast);
      }
    }, 3500);
  }

  // Register CSP-safe Alpine component before Alpine boots
  var consoleState = null;

  document.addEventListener("alpine:init", function () {
    if (!window.Alpine) {
      return;
    }
    window.Alpine.data("garvisConsole", function () {
      return {
        theme: initialTheme(),
        shortcutsEnabled: initialKeysEnabled(),
        helpOpen: false,

        init: function () {
          consoleState = this;
          applyTheme(this.theme);
        },

        toggleTheme: function () {
          this.theme = this.theme === "dark" ? "light" : "dark";
          applyTheme(this.theme);
          announceToast("Theme switched to " + this.theme.toUpperCase());
        },

        toggleShortcuts: function () {
          this.shortcutsEnabled = !this.shortcutsEnabled;
          try {
            localStorage.setItem(KEYS_KEY, String(this.shortcutsEnabled));
          } catch (_e) {
            /* ignore */
          }
          announceToast(
            this.shortcutsEnabled
              ? "Keyboard shortcuts ENABLED"
              : "Keyboard shortcuts DISABLED (WCAG 2.1.4)"
          );
        },

        openHelp: function () {
          this.helpOpen = true;
        },

        closeHelp: function () {
          this.helpOpen = false;
        },

        helpHidden: function () {
          return !this.helpOpen;
        },

        themeLabel: function () {
          return this.theme === "dark" ? "THEME: DARK" : "THEME: LIGHT";
        },

        keysLabel: function () {
          return this.shortcutsEnabled ? "KEYS: ON" : "KEYS: OFF";
        }
      };
    });
  });

  // Apply saved theme immediately on script load to avoid flash
  applyTheme(initialTheme());

  // Queue row keyboard navigation (`j`, `k`, `a`, `Enter`, `?`, `Escape`)
  var focusedIndex = -1;

  function isEditableTarget(el) {
    if (!el) {
      return false;
    }
    var tag = (el.tagName || "").toLowerCase();
    return tag === "input" || tag === "textarea" || tag === "select" || el.isContentEditable;
  }

  function getQueueRows() {
    return Array.prototype.slice.call(document.querySelectorAll("tr[data-issue-row]"));
  }

  function focusRow(index) {
    var rows = getQueueRows();
    if (!rows.length) {
      return;
    }
    var bounded = Math.max(0, Math.min(index, rows.length - 1));
    rows.forEach(function (r) {
      r.classList.remove("row-focused");
    });
    focusedIndex = bounded;
    var target = rows[bounded];
    target.classList.add("row-focused");
    var link = target.querySelector("a.issue-link");
    if (link) {
      link.focus();
    }
  }

  document.addEventListener("keydown", function (ev) {
    if (isEditableTarget(ev.target)) {
      return;
    }
    var modal = document.getElementById("shortcut-modal");
    if (ev.key === "Escape") {
      if (consoleState && consoleState.helpOpen) {
        consoleState.helpOpen = false;
        return;
      }
      if (modal && !modal.hidden) {
        modal.hidden = true;
        return;
      }
    }
    if (ev.key === "?") {
      if (consoleState) {
        consoleState.helpOpen = !consoleState.helpOpen;
      } else if (modal) {
        modal.hidden = !modal.hidden;
      }
      return;
    }

    var enabled = true;
    try {
      enabled = localStorage.getItem(KEYS_KEY) !== "false";
    } catch (_e) {
      enabled = true;
    }
    if (!enabled) {
      return;
    }

    if (ev.key === "j") {
      ev.preventDefault();
      focusRow(focusedIndex + 1);
    } else if (ev.key === "k") {
      ev.preventDefault();
      focusRow(focusedIndex <= 0 ? 0 : focusedIndex - 1);
    } else if (ev.key === "a") {
      var rows = getQueueRows();
      if (focusedIndex >= 0 && rows[focusedIndex]) {
        var acceptBtn = rows[focusedIndex].querySelector("button[data-action-accept]");
        if (acceptBtn) {
          ev.preventDefault();
          acceptBtn.click();
        }
      }
    }
  });

  // Event delegation for dry-run draft reply copy button & modal close
  document.addEventListener("click", function (ev) {
    var copyBtn = ev.target.closest("[data-copy-target]");
    if (copyBtn) {
      var targetId = copyBtn.getAttribute("data-copy-target");
      var src = document.getElementById(targetId);
      if (src && navigator.clipboard) {
        navigator.clipboard.writeText(src.textContent || "").then(function () {
          announceToast("Dry-run draft reply copied to clipboard (never auto-posted).");
        });
      }
      return;
    }

    var closeBtn = ev.target.closest("[data-close-modal]");
    if (closeBtn) {
      if (consoleState) {
        consoleState.helpOpen = false;
      }
      var modal = document.getElementById("shortcut-modal");
      if (modal) {
        modal.hidden = true;
      }
    }
  });

  // Auto-dismiss HTMX-injected corner toasts
  document.body.addEventListener("htmx:afterSwap", function (ev) {
    if (ev.detail && ev.detail.target && ev.detail.target.id === "toast-region") {
      var children = ev.detail.target.querySelectorAll(".toast");
      children.forEach(function (el) {
        window.setTimeout(function () {
          if (el.parentNode) {
            el.parentNode.removeChild(el);
          }
        }, 4000);
      });
    }
  });
})();
