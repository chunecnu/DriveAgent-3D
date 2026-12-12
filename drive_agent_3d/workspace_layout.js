(() => {
    const root = document.documentElement;
    const settings = {
        workspace: {css: "--drive-width", unit: "%", parent: ".st-key-drive_split", left: 310, right: 275},
        sensors: {css: "--drive-sensors", unit: "%", parent: ".st-key-qa_sensor_pair", left: 285, right: 285},
        scene: {css: "--drive-scene-height", unit: "px", parent: ".st-key-drive_scene_resize, .st-key-qa_sensors"},
        detail: {css: "--drive-detail-height", unit: "px", parent: ".st-key-drive_detail_resize"},
        history: {css: "--drive-history", unit: "px", parent: ".st-key-drive_history"}
    };
    const storageKey = kind => "driveagent.layout.v1." + kind;
    const clamp = (v, min, max) => Math.max(min, Math.min(v, max));

    function measure(handle) {
        const kind = handle.dataset.driveDivider;
        const config = settings[kind];
        const panel = handle.closest(config.parent);
        if (!panel) return null;
        const width = panel.getBoundingClientRect().width;
        if (kind === "history") {
            const history = panel.querySelector(".st-key-chat_history");
            if (!history) return null;
            return {kind, config, min: 96, max: Math.max(96, Math.min(1000, innerHeight * .76)),
                    value: history.getBoundingClientRect().height, scale: 1};
        }
        if (config.unit === "px") {
            const surface = panel.querySelector(".st-key-drive_replay_surface, .st-key-drive_plot_surface, .st-key-qa_lidar_plot")
                         || panel.querySelector(".st-key-qa_camera_grid");
            if (!surface) return null;
            return {kind, config, min: 190, max: Math.max(190, Math.min(1000, innerHeight * .85)),
                    value: surface.getBoundingClientRect().height, scale: 1};
        }
        if (!width) return null;
        const scale = 100 / width;
        return {kind, config, min: config.left * scale,
                max: (width - config.right - handle.offsetWidth) * scale,
                value: (handle.getBoundingClientRect().left - panel.getBoundingClientRect().left) * scale, scale};
    }
    function announce(handle, range, value) {
        if (handle.parentElement.classList.contains("drive-height-bar"))
            handle.querySelector("span").dataset.height = Math.round(value) + " px";
        handle.setAttribute("aria-valuemin", Math.round(range.min));
        handle.setAttribute("aria-valuemax", Math.round(range.max));
        handle.setAttribute("aria-valuenow", Math.round(value));
        handle.setAttribute("aria-valuetext", Math.round(value) + (range.config.unit === "px" ? " 像素" : "%"));
    }
    function setValue(handle, range, v) {
        const value = clamp(v, range.min, range.max);
        root.style.setProperty(range.config.css, value + range.config.unit);
        announce(handle, range, value);
    }
    function save(kind) {
        const value = root.style.getPropertyValue(settings[kind].css);
        try {
            if (value) localStorage.setItem(storageKey(kind), String(parseFloat(value)));
            else localStorage.removeItem(storageKey(kind));
        } catch { /* In-memory resizing still works. */ }
    }
    function reset(handle) {
        const range = measure(handle);
        if (!range) return;
        root.style.removeProperty(range.config.css);
        save(range.kind);
        announce(handle, range, measure(handle).value);
    }
    // A running Streamlit tab may already have the drag listeners from a previous render.
    if (!root.dataset.driveHeightButtons) {
        document.addEventListener("click", e => {
            const button = e.target.closest?.("[data-drive-height-step]");
            if (!button) return;
            const handle = button.closest(".drive-height-bar")?.querySelector("[data-drive-divider]");
            const range = handle && measure(handle);
            if (!range) return;
            setValue(handle, range, range.value + Number(button.dataset.driveHeightStep) * 60);
            save(range.kind);
        });
        root.dataset.driveHeightButtons = "true";
    }
    if (!root.dataset.studioControls) {
        root.dataset.studioControls = "1";
        let preferred = "split";
        try { preferred = localStorage.getItem("driveagent.studio.layout") || preferred; } catch {}
        root.dataset.studioMode = ["split", "stack", "visual"].includes(preferred) ? preferred : "split";
        const refreshButtons = () => document.querySelectorAll("[data-drive-mode]").forEach(b => {
            b.setAttribute("aria-pressed", String(b.dataset.driveMode === root.dataset.studioMode));
        });
        new MutationObserver(records => {
            if (records.some(r => Array.from(r.addedNodes).some(n =>
                n.nodeType === 1 && (n.matches(".studio-stagebar") || n.querySelector(".studio-stagebar"))))) refreshButtons();
        }).observe(document.body, {childList:true, subtree:true});
        refreshButtons();
        document.addEventListener("click", event => {
            const mode = event.target.closest?.("[data-drive-mode]");
            const toggle = event.target.closest?.(".studio-dock");
            if (mode || toggle) {
                const previous = root.dataset.studioMode;
                if (previous !== "visual") root.dataset.dockedLayout = previous;
                root.dataset.studioMode = mode ? mode.dataset.driveMode :
                    previous === "visual" ? (root.dataset.dockedLayout || "split") : "visual";
                refreshButtons();
                try { localStorage.setItem("driveagent.studio.layout", root.dataset.studioMode); } catch {}
                return;
            }
            const starter = event.target.closest?.("[data-drive-prompt]");
            if (!starter) return;
            const scope = starter.closest(".st-key-drive_assistant, .st-key-qa_console") || document;
            const native = scope.querySelector('[data-testid="stChatInput"] textarea');
            if (native && !native.disabled) {
                Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set.call(native, starter.dataset.drivePrompt);
                native.dispatchEvent(new Event("input", {bubbles:true}));
                native.focus();
            } else {
                document.dispatchEvent(new CustomEvent("drive-prompt-draft", {detail:starter.dataset.drivePrompt}));
            }
        });
    }
    if (root.dataset.driveLayoutReady) return;
    root.dataset.driveLayoutReady = "true";
    // A preference belongs to this browser. Resizing never submits a Streamlit widget.
    for (const [kind, config] of Object.entries(settings)) {
        try {
            const saved = Number(localStorage.getItem(storageKey(kind)));
            if (Number.isFinite(saved) && saved > 0 && saved <= (config.unit === "%" ? 100 : 1000))
                root.style.setProperty(config.css, saved + config.unit);
        } catch { /* Storage can be disabled in private browsing. */ }
    }
    const getHandle = e => e.target.closest?.("[data-drive-divider]");
    let drag;
    function finish(e) {
        if (!drag || (e?.pointerId != null && e.pointerId !== drag.id)) return;
        const {handle, range, id} = drag;
        drag = null;
        if (handle.hasPointerCapture(id)) handle.releasePointerCapture(id);
        handle.removeAttribute("data-dragging");
        delete root.dataset.driveResizing;
        save(range.kind);
    }
    document.addEventListener("pointerdown", e => {
        const handle = getHandle(e);
        if (!handle || e.button !== 0 || drag) return;
        const range = measure(handle);
        if (!range) return;
        const axis = range.config.unit === "px" ? "clientY" : "clientX";
        drag = {handle, range, axis, start: e[axis], id: e.pointerId};
        handle.focus({preventScroll:true});
        handle.setPointerCapture(e.pointerId);
        handle.setAttribute("data-dragging", "");
        root.dataset.driveResizing = range.kind;
        e.preventDefault();
    });
    document.addEventListener("pointermove", e => {
        if (!drag || drag.id !== e.pointerId) return;
        const {handle, range, start, axis} = drag;
        setValue(handle, range, range.value + (e[axis] - start) * range.scale);
    });
    for (const event of ["pointerup", "pointercancel", "lostpointercapture"])
        document.addEventListener(event, finish, true);
    window.addEventListener("blur", finish);
    document.addEventListener("dblclick", e => { const h = getHandle(e); if (h) reset(h); });
    document.addEventListener("focusin", e => {
        const h = getHandle(e);
        const range = h && measure(h);
        if (range) announce(h, range, range.value);
    });
    document.addEventListener("keydown", e => {
        const h = getHandle(e);
        if (!h) return;
        if (e.key === "Home") { e.preventDefault(); reset(h); return; }
        const range = measure(h);
        if (!range) return;
        const keys = range.config.unit === "px" ? ["ArrowUp","ArrowDown"] : ["ArrowLeft","ArrowRight"];
        if (!keys.includes(e.key)) return;
        e.preventDefault();
        setValue(h, range, range.value + (e.key === keys[0] ? -1 : 1) * (e.shiftKey ? 60 : 16) * range.scale);
        save(range.kind);
    });
})();
