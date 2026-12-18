function installWorkbench(config) {
    if (window.driveWorkbench) {
        window.driveWorkbench(config);
        return;
    }
    const root = document.documentElement;
    const cjk = /[\u3400-\u9fff]/;
    const skip = 'script,style,pre,code,[contenteditable=true],[data-testid="stChatMessage"],[data-testid="stJson"]';
    const attrs = ["title","aria-label","placeholder","alt","data-drive-prompt"];
    const nodes = new WeakMap(), originals = new WeakMap();
    let current, rules, segments, railFrame = 0, drawer = "";
    const labels = {layers:"图层", models:"模型", inspect:"分析", cases:"案例"};
    function translate(value) {
        if (!value || current.language !== "en" || !cjk.test(value)) return value;
        const exact = current.strings, text = value.trim();
        if (Object.hasOwn(exact, text)) return value.replace(text, () => exact[text]);
        let out = text;
        for (const [rule, replacement] of rules) {
            out = out.replace(rule, replacement);
        }
        if (cjk.test(out)) out = out.replace(segments, key => exact[key]);
        return value.replace(text, () => out);
    }
    function visitText(node) {
        const now = node.nodeValue;
        if (!now || (!cjk.test(now) && !nodes.has(node)) || node.parentElement?.closest(skip + ",textarea")) return;
        const old = nodes.get(node);
        const source = now === old?.shown ? old.source : now;
        const shown = translate(source);
        if (now !== shown) node.nodeValue = shown;
        nodes.set(node, {source,shown});
    }
    function attribute(el, name) {
        const now = el.getAttribute(name);
        if (!now) return;
        const map = originals.get(el) || {};
        const source = map[name]?.shown === now ? map[name].source : now;
        if (!cjk.test(source)) return;
        const shown = translate(source);
        if (now !== shown) el.setAttribute(name, shown);
        map[name] = {source,shown};
        originals.set(el, map);
    }
    function walk(el) {
        if (el.nodeType === Node.TEXT_NODE) return visitText(el);
        if (el.nodeType !== Node.ELEMENT_NODE || el.closest(skip)) return;
        const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
        while (walker.nextNode()) visitText(walker.currentNode);
        const filter = attrs.map(name => '[' + name + ']').join(',');
        for (const element of [el, ...el.querySelectorAll(filter)]) {
            if (element.closest(skip)) continue;
            for (const name of attrs) if (element.hasAttribute(name)) attribute(element, name);
        }
    }
    function broadcast(frame) {
        const target = frame.contentWindow;
        if (!target) return;
        // Only send display preferences, and only to local application components.
        if (frame.src && new URL(frame.src, location.href).origin !== location.origin && !frame.hasAttribute("srcdoc")) return;
        target.postMessage({type:"drive-appearance", language:current.language, tone:current.tone}, "*");
    }
    const sectionOf = el => {
        if (el.querySelector(".model-link")) return "models";
        const keyed = [el.className, ...Array.from(el.querySelectorAll('[class*="st-key-"]'), n => n.className)].join(' ');
        if (/st-key-fusion_(semantic|annotations|predictions|score|detection_classes|playback_mode|playlist)\b/.test(keyed)) return "layers";
        if (/st-key-(sk_inference_mode|sk_gpu|detection_models|fusion_seg_model|detect_model)/.test(keyed)) return "models";
        if (/st-key-sk_review/.test(keyed)) return "inspect";
        if (/st-key-seg_(cases|diagnostics)/.test(keyed)) return keyed.includes("seg_cases") ? "cases" : "inspect";
        if (/st-key-seg_models/.test(keyed)) return "models";
        if (/st-key-seg_(layers|scope|scene)/.test(keyed)) return "layers";
        const label = el.querySelector('[data-testid=stWidgetLabel],summary,h3') || el;
        const text = label.textContent || "";
        if (/案例|案例库|Saved case|Case library/i.test(text)) return "cases";
        if (/分析关键帧|匹配半径|定位目标|误差|诊断|Analysis frame|Match radius|Locate target|diagnos/i.test(text)) return "inspect";
        if (/模型|运行.*(?:推理|分割|检测)|预测来源|权重|model|inference|checkpoint|Prediction source/i.test(text)) return "models";
        return "layers";
    };
    function detailTarget(section) {
        const pattern = section === "cases" ? /已保存案例|Saved cases/i : /逐帧体素数|逐帧中心误差|所选帧类别统计|检测框明细|Voxel counts per frame|Per-frame center errors|Class statistics for selected frames|Detection box details/i;
        return [...document.querySelectorAll('[data-testid=stMain] [data-testid=stExpander] summary')]
            .find(el => pattern.test(el.textContent));
    }
    function updateRail() {
        railFrame = 0;
        const rail = document.querySelector(".drive-rail");
        const body = document.querySelector('[data-testid=stSidebarUserContent] [data-testid=stVerticalBlock]');
        if (!rail || !body) return;
        const available = new Set();
        for (const el of body.children) {
            if (el.querySelector(".drive-drawer-title")) continue;
            const section = sectionOf(el);
            el.dataset.driveGroup = section;
            available.add(section);
            const shared = el.matches(".st-key-seg_scope_menu,.st-key-seg_layers,.st-key-seg_layers_waymo")
                || el.querySelector(".st-key-seg_scope_menu,.st-key-seg_layers,.st-key-seg_layers_waymo");
            el.hidden = drawer !== section && !(drawer === "models" && shared);
        }
        for (const button of rail.querySelectorAll("button")) {
            const section = button.dataset.driveSection;
            const detail = !available.has(section) && ["cases","inspect"].includes(section) && detailTarget(section);
            button.dataset.action = detail ? "detail" : "drawer";
            button.hidden = !available.has(section) && !detail;
            button.setAttribute("aria-expanded", String(drawer === section));
        }
        const title = body.querySelector(".drive-drawer-title strong");
        if (title && drawer) {
            const name = translate(labels[drawer]);
            if (title.textContent !== name) title.textContent = name;
        }
    }
    const scheduleRail = () => { if (!railFrame) railFrame = requestAnimationFrame(updateRail); };
    function openDrawer(section) {
        drawer = section;
        root.dataset.driveDrawer = drawer;
        updateRail();
    }
    document.addEventListener("click", e => {
        const btn = e.target.closest?.("[data-drive-section]");
        if (btn?.dataset.action === "detail") {
            const el = detailTarget(btn.dataset.driveSection);
            if (el) {
                if (!el.closest("details")?.open) el.click();
                el.scrollIntoView({block:"center",behavior:"smooth"}); el.focus({preventScroll:true});
            }
            return;
        }
        if (btn) {
            const section = btn.dataset.driveSection;
            const opening = drawer !== section;
            openDrawer(opening ? section : "");
            if (opening && section === "layers") {
                document.querySelector(".st-key-waymo_to_replay button")?.click();
            }
        }
        else if (e.target.closest?.("[data-drive-close]")) openDrawer("");
    });
    document.addEventListener("keydown", e => {
        if (e.key === "Escape" && drawer && !document.querySelector('[role=listbox],[role=dialog]')) {
            const trigger = document.querySelector('[data-drive-section="' + drawer + '"]');
            openDrawer(""); trigger?.focus();
        }
    });
    document.addEventListener("load", e => { if (e.target.tagName === "IFRAME") broadcast(e.target); }, true);
    window.addEventListener("message", e => {
        if (e.data?.type === "drive-appearance-request") {
            for (const f of document.querySelectorAll("iframe")) if (f.contentWindow === e.source) broadcast(f);
        }
    });
    new MutationObserver(changes => {
        for (const r of changes) {
            if (r.type === "characterData") visitText(r.target);
            else if (r.type === "attributes") {
                if (!r.target.closest(skip)) attribute(r.target,r.attributeName);
            } else {
                for (const n of r.addedNodes) walk(n);
                if (r.target.closest?.('[data-testid=stSidebar],.drive-rail') || Array.from(r.addedNodes).some(n =>
                    n.nodeType === 1 && (n.matches(".drive-rail") || n.querySelector(".drive-rail,.drive-drawer-title,[data-testid=stExpander]")))) scheduleRail();
            }
        }
    }).observe(document.body, {subtree:true,childList:true,characterData:true,attributes:true,attributeFilter:attrs});
    window.driveWorkbench = next => {
        current = next;
        rules = current.patterns.map(([p, r]) => [new RegExp(p, "gu"), r.replace(/\\(\d+)/g, (_, n) => "$" + n)]);
        const phrases = Object.keys(current.strings).filter(k => k.length > 1 && cjk.test(k))
            .sort((a,b) => b.length - a.length);
        segments = new RegExp(phrases.map(s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"), "gu");
        root.dataset.driveLang = current.language;
        root.dataset.driveTone = current.tone;
        root.lang = current.language === "en" ? "en" : "zh-CN";
        for (const [key,val] of [["drive_lang",current.language],["drive_tone",current.tone]])
            document.cookie = key+"="+val+"; Path=/; SameSite=Lax; Max-Age=31536000"+(location.protocol === "https:" ? "; Secure" : "");
        walk(document.body); scheduleRail();
        for (const frame of document.querySelectorAll("iframe")) broadcast(frame);
    };
    window.driveWorkbench(config);
}
