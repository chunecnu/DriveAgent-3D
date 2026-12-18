export default function ({parentElement, data, setTriggerValue}) {
    const form = parentElement.querySelector("form");
    const input = form.querySelector("textarea");
    const send = form.querySelector(".prompt-send");
    const model = form.querySelector('[data-compose="model"]');
    model.hidden = !data.model;
    model.textContent = (data.model || "").replace(/^gpt-/,"GPT-");
    for(const item of form.querySelectorAll("[data-compose]")) {
        item.onclick = () => document.dispatchEvent(new CustomEvent("drive-compose-action",{detail:item.dataset.compose}));
    }
    const focus = () => input.focus();
    document.addEventListener("drive-focus-composer",focus);
    const expand = parentElement.querySelector(".prompt-expand");
    const status = parentElement.querySelector("small");
    if (status.dataset.pending && status.dataset.pending === data.replyAck) {
        delete status.dataset.pending;
        status.textContent = "";
    }
    const placeholders = {
        "例如：切到第一人称，把前方最近的车高亮":"Switch to first person and highlight the nearest vehicle ahead",
        "比较两个模型的行人漏检并高亮差异":"Compare missed pedestrians and highlight the differences between the two models",
        "询问画面，或高亮前方最近的车…":"Ask about the scene or highlight the nearest car ahead…",
        "询问当前帧或整段回放…":"Ask about this frame or the replay…",
        "输入指令或问题…":"Enter a command or question…"
    };
    const placeholder = data.placeholder || "例如：切到第一人称，把前方最近的车高亮";
    const host = document.documentElement;
    const tr = (zh,en) => host.dataset.driveLang === "en" ? en : zh;
    input.disabled = !data.enabled;
    const nativeSizing = CSS.supports("field-sizing", "content");
    let compactHeight;
    function setExpanded(open) {
        if (open) compactHeight = input.clientHeight;
        form.toggleAttribute("data-expanded", open);
        expand.setAttribute("aria-expanded", String(open));
        expand.textContent = open ? tr("收起输入框","Collapse input") : tr("展开输入框","Expand input");
    }
    function refresh() {
        send.disabled = !data.enabled || !input.value.trim();
        if (!input.clientWidth) return;
        if (!nativeSizing) {
            const top = input.scrollTop;
            input.style.overflowY = "hidden";
            input.style.height = "auto";
            input.style.height = input.scrollHeight + "px";
            input.style.overflowY = "";
            input.scrollTop = top;
        }
        if (form.hasAttribute("data-expanded") && (!input.value || input.scrollHeight <= compactHeight + 1)) {
            setExpanded(false);
        }
        expand.hidden = !input.value || (!form.hasAttribute("data-expanded") && input.scrollHeight <= input.clientHeight + 1);
    }
    expand.onclick = () => {
        const open = !form.hasAttribute("data-expanded");
        setExpanded(open);
        refresh();
        if (open) {
            input.scrollTop = 0;
            form.scrollIntoView({block: "nearest", inline: "nearest"});
        }
    };
    let lastWidth, pending;
    const observer = new ResizeObserver(([entry]) => {
        if (entry.contentRect.width === lastWidth) return;
        lastWidth = entry.contentRect.width;
        cancelAnimationFrame(pending);
        pending = requestAnimationFrame(refresh);
    });
    observer.observe(form);
    refresh();
    input.oninput = refresh;
    // The component host owns the listener, including its teardown across rerenders.
    const draft = e => {
        if (!input.isConnected || input.disabled) return;
        input.value = e.detail;
        refresh();
        input.focus();
    };
    document.addEventListener("drive-prompt-draft", draft);
    input.onkeydown = event => {
        if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
            event.preventDefault();
            if (!send.disabled) form.requestSubmit();
        }
    };
    const receipt = parentElement.querySelector(".question-frame");
    receipt.hidden = !data.showFrame;
    const frameInfo = receipt.querySelector("strong");
    const currentPlayer = () => document.querySelector(".st-key-drive_replay_surface iframe");
    const motion = data.snapshotKind === "motion";
    function motionSnapshot(pause) {
        let snapshot;
        document.dispatchEvent(new CustomEvent("drive-motion-snapshot", {
            detail: {scope: data.scope, pause, accept: frame => { snapshot = frame; }}
        }));
        return snapshot;
    }
    let observedFrame, sendFailed=false;
    const showFrame = info => {
        if (!info || info.scope !== data.scope) return;
        observedFrame = info;
        frameInfo.textContent = (info.playlistPosition && info.scene ? info.scene + " · " : "") + tr("第 " + info.frame + " 帧","Frame " + info.frame) + (info.selection ? " · " + info.selection : "");
    };
    const frameChanged = e => {
        if (e.source === currentPlayer()?.contentWindow && e.data?.type === "driveagent:fusion-frame")
            showFrame(e.data);
    };
    const motionChanged = e => showFrame(e.detail);
    function appearance() {
        const tone = ["dark","graphite"].includes(host.dataset.driveTone) ? "dark" : "light";
        for (const element of [form,expand.parentElement,status]) element.dataset.driveTone = tone;
        model.title=tr("选择对话模型","Choose chat model");
        form.querySelector('[data-compose="examples"]').title=tr("插入示例指令","Example prompts");
        input.placeholder=tr(placeholder,placeholders[placeholder] || placeholder);
        input.setAttribute("aria-label",tr("回放问题","Replay question"));
        input.setAttribute("aria-description",tr("Enter 发送，Shift+Enter 换行。","Enter to send. Shift+Enter for a new line."));
        send.setAttribute("aria-label",tr("发送问题","Send question"));
        send.title=tr("发送问题（Enter）","Send question (Enter)");
        expand.textContent=form.hasAttribute("data-expanded") ? tr("收起输入框","Collapse input") : tr("展开输入框","Expand input");
        receipt.querySelector("span").textContent=tr("提问画面","Question frame");
        if (observedFrame) showFrame(observedFrame);
        else frameInfo.textContent=tr("等待回放","Waiting for replay");
        if (sendFailed) status.textContent=tr("请等待当前画面就绪或上一条问题回复后再发送。","Wait for the current frame or previous reply before sending.");
    }
    const appearanceObserver = new MutationObserver(appearance);
    appearanceObserver.observe(host,{attributes:true,attributeFilter:["data-drive-lang","data-drive-tone"]});
    appearance();
    if (data.showFrame) {
        if (motion) {
            showFrame(motionSnapshot(false));
            document.addEventListener("drive-motion-frame", motionChanged);
        } else {
            showFrame(currentPlayer()?.contentWindow?.driveAgentFusionStatus?.(data.scope));
            window.addEventListener("message", frameChanged);
        }
    }
    form.onsubmit = event => {
        event.preventDefault();
        if (send.disabled) return;
        const id = crypto.randomUUID?.() ?? String(performance.timeOrigin + performance.now());
        const snapshot = motion
            ? motionSnapshot(true)
            : currentPlayer()?.contentWindow?.driveAgentSnapshot?.(data.scope, id);
        if (!snapshot || snapshot.scope !== data.scope) {
            sendFailed=true;appearance();
            return;
        }
        sendFailed=false;
        status.dataset.pending = id;
        status.textContent = tr("问题已发送，正在等待分析…", "Question sent. Waiting for analysis…");
        setTriggerValue("question", {...snapshot, text:input.value.trim(), id});
        input.value = "";
        refresh();
    };
    return () => {
        document.removeEventListener("drive-prompt-draft", draft);
        document.removeEventListener("drive-focus-composer",focus);
        window.removeEventListener("message", frameChanged);
        document.removeEventListener("drive-motion-frame", motionChanged);
        appearanceObserver.disconnect();
        observer.disconnect();
        cancelAnimationFrame(pending);
    };
}
