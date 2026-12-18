"""Submit a replay question together with the keyframe visible at send time."""
from pathlib import Path

import streamlit as st


_prompt = st.components.v2.component(
    "detection_replay_prompt",
    html="""<div class="prompt-tools">
        <div class="question-frame" hidden><span>提问画面</span><strong>等待回放</strong></div>
        <button class="prompt-expand" type="button" aria-controls="replay-question"
                aria-expanded="false" hidden>展开输入框</button>
    </div>
    <form>
        <textarea id="replay-question" rows="2" aria-label="回放问题" aria-description="Enter 发送，Shift+Enter 换行。"
                  placeholder="例如：切到第一人称，把前方最近的车高亮"></textarea>
        <button class="prompt-send" type="submit" aria-label="发送问题" title="发送问题（Enter）">↑</button>
        <div class="compose-actions">
          <button type="button" data-compose="examples">+</button>
          <button type="button" data-compose="model"></button>
        </div>
    </form>
    <small role="status"></small>""",
    css="""
    form,.prompt-tools,small {--prompt-ink:#252929;--prompt-muted:#565e60;--prompt-paper:#fafaf8;
      --prompt-line:#d4d8d7;--prompt-inverse:#fff;color:var(--prompt-ink)}
    [data-drive-tone=dark] {--prompt-ink:#edf0ed;--prompt-muted:#b7bfbd;--prompt-paper:#232628;
      --prompt-line:#474e50;--prompt-inverse:#282c2e;color-scheme:dark}
    .prompt-tools {display:flex;flex-wrap:wrap;align-items:baseline;gap:0 .5rem;font-size:.75rem}
    .prompt-tools > * {margin:0 0 .4rem}
    .prompt-tools [hidden] {display:none}
    .question-frame {display:flex;gap:.5rem;align-items:baseline;flex-wrap:wrap;color:var(--prompt-ink)}
    .question-frame span {opacity:.65}
    .question-frame strong {font-weight:600;font-variant-numeric:tabular-nums}
    .prompt-expand {margin-inline-start:auto;padding:0 .2rem;background:none;border:0;
                    font:inherit;color:var(--prompt-ink);text-decoration:underline;
                    text-underline-offset:.15em;cursor:pointer}
    form {display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:end;gap:.5rem;
          padding:.375rem .5rem;margin:0;scroll-margin-block:.75rem;border-radius:3px;
          border:1px solid var(--prompt-line);background:var(--prompt-paper)}
    form:focus-within {outline:2px solid var(--prompt-ink);outline-offset:-1px}
    textarea {field-sizing:content;box-sizing:border-box;width:100%;min-width:0;min-height:3.5rem;
              max-height:9.5rem;margin:0;padding:.25rem .375rem;border:0;resize:none;
              font:inherit;font-size:1rem;line-height:1.5rem;color:var(--prompt-ink);
              background:transparent;outline:none;overflow-y:auto;overflow-x:hidden;
              overflow-wrap:anywhere;overscroll-behavior-y:contain}
    form[data-expanded] textarea {max-height:clamp(9.5rem,60dvh,30.5rem)}
    .prompt-send {min-height:2rem;min-width:2rem;border:0;border-radius:3px;
                  padding:.2rem;font:600 1.1rem/1 system-ui;cursor:pointer}
    .prompt-send:enabled {background:var(--prompt-ink);color:var(--prompt-inverse)}
    textarea::placeholder {color:var(--prompt-muted);opacity:1}
    .prompt-send:disabled {cursor:default;background:transparent;color:var(--prompt-muted)}
    small {color:var(--prompt-ink)}
    form {--prompt-ink:#20262b;--prompt-paper:#fff;--prompt-line:#dce0e3;border-radius:12px;
          position:relative;display:block;padding:10px 11px 46px;box-shadow:0 1px 4px #1b202507}
    form[data-drive-tone=dark] {--prompt-paper:#26292e;--prompt-ink:#f0f1f3;--prompt-line:#454b52}
    form:focus-within {outline:1px solid var(--prompt-muted);outline-offset:-1px}
    textarea {display:block;min-height:46px;line-height:22px;padding:0;font-size:14px}
    .prompt-send {position:absolute;right:10px;bottom:9px;border-radius:50%;min-width:29px;min-height:29px}
    .prompt-send:disabled {background:var(--prompt-ink);color:var(--prompt-inverse);opacity:.78}
    .compose-actions {display:flex;position:absolute;left:10px;bottom:9px;gap:8px;max-width:calc(100% - 56px)}
    .compose-actions button {font:500 12px/1.4 system-ui;color:var(--prompt-muted);background:none;border:0;
        cursor:pointer;padding:0 3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    .compose-actions button:first-child {border-radius:50%;border:1px solid var(--prompt-line);width:28px;height:28px;flex:none;font-size:18px}
    .compose-actions button:last-child:after {content:"⌄";margin-left:7px}
    .compose-actions button:hover {color:var(--prompt-ink)}
    """,
    js=Path(__file__).with_name("replay_prompt.js").read_text(encoding="utf-8"),
)


def replay_question(scope, count, enabled, placeholder=None, *, show_frame=False, snapshot_kind="fusion"):
    result = _prompt(
        data={"model": st.session_state.get("agent_model_selection", ""), "scope": scope,
              "enabled": enabled, "placeholder": placeholder, "showFrame": show_frame,
              "snapshotKind": snapshot_kind, "replyAck": st.session_state.get("replay_reply_ack")},
        key="detection_prompt_" + scope, on_question_change=lambda: None,
    )
    event = result.question
    if (not enabled or not isinstance(event, dict) or not event.get("id")
            or event["id"] == st.session_state.get("last_replay_question")):
        return None
    st.session_state.last_replay_question = event.get("id")
    modes = {"motion"} if snapshot_kind == "motion" else {"orbit", "driver", "follow"}
    if (event.get("scope") != scope or type(event.get("index")) is not int
            or not 0 <= event["index"] < count or not isinstance(event.get("text"), str)
            or not event["text"].strip() or event.get("mode") not in modes):
        st.session_state["replay_reply_ack"] = event["id"]
        st.warning("回放窗口已变化，请在当前窗口重新提问。")
        return None
    return event
