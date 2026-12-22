#include "phollama/webui.hpp"

namespace phollama {

const std::string& webui_favicon_svg() {
  static const std::string kSvg =
      R"SVG(<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><defs><linearGradient id="bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#2c2c32"/><stop offset="100%" stop-color="#141418"/></linearGradient><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#f5f5f7"/><stop offset="100%" stop-color="#a1a1aa"/></linearGradient></defs><rect x="2" y="2" width="60" height="60" rx="16" fill="url(#bg)" stroke="rgba(255,255,255,0.16)" stroke-width="1.5"/><path d="M19 45V19h14c7.2 0 12 3.8 12 9.8s-4.8 9.8-12 9.8h-6.8V45H19zm7.2-12.5h6.3c3.5 0 5.4-1.5 5.4-3.7s-1.9-3.7-5.4-3.7h-6.3v7.4z" fill="url(#g)"/><circle cx="46" cy="45" r="4.5" fill="#0a84ff"/></svg>)SVG";
  return kSvg;
}

const std::string& webui_index_html() {
  static const std::string kHtml = []() {
    std::string s;
    s.reserve(136000);
    s += R"HTML(<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phollama — Local AI Studio</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg">
<style>
:root[data-theme="dark"]{
  color-scheme:dark;
  --bg:#121214;
  --bg-glow:radial-gradient(1200px 560px at 50% -180px,rgba(10,132,255,.10),transparent 62%),
            radial-gradient(900px 480px at 85% 110%,rgba(94,92,230,.06),transparent 60%);
  --sidebar-bg:rgba(28,28,31,.72);
  --topbar-bg:rgba(22,22,25,.68);
  --panel:rgba(32,32,36,.78);
  --panel-solid:#1c1c1f;
  --panel2:rgba(255,255,255,.055);
  --panel2-hover:rgba(255,255,255,.09);
  --surface-elev:rgba(44,44,48,.82);
  --border:rgba(255,255,255,.085);
  --border-strong:rgba(255,255,255,.14);
  --inset-hi:inset 0 1px 0 rgba(255,255,255,.07);
  --text:#f5f5f7;
  --text-soft:#d1d1d6;
  --muted:#8e8e93;
  --accent:#0a84ff;
  --accent-soft:rgba(10,132,255,.15);
  --accent-ring:rgba(10,132,255,.28);
  --accent2:#5e5ce6;
  --user-bubble:rgba(255,255,255,.085);
  --user-bubble-border:rgba(255,255,255,.07);
  --ok:#30d158;
  --ok-soft:rgba(48,209,88,.14);
  --warn:#ffd60a;
  --warn-soft:rgba(255,214,10,.14);
  --danger:#ff453a;
  --danger-soft:rgba(255,69,58,.14);
  --code:#0d0d10;
  --composer-bg:rgba(36,36,40,.78);
  --composer-fade:linear-gradient(to top,rgba(18,18,20,.96) 55%,rgba(18,18,20,0));
  --shadow-sm:0 1px 2px rgba(0,0,0,.35);
  --shadow-md:0 8px 28px rgba(0,0,0,.38),0 2px 6px rgba(0,0,0,.28);
  --shadow-lg:0 24px 64px rgba(0,0,0,.62),0 4px 16px rgba(0,0,0,.35);
  --overlay-bg:rgba(10,10,12,.58);
  --spark-fill:rgba(10,132,255,.22);
}
:root[data-theme="light"]{
  color-scheme:light;
  --bg:#f5f5f7;
  --bg-glow:radial-gradient(1100px 520px at 50% -180px,rgba(0,122,255,.08),transparent 62%),
            radial-gradient(800px 440px at 85% 110%,rgba(88,86,214,.05),transparent 60%);
  --sidebar-bg:rgba(246,246,248,.76);
  --topbar-bg:rgba(250,250,252,.72);
  --panel:rgba(255,255,255,.82);
  --panel-solid:#ffffff;
  --panel2:rgba(0,0,0,.04);
  --panel2-hover:rgba(0,0,0,.07);
  --surface-elev:rgba(255,255,255,.94);
  --border:rgba(0,0,0,.08);
  --border-strong:rgba(0,0,0,.14);
  --inset-hi:inset 0 1px 0 rgba(255,255,255,.9);
  --text:#1d1d1f;
  --text-soft:#3a3a3c;
  --muted:#6e6e73;
  --accent:#007aff;
  --accent-soft:rgba(0,122,255,.11);
  --accent-ring:rgba(0,122,255,.22);
  --accent2:#5856d6;
  --user-bubble:rgba(0,0,0,.055);
  --user-bubble-border:rgba(0,0,0,.04);
  --ok:#28cd41;
  --ok-soft:rgba(40,205,65,.12);
  --warn:#ff9f0a;
  --warn-soft:rgba(255,159,10,.13);
  --danger:#ff3b30;
  --danger-soft:rgba(255,59,48,.11);
  --code:#f1f1f4;
  --composer-bg:rgba(255,255,255,.86);
  --composer-fade:linear-gradient(to top,rgba(245,245,247,.96) 55%,rgba(245,245,247,0));
  --shadow-sm:0 1px 2px rgba(0,0,0,.06);
  --shadow-md:0 10px 30px rgba(0,0,0,.08),0 1px 4px rgba(0,0,0,.05);
  --shadow-lg:0 24px 60px rgba(0,0,0,.16),0 4px 16px rgba(0,0,0,.08);
  --overlay-bg:rgba(235,235,240,.52);
  --spark-fill:rgba(0,122,255,.18);
}

*{box-sizing:border-box}
html,body{
  margin:0;height:100%;overflow:hidden;
  background:var(--bg);
  color:var(--text);
  font:13.5px/1.6 -apple-system,BlinkMacSystemFont,"SF Pro Text","SF Pro Display","Hiragino Sans","Hiragino Kaku Gothic ProN",system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;
  -moz-osx-font-smoothing:grayscale;
  letter-spacing:-0.006em;
}
body{background-image:var(--bg-glow);background-attachment:fixed}

/* Custom macOS-style scrollbars */
::-webkit-scrollbar{width:8px;height:8px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:rgba(142,142,147,.26);border-radius:999px;border:2px solid transparent;background-clip:content-box}
::-webkit-scrollbar-thumb:hover{background:rgba(142,142,147,.46);background-clip:content-box}

.app{display:grid;grid-template-rows:52px 1fr;height:100vh;overflow:hidden}

/* Unified macOS Toolbar */
header{
  display:flex;align-items:center;justify-content:space-between;
  padding:0 14px;
  background:var(--topbar-bg);
  backdrop-filter:blur(28px) saturate(180%);
  -webkit-backdrop-filter:blur(28px) saturate(180%);
  border-bottom:1px solid var(--border);
  gap:10px;
  z-index:10;
  position:relative;
}
.brand{display:flex;align-items:center;gap:9px;font-weight:600;font-size:13.5px;letter-spacing:-0.015em;min-width:0}
.brand img{border-radius:6px;box-shadow:var(--shadow-sm)}
.brand-name{color:var(--text);white-space:nowrap}
.badge{
  display:inline-flex;align-items:center;gap:5px;
  font-size:11px;font-weight:500;padding:2px 8px;border-radius:999px;
  background:var(--panel2);color:var(--muted);
  border:1px solid var(--border);
  letter-spacing:0;
}
.badge::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor;opacity:.85}
.badge.online{background:var(--ok-soft);color:var(--ok);border-color:rgba(48,209,88,.24)}
.badge.offline{background:var(--danger-soft);color:var(--danger);border-color:rgba(255,69,58,.24)}

.controls{display:flex;align-items:center;gap:5px;flex-wrap:nowrap;min-width:0;overflow-x:auto;scrollbar-width:none}
.controls::-webkit-scrollbar{display:none}

/* Controls */
button,select,input,textarea{
  font:inherit;
  color:var(--text);
  background:var(--panel2);
  border:1px solid var(--border);
  border-radius:9px;
  padding:5px 10px;
  transition:background .16s ease,border-color .16s ease,box-shadow .16s ease,color .16s ease,transform .1s ease;
}
button{cursor:pointer;white-space:nowrap;font-weight:500;font-size:12.5px}
button:hover{background:var(--panel2-hover);border-color:var(--border-strong)}
button:active{transform:scale(.98)}
button.primary{
  background:var(--accent);color:#fff;border:1px solid rgba(255,255,255,.12);
  font-weight:600;
  box-shadow:0 1px 2px rgba(0,0,0,.2),inset 0 1px 0 rgba(255,255,255,.22);
}
button.primary:hover{filter:brightness(1.08);border-color:rgba(255,255,255,.2)}
button.active-tab{
  background:var(--accent-soft);color:var(--accent);
  border-color:rgba(10,132,255,.32);
}
button.danger{border-color:rgba(255,69,58,.32);color:var(--danger);background:var(--danger-soft)}
button.danger:hover{border-color:var(--danger)}
button.sm{font-size:11.5px;padding:3px 9px;border-radius:7px}

/* Toolbar ghost buttons */
header .controls button{
  background:transparent;border-color:transparent;color:var(--text-soft);
  padding:5px 9px;border-radius:8px;font-size:12.5px;
}
header .controls button:hover{background:var(--panel2-hover);color:var(--text)}
header .controls button.active-tab{background:var(--accent-soft);color:var(--accent);border-color:transparent}
#toggleSidebarBtn{
  width:28px;height:28px;padding:0;display:inline-flex;align-items:center;justify-content:center;
  background:transparent;border-color:transparent;color:var(--muted);border-radius:7px;font-size:15px;
}
#toggleSidebarBtn:hover{background:var(--panel2-hover);color:var(--text)}
#modelSelect{
  background-color:var(--panel2);
  border:1px solid var(--border);
  border-radius:9px;
  padding:4px 26px 4px 10px;
  font-size:12.5px;font-weight:500;
  max-width:210px;min-width:120px;flex-shrink:1;
  text-overflow:ellipsis;
  box-shadow:var(--shadow-sm);
}
#modelSelect:hover{background-color:var(--panel2-hover);border-color:var(--border-strong)}

select{
  -webkit-appearance:none;appearance:none;
  padding-right:26px;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%238e8e93' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E");
  background-repeat:no-repeat;
  background-position:right 8px center;
  background-size:12px 12px;
}
select:focus,input:focus,textarea:focus{
  outline:none;border-color:var(--accent);
  box-shadow:0 0 0 2.5px var(--accent-ring);
}

/* Main 3-column Shell */
.shell{display:grid;grid-template-columns:252px minmax(0,1fr) 286px;min-height:0;overflow:hidden}
.shell.has-preview{grid-template-columns:228px minmax(0,1fr) minmax(0,1fr) 272px}
.shell.has-workspace{grid-template-columns:228px minmax(0,1fr) 276px 272px}
.shell.has-preview.has-workspace{grid-template-columns:200px minmax(0,1fr) minmax(0,1fr) 260px 256px}
.shell.sidebar-hidden{grid-template-columns:minmax(0,1fr) 286px}
.shell.sidebar-hidden.has-preview{grid-template-columns:minmax(0,1fr) minmax(0,1fr) 272px}
.shell.sidebar-hidden.has-workspace{grid-template-columns:minmax(0,1fr) 276px 272px}
.shell.sidebar-hidden.has-preview.has-workspace{grid-template-columns:minmax(0,1fr) minmax(0,1fr) 260px 256px}

/* macOS Translucent Sidebar */
.sidebar{
  display:flex;flex-direction:column;min-width:0;
  background:var(--sidebar-bg);
  backdrop-filter:blur(28px) saturate(180%);
  -webkit-backdrop-filter:blur(28px) saturate(180%);
  border-right:1px solid var(--border);
  min-height:0;padding:12px 10px 10px;gap:9px;
}
.shell.sidebar-hidden .sidebar{display:none}
#newChatBtn{
  width:100%;height:34px;border-radius:10px;
  background:var(--surface-elev);color:var(--text);
  border:1px solid var(--border-strong);
  font-weight:600;font-size:12.5px;letter-spacing:-0.01em;
  box-shadow:var(--inset-hi),var(--shadow-sm);
}
#newChatBtn:hover{background:var(--panel2-hover);border-color:var(--border-strong);filter:none}
#threadSearch{
  font-size:12px;padding:6px 10px;border-radius:9px;
  background:var(--panel2);border-color:transparent;
}
#threadSearch::placeholder{color:var(--muted)}
#threadSearch:focus{background:var(--panel2-hover);border-color:var(--accent)}
.sidebar-section-label{
  font-size:10.5px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;
  color:var(--muted);padding:4px 8px 0;
}
.thread-list{flex:1;overflow-y:auto;scrollbar-gutter:stable;display:flex;flex-direction:column;gap:2px;padding-right:2px}
.thread-item{
  display:flex;align-items:center;justify-content:space-between;gap:6px;
  padding:7px 10px;border-radius:9px;cursor:pointer;
  border:1px solid transparent;font-size:12.5px;color:var(--text-soft);
  transition:background .14s ease,color .14s ease;
}
.thread-item:hover{background:var(--panel2);color:var(--text)}
.thread-item.active{
  background:var(--panel2-hover);color:var(--text);font-weight:500;
  border-color:var(--border);box-shadow:var(--inset-hi);
}
.thread-title{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1}
.thread-del{
  opacity:0;font-size:13px;padding:0 5px;border:none;background:transparent;
  color:var(--muted);border-radius:6px;transition:opacity .12s,color .12s,background .12s;
}
.thread-item:hover .thread-del,.thread-item.active .thread-del{opacity:.7}
.thread-del:hover{opacity:1;color:var(--danger);background:var(--danger-soft)}

.sidebar-footer{border-top:1px solid var(--border);padding-top:9px;display:flex;flex-direction:column;gap:6px}
.version-row{display:flex;align-items:center;justify-content:center;gap:8px;font-size:11px;color:var(--muted)}
.version-label{font-family:ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:center}
.update-notice{
  display:none;padding:6px 10px;border-radius:9px;
  border:1px solid rgba(10,132,255,.32);background:var(--accent-soft);
  color:var(--text);font-size:11.5px;text-decoration:none;
  align-items:center;justify-content:space-between;gap:6px;
}
.update-notice.show{display:flex}
.update-notice:hover{border-color:var(--accent)}
.update-notice-sub{color:var(--accent);font-weight:600;white-space:nowrap}

/* Chat Canvas */
.chat-pane{
  display:flex;flex-direction:column;min-height:0;min-width:0;overflow:hidden;position:relative;
  background:transparent;
}
.drop-overlay{
  display:none;position:absolute;inset:14px;
  border:2px dashed var(--accent);border-radius:18px;
  background:rgba(18,18,22,.78);backdrop-filter:blur(12px);
  z-index:20;align-items:center;justify-content:center;
  font-size:15px;font-weight:600;color:var(--accent);
}
.drop-overlay.show{display:flex}
.arena-bar{
  display:none;align-items:center;gap:8px;padding:8px 18px;
  background:var(--topbar-bg);backdrop-filter:blur(20px);
  border-bottom:1px solid var(--border);font-size:12px;flex-wrap:wrap;
  min-width:0;max-width:100%;overflow:hidden;
}
#fusionBar{flex-wrap:nowrap}
.arena-bar.show{display:flex}

.messages{
  flex:1;overflow-y:auto;
  overflow-anchor:none;
  scrollbar-gutter:stable both-edges;
  padding:28px 20px 18px;
  display:flex;flex-direction:column;gap:20px;
}
@supports not (scrollbar-gutter:stable both-edges){
  .messages{overflow-y:scroll;padding:28px 20px 18px 28px}
}

/* Welcome Hero */
.welcome-hero{
  margin:auto;max-width:560px;width:100%;
  display:flex;flex-direction:column;align-items:center;text-align:center;
  padding:24px 16px 40px;gap:14px;
}
.welcome-icon{
)HTML";
    s += R"HTML(  width:56px;height:56px;border-radius:16px;
  box-shadow:var(--shadow-md);
}
.welcome-title{
  margin:0;font-size:24px;font-weight:600;letter-spacing:-0.028em;color:var(--text);
}
.welcome-sub{
  margin:0;font-size:13.5px;line-height:1.6;color:var(--muted);max-width:460px;
}
.welcome-chips{
  display:flex;flex-wrap:wrap;justify-content:center;gap:8px;margin-top:8px;
}
.welcome-chip{
  font-size:12px;padding:7px 13px;border-radius:999px;
  background:var(--panel2);border:1px solid var(--border);color:var(--text-soft);
  box-shadow:var(--shadow-sm);
}
.welcome-chip:hover{background:var(--panel2-hover);border-color:var(--border-strong);color:var(--text);transform:translateY(-1px)}

/* Editorial Messages (no boxy borders!) */
.msg{
  max-width:780px;width:100%;margin:0 auto;
  padding:2px 4px;border-radius:0;border:none;background:transparent;
}
.msg.user{
  align-self:flex-end;margin:0 auto;max-width:780px;
  display:flex;flex-direction:column;align-items:flex-end;
}
.msg.user .msg-body{
  background:var(--user-bubble);
  border:1px solid var(--user-bubble-border);
  box-shadow:var(--inset-hi),var(--shadow-sm);
  border-radius:18px 18px 6px 18px;
  padding:10px 15px;
  max-width:min(620px,86%);
  color:var(--text);
}
.msg.assistant .msg-body{
  color:var(--text-soft);font-size:14px;line-height:1.68;
}
.msg-role{
  font-size:11px;font-weight:500;letter-spacing:.01em;color:var(--muted);
  margin-bottom:5px;display:flex;justify-content:space-between;align-items:center;gap:8px;
  width:100%;
}
.msg-role > span:first-child{font-weight:600;color:var(--muted)}
.msg-actions{
  display:flex;align-items:center;gap:2px;margin-top:4px;
  opacity:0;pointer-events:none;transition:opacity .15s ease;
}
.msg.user .msg-actions{justify-content:flex-end;padding-right:2px}
.msg.assistant .msg-actions{justify-content:flex-start}
.msg:hover .msg-actions,.msg:focus-within .msg-actions{opacity:1;pointer-events:auto}
.msg.streaming .msg-actions{display:none}
.msg-act-btn{
  width:26px;height:26px;padding:0;border-radius:7px;
  display:inline-flex;align-items:center;justify-content:center;
  background:transparent;border:1px solid transparent;color:var(--muted);
  transition:background .14s ease,color .14s ease,border-color .14s ease;
}
.msg-act-btn svg{width:14px;height:14px;display:block;pointer-events:none}
.msg-act-btn:hover{background:var(--panel2-hover);color:var(--text);border-color:var(--border)}
.msg-act-btn.copied{color:var(--ok)}
.msg-meta{font-family:ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;font-size:10.5px;color:var(--muted)}
.msg-body{white-space:pre-wrap;word-break:break-word}

/* Markdown Typography */
.md{white-space:normal}
.md p{margin:0 0 11px}.md>:last-child{margin-bottom:0}
.md h1,.md h2,.md h3,.md h4,.md h5,.md h6{margin:16px 0 8px;line-height:1.3;font-weight:600;letter-spacing:-0.02em;color:var(--text)}
.md h1{font-size:1.32em}.md h2{font-size:1.18em}.md h3{font-size:1.06em}.md h4,.md h5,.md h6{font-size:1em}
.md ul,.md ol{margin:6px 0 12px;padding-left:22px}.md li{margin:4px 0}
.md code{
  font:12.5px ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;
  background:var(--panel2);border:1px solid var(--border);
  border-radius:6px;padding:1.5px 5.5px;color:var(--text);
}
.md blockquote{
  margin:8px 0 12px;padding:4px 14px;
  border-left:2.5px solid var(--accent);color:var(--muted);
  background:var(--panel2);border-radius:0 8px 8px 0;
}
.md hr{border:0;border-top:1px solid var(--border);margin:16px 0}
.md a{color:var(--accent);text-decoration:none}
.md a:hover{text-decoration:underline}
.md-table{overflow-x:auto;margin:10px 0;border:1px solid var(--border);border-radius:10px}
.md table{border-collapse:collapse;font-size:13px;width:100%}
.md th,.md td{border-bottom:1px solid var(--border);padding:8px 12px;text-align:left;vertical-align:top}
.md tr:last-child td{border-bottom:none}
.md th{background:var(--panel2);font-weight:600;color:var(--text)}

/* Arena */
.arena-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px;width:100%;max-width:1100px;margin:0 auto}
.arena-ij-prefix{display:flex;flex-direction:column;gap:10px;margin-bottom:10px}
.msg-interject-pre .think-card{margin-bottom:0}
.arena-col{
  border:1px solid var(--border);border-radius:14px;
  background:var(--panel2);padding:12px 14px;min-width:0;
  box-shadow:var(--inset-hi);
}
.arena-col-head{
  display:flex;justify-content:space-between;align-items:center;
  font-size:11.5px;color:var(--accent);font-weight:600;
  margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid var(--border);
}

/* Thinking Disclosure */
.think-card{
  margin:4px 0 12px;padding:7px 12px;border-radius:11px;
  background:var(--panel2);border:1px solid var(--border);
}
details.think{
  margin:4px 0 12px;padding:7px 12px;border-radius:11px;
  background:var(--panel2);border:1px solid var(--border);
}
.think-card > details.think{margin:0;padding:0;border:0;background:transparent}
details.think summary{cursor:pointer;color:var(--muted);font-size:12px;font-weight:500;user-select:none;list-style:none;outline:none}
details.think summary::-webkit-details-marker{display:none}
details.think summary:hover{color:var(--text)}
details.think summary:focus-visible{outline:2px solid var(--accent-ring);outline-offset:2px;border-radius:4px}
.think-sum-head{display:flex;align-items:center;gap:6px}
.think-sum-head::before{content:"\25B8";display:inline-block;font-size:11px;width:10px;transition:transform .14s ease}
details.think[open] .think-sum-head::before{transform:rotate(90deg)}
details.think pre{margin:8px 0 2px;white-space:pre-wrap;word-break:break-word;font-size:12px;line-height:1.55;color:var(--muted);font-family:ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace}
.think-live-tail{
  display:none;margin:8px 0 2px;max-height:calc(12px * 1.55 * 4);overflow:hidden;
  cursor:pointer;white-space:pre-wrap;word-break:break-word;font-size:12px;line-height:1.55;
  color:var(--muted);font-family:ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;
}
.think-card.is-thinking > details.think:not([open]) + .think-live-tail{display:block}

/* Progress / Typing */
.typing-indicator{display:inline-flex;align-items:center;gap:8px;padding:6px 2px;color:var(--muted);font-size:12.5px}
.typing-dots{display:inline-flex;align-items:center;gap:4px}
.typing-dots span{width:5px;height:5px;border-radius:50%;background:var(--accent);opacity:.35;animation:phPulse 1.2s ease-in-out infinite}
.typing-dots span:nth-child(2){animation-delay:.2s}
.typing-dots span:nth-child(3){animation-delay:.4s}
@keyframes phPulse{0%,80%,100%{transform:scale(.75);opacity:.3}40%{transform:scale(1.15);opacity:1}}
.wait-wrap{display:flex;flex-direction:column;gap:7px;padding:6px 2px;max-width:340px}
.wait-bar{height:4px;border-radius:999px;background:var(--panel2);overflow:hidden}
.wait-bar-fill{height:100%;background:var(--accent);transition:width .25s ease;border-radius:999px}
.wait-bar-fill.indet{width:35%;animation:phIndet 1.25s ease-in-out infinite}
@keyframes phIndet{0%{transform:translateX(-110%)}100%{transform:translateX(310%)}}
.fusion-status-live{display:flex;flex-direction:column;gap:6px;padding:4px 0}
.fusion-status-row{display:flex;align-items:center;gap:8px;font-size:12.5px;font-weight:500}
.fusion-shimmer{
  background:linear-gradient(90deg,var(--accent) 0%,#7dd3fc 45%,#e0f2fe 50%,#7dd3fc 55%,var(--accent) 100%);
  background-size:220% 100%;
  -webkit-background-clip:text;background-clip:text;color:transparent;
  animation:phTextShimmer 1.6s linear infinite;
}
@keyframes phTextShimmer{0%{background-position:200% 0}100%{background-position:-20% 0}}
.fusion-pct{font-family:ui-monospace,"SF Mono",Menlo,monospace;font-size:11.5px;color:var(--accent);margin-left:auto}
.fusion-ok{color:var(--ok);font-weight:600}
.fusion-err{color:var(--danger);font-weight:500}

/* Code Block (Xcode / Terminal inspired) */
.code-wrap{
  margin:12px 0;border:1px solid var(--border);border-radius:12px;
  overflow:hidden;background:var(--code);box-shadow:var(--shadow-sm);
}
.code-head{
  display:flex;justify-content:space-between;align-items:center;
  padding:6px 12px;background:var(--panel2);border-bottom:1px solid var(--border);
  font-size:11px;font-weight:500;color:var(--muted);
  font-family:ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;
}
.code-wrap pre{margin:0;padding:13px 14px;overflow-x:auto;font:12.5px/1.55 ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;color:var(--text)}

/* Floating Glass Composer */
.attach-bar{display:flex;flex-wrap:wrap;gap:6px;padding:0 28px 6px;max-width:836px;width:100%;margin:0 auto}
.attach-bar:empty{display:none}
.attach-chip{
  display:inline-flex;align-items:center;gap:6px;font-size:12px;
  padding:3px 10px;border-radius:999px;
  background:var(--panel2);border:1px solid var(--border);box-shadow:var(--shadow-sm);
}
.composer{
  padding:10px 28px 18px;
  background:var(--composer-fade);
  border-top:none;
}
.composer-box{
  max-width:780px;margin:0 auto;
  display:flex;align-items:flex-end;gap:8px;
  padding:7px 8px 7px 9px;
  border-radius:18px;
  border:1px solid var(--border-strong);
  background:var(--composer-bg);
  backdrop-filter:blur(28px) saturate(180%);
  -webkit-backdrop-filter:blur(28px) saturate(180%);
  box-shadow:var(--shadow-md),var(--inset-hi);
  transition:border-color .16s ease,box-shadow .16s ease;
}
.composer-box:focus-within{
  border-color:rgba(10,132,255,.55);
  box-shadow:var(--shadow-md),0 0 0 2.5px var(--accent-ring),var(--inset-hi);
}
.composer-box textarea{
  flex:1;border:none;background:transparent;outline:none;box-shadow:none;
  resize:none;padding:6px 4px;line-height:22px;min-height:34px;max-height:180px;overflow-y:auto;
  font-size:14px;
}
.composer-box textarea:focus{box-shadow:none;border:none}
.composer-box textarea::placeholder{color:var(--muted)}
.icon-btn{
  width:34px;height:34px;padding:0;display:inline-flex;align-items:center;justify-content:center;
  border-radius:50%;flex-shrink:0;font-size:19px;line-height:1;
  background:transparent;border-color:transparent;color:var(--muted);
}
.icon-btn svg{width:16px;height:16px;display:block;pointer-events:none}
.icon-btn:hover{background:var(--panel2-hover);border-color:transparent;color:var(--text)}
.icon-btn:disabled{opacity:.38;cursor:not-allowed;background:transparent}
.icon-btn.recording{
  color:var(--danger);background:var(--danger-soft);border-color:rgba(255,69,58,.4);
  animation:phMicPulse 1.3s ease-in-out infinite;
}
.icon-btn.recording:hover{color:var(--danger);background:var(--danger-soft)}
@keyframes phMicPulse{
  0%,100%{box-shadow:0 0 0 0 rgba(255,69,58,.32)}
  50%{box-shadow:0 0 0 5px rgba(255,69,58,0)}
}
.voice-banner{
  display:none;max-width:780px;width:100%;margin:0 auto 8px;
  min-height:50px;padding:7px 8px 7px 15px;border-radius:18px;
  background:var(--danger-soft);border:1px solid rgba(255,69,58,.32);
  align-items:center;justify-content:space-between;gap:10px;
  font-size:12.5px;color:var(--text);
}
.voice-banner.show{display:flex}
.voice-banner #voiceStopBtn{height:34px;padding:0 14px;border-radius:999px;font-size:12.5px}
.voice-banner-left{display:flex;align-items:center;gap:8px;min-width:0}
.voice-dot{
  width:8px;height:8px;border-radius:50%;background:var(--danger);flex-shrink:0;
  animation:phPulse 1.1s ease-in-out infinite;
}
.undo-bar{
  display:none;max-width:780px;width:100%;margin:0 auto 8px;
  min-height:50px;padding:7px 8px 7px 15px;border-radius:18px;
  background:var(--panel2);border:1px solid var(--border);
  box-shadow:var(--inset-hi),var(--shadow-sm);
  align-items:center;justify-content:space-between;gap:10px;font-size:12.5px;color:var(--text-soft);
}
.undo-bar.show{display:flex}
.undo-bar.ok{border-color:rgba(48,209,88,.35);background:var(--ok-soft);color:var(--text)}
.undo-bar-actions{display:flex;align-items:center;gap:6px;flex-shrink:0}
.undo-bar-actions button{height:34px;padding:0 14px;border-radius:999px;font-size:12.5px}
.attach-thumb{width:24px;height:24px;object-fit:cover;border-radius:5px;flex-shrink:0}
.msg-images{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
.msg-image-thumb{max-width:220px;max-height:180px;border-radius:8px;border:1px solid var(--border);object-fit:cover}
.msg.system-summary{
  max-width:780px;width:100%;margin:0 auto;
  min-height:50px;padding:11px 14px;border-radius:16px;
  background:var(--panel2);border:1px solid var(--border);
  box-shadow:var(--inset-hi);
}
.msg.system-summary details.sys-sum-det summary{
  cursor:pointer;list-style:none;outline:none;display:flex;align-items:center;justify-content:space-between;
  gap:8px;font-size:12px;font-weight:500;color:var(--text-soft);user-select:none;
}
.msg.system-summary details.sys-sum-det summary:focus-visible{outline:2px solid var(--accent-ring);outline-offset:2px;border-radius:6px}
.msg.system-summary details.sys-sum-det summary::-webkit-details-marker{display:none}
.sys-sum-left{display:flex;align-items:center;gap:8px;min-width:0;flex-wrap:wrap}
.sys-sum-badge{
  font-size:10.5px;font-weight:600;padding:2px 8px;border-radius:999px;
  color:var(--accent);background:var(--accent-soft);border:1px solid rgba(10,132,255,.28);
  white-space:nowrap;
}
.sys-sum-body{
  margin-top:10px;padding-top:10px;border-top:1px solid var(--border);
  font-size:12.5px;line-height:1.58;color:var(--text-soft);
  overflow-wrap:anywhere;word-break:break-word;overflow-x:auto;
}
.compact-progress-card{
  max-width:780px;width:100%;margin:0 auto;
  padding:13px 15px;border-radius:14px;
  background:var(--panel2);border:1px solid rgba(10,132,255,.34);
  box-shadow:var(--inset-hi),var(--shadow-sm);
  display:flex;flex-direction:column;gap:8px;
}
.compact-progress-head{display:flex;align-items:center;justify-content:space-between;gap:10px}
.compact-progress-title{display:flex;align-items:center;gap:8px;font-size:13px;font-weight:600;min-width:0}
.compact-progress-meta{
  font-size:11.5px;color:var(--muted);
  font-family:ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;
  display:flex;align-items:center;gap:10px;flex-wrap:wrap;
}
.compact-preview{
  padding:9px 11px;border-radius:9px;background:var(--code);border:1px solid var(--border);
  font:12px/1.5 ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;
  color:var(--text-soft);white-space:pre-wrap;word-break:break-word;
  max-height:140px;overflow-y:auto;
}
.toast{
  position:fixed;left:50%;top:62px;transform:translate(-50%,-10px);
  padding:8px 16px;border-radius:999px;
  background:var(--panel-solid);border:1px solid var(--border-strong);
  box-shadow:var(--shadow-lg),var(--inset-hi);
  color:var(--text);font-size:12.5px;font-weight:500;
  opacity:0;pointer-events:none;z-index:80;max-width:min(540px,90vw);
  text-align:center;transition:opacity .18s ease,transform .18s ease;
}
.toast.show{opacity:1;transform:translate(-50%,0)}
.toast.ok{border-color:rgba(48,209,88,.4);color:var(--ok)}
.toast.warn{border-color:rgba(255,214,10,.4);color:var(--warn)}
.toast.error{border-color:rgba(255,69,58,.45);color:var(--danger)}
.hud-toggle-row{
  display:flex;align-items:center;justify-content:space-between;gap:6px;
  font-size:11.5px;color:var(--muted);padding-top:2px;flex-wrap:nowrap;
}
.hud-check{display:inline-flex;align-items:center;gap:5px;cursor:pointer;color:var(--text-soft);font-size:11.5px;white-space:nowrap;flex-shrink:0}
.workspace-pane{
)HTML";
    s += R"HTML(  display:none;flex-direction:column;border-left:1px solid var(--border);
  background:var(--sidebar-bg);backdrop-filter:blur(28px) saturate(180%);
  -webkit-backdrop-filter:blur(28px) saturate(180%);
  min-height:0;min-width:0;overflow:hidden;
}
.shell.has-workspace .workspace-pane{display:flex}
.workspace-head{
  display:flex;justify-content:space-between;align-items:center;gap:6px;
  padding:9px 12px;border-bottom:1px solid var(--border);font-size:12px;font-weight:600;
}
.workspace-head-btns{display:flex;align-items:center;gap:4px}
.workspace-toolbar{padding:8px 10px 6px;border-bottom:1px solid var(--border)}
.workspace-toolbar input{width:100%;font-size:11.5px;padding:5px 9px}
.workspace-list{
  flex:1;overflow-y:auto;scrollbar-gutter:stable;padding:8px 8px;display:flex;flex-direction:column;gap:2px;min-height:90px;
}
.ws-file-btn{
  width:100%;text-align:left;padding:6px 9px;border-radius:8px;border:1px solid transparent;
  background:transparent;color:var(--text-soft);font-size:11.5px;font-weight:500;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap;display:flex;align-items:center;gap:6px;
}
.ws-file-btn:hover{background:var(--panel2-hover);color:var(--text);border-color:transparent}
.ws-file-btn.active{background:var(--accent-soft);color:var(--accent);border-color:rgba(10,132,255,.28)}
.ws-kind-tag{
  font-size:9.5px;font-weight:600;padding:1px 5px;border-radius:5px;
  background:var(--panel2);border:1px solid var(--border);color:var(--muted);flex-shrink:0;text-transform:uppercase;
}
.ws-empty{font-size:11.5px;color:var(--muted);line-height:1.5;padding:10px 8px}
.workspace-preview-wrap{
  display:none;flex-direction:column;border-top:1px solid var(--border);
  max-height:46%;min-height:120px;background:var(--code);
}
.workspace-preview-wrap.show{display:flex}
.ws-preview-head{
  display:flex;align-items:center;justify-content:space-between;gap:6px;
  padding:6px 10px;border-bottom:1px solid var(--border);background:var(--panel2);
  font-size:11px;color:var(--muted);
}
.ws-preview-name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-family:ui-monospace,"SF Mono",Menlo,monospace}
.ws-preview{
  flex:1;overflow:auto;padding:9px 10px;margin:0;
  white-space:pre-wrap;word-break:break-word;
  font:11px/1.5 ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;color:var(--text-soft);
}
.ws-preview img{max-width:100%;border-radius:8px;border:1px solid var(--border);display:block}
.send-btn{
  height:34px;padding:0 15px;border-radius:999px;flex-shrink:0;
  display:inline-flex;align-items:center;justify-content:center;font-size:12.5px;
}

/* Live Preview Split Pane */
.preview-pane{display:none;flex-direction:column;min-width:0;min-height:0;overflow:hidden;border-left:1px solid var(--border);background:var(--sidebar-bg)}
.shell.has-preview .preview-pane{display:flex}
.preview-head{
  display:flex;justify-content:space-between;align-items:center;
  padding:9px 14px;border-bottom:1px solid var(--border);font-size:12px;font-weight:600;
}
iframe#previewFrame{flex:1;width:100%;border:0;background:#fff}

/* macOS Inspector Right Panel (HUD) */
.hud{
  border-left:1px solid var(--border);
  background:var(--sidebar-bg);
  backdrop-filter:blur(28px) saturate(180%);
  -webkit-backdrop-filter:blur(28px) saturate(180%);
  padding:14px 12px;
  min-width:0;min-height:0;
  overflow-y:auto;scrollbar-gutter:stable;
  display:flex;flex-direction:column;gap:14px;
}
.card{
  background:var(--panel2);
  border:1px solid var(--border);
  border-radius:14px;
  padding:12px;
  box-shadow:var(--inset-hi);
}
.card h3{
  margin:0 0 10px;font-size:10.5px;font-weight:600;
  text-transform:uppercase;letter-spacing:.05em;color:var(--muted);
  display:flex;justify-content:space-between;align-items:center;
}
.metrics{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.metric{
  background:transparent;border:none;border-radius:9px;padding:6px 4px;
}
.metric .k{font-size:10.5px;color:var(--muted);font-weight:500}
.metric .v{
  font-size:15px;font-weight:600;margin-top:1px;letter-spacing:-0.02em;
  color:var(--text);font-variant-numeric:tabular-nums;
}
svg.spark{
  width:100%;height:52px;display:block;margin-top:8px;
  background:transparent;border-radius:10px;border:none;
}
.endpoint-row{
  display:flex;justify-content:space-between;align-items:center;gap:6px;
  padding:4px 0;font-size:11.5px;color:var(--muted);
  border-bottom:1px solid var(--border);
}
.endpoint-row:last-child{border-bottom:none;padding-bottom:0}
.endpoint-row code{
  font:11px ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;
  color:var(--text-soft);background:transparent;border:none;padding:0;
}

/* macOS Sheet Modals */
.modal-bg{
  display:none;position:fixed;inset:0;
  background:var(--overlay-bg);
  backdrop-filter:blur(14px) saturate(140%);
  -webkit-backdrop-filter:blur(14px) saturate(140%);
  align-items:center;justify-content:center;padding:24px;z-index:50;
}
.modal-bg.open{display:flex}
.modal{
  background:var(--surface-elev);
  border:1px solid var(--border-strong);
  border-radius:18px;
  max-width:780px;width:100%;max-height:85vh;overflow-y:auto;scrollbar-gutter:stable;
  padding:20px 22px;
  box-shadow:var(--shadow-lg),var(--inset-hi);
}
.modal-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.modal-head h2{letter-spacing:-0.02em;font-weight:600}
.modal-sub{font-size:12.5px;color:var(--muted);margin:0 0 14px;line-height:1.55}
.tool-item{
  border:1px solid var(--border);border-radius:12px;
  padding:11px 12px;margin-bottom:8px;background:var(--panel2);
}
.tool-head{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.tool-where{font-size:11px;color:var(--muted);padding:2px 8px;border-radius:999px;border:1px solid var(--border);background:var(--panel2)}
.tool-item pre{margin:8px 0 0;padding:9px 11px;border-radius:9px;background:var(--code);overflow-x:auto;font-size:12px;user-select:all;font-family:ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace}
.fit-Optimal{color:var(--ok);border-color:rgba(48,209,88,.35);background:var(--ok-soft)}
.fit-Tight{color:var(--warn);border-color:rgba(255,214,10,.35);background:var(--warn-soft)}
.fit-TooLarge{color:var(--danger);border-color:rgba(255,69,58,.35);background:var(--danger-soft)}
.prog-bar{height:5px;border-radius:999px;background:var(--panel2);overflow:hidden;margin-top:8px}
.prog-fill{height:100%;background:linear-gradient(90deg,var(--accent),var(--ok));width:0%;transition:width .18s ease}

/* Tool Cards inside Chat */
details.tool-card{margin:6px 0 8px;padding:8px 11px;border-radius:11px;background:var(--panel2);border:1px solid var(--border)}
details.tool-card summary{cursor:pointer;font-size:12px;font-weight:500;display:flex;align-items:center;justify-content:space-between;gap:8px;list-style:none;outline:none}
details.tool-card summary:focus-visible{outline:2px solid var(--accent-ring);outline-offset:2px;border-radius:6px}
)HTML";
    s += R"HTML(details.tool-card summary::-webkit-details-marker{display:none}
details.tool-card pre{margin:8px 0 0;padding:9px 11px;border-radius:8px;background:var(--code);overflow-x:auto;font:12px/1.48 ui-monospace,"SF Mono",SFMono-Regular,Menlo,monospace;white-space:pre-wrap;word-break:break-word;max-height:280px;overflow-y:auto}
.msg.tool{
  background:var(--panel2);border:1px solid var(--border);
  border-radius:13px;padding:10px 13px;max-width:780px;width:100%;margin:0 auto;
}
.tool-status{font-size:10.5px;padding:2px 8px;border-radius:999px;border:1px solid var(--border);font-weight:600}
.tool-status.running{color:var(--accent);border-color:rgba(10,132,255,.35);background:var(--accent-soft)}
.tool-status.approval{color:var(--warn);border-color:rgba(255,214,10,.35);background:var(--warn-soft)}
.tool-status.done{color:var(--ok);border-color:rgba(48,209,88,.35);background:var(--ok-soft)}
.tool-status.denied,.tool-status.error{color:var(--danger);border-color:rgba(255,69,58,.35);background:var(--danger-soft)}
.tool-approval-bar{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-top:8px;padding-top:8px;border-top:1px solid var(--border)}

/* macOS Segmented Tab Bar */
.tab-bar{
  display:inline-flex;gap:3px;padding:3px;border-radius:10px;
  background:var(--panel2);border:1px solid var(--border);
  margin-bottom:14px;flex-wrap:wrap;
}
.tab-btn{font-size:12px;padding:5px 12px;border:none;background:transparent;border-radius:7px;color:var(--muted)}
.tab-btn:hover{color:var(--text);background:transparent}
.tab-btn.active-tab{background:var(--surface-elev);color:var(--text);box-shadow:var(--shadow-sm);border:none}
.tab-panel{display:none}
.tab-panel.active{display:block}
.tool-row{
  display:flex;align-items:flex-start;justify-content:space-between;gap:10px;
  padding:10px 12px;border:1px solid var(--border);border-radius:12px;
  background:var(--panel2);margin-bottom:7px;
}
.tool-row-main{flex:1;min-width:0}
.tool-row-ctrl{display:flex;align-items:center;gap:8px;flex-shrink:0}
.tool-meta-line{font-size:11.5px;color:var(--muted);margin-top:3px;word-break:break-word}
.pill-badge{font-size:10.5px;padding:1px 7px;border-radius:999px;border:1px solid var(--border);color:var(--muted);background:var(--panel2)}
.cap-banner{
  font-size:12px;padding:9px 12px;border-radius:11px;border:1px solid var(--border);
  background:var(--panel2);margin-bottom:12px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;
}
.form-grid{display:grid;gap:8px;padding:12px;border:1px solid var(--border);border-radius:12px;background:var(--panel2);margin-bottom:12px}

@media(max-width:1080px){
  .shell,.shell.has-preview,.shell.has-workspace,.shell.has-preview.has-workspace{grid-template-columns:minmax(0,1fr)}
  .sidebar,.hud,.preview-pane,.workspace-pane{display:none}
  .messages{padding:18px 8px}
  .composer{padding:8px 16px 14px}
}
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <button id="toggleSidebarBtn" class="sm" title="Toggle chat history sidebar">☰</button>
      <img src="/favicon.svg" width="22" height="22" alt="Phollama">
      <span class="brand-name">Phollama</span>
      <span class="badge" id="statusBadge">Connecting…</span>
    </div>
    <div class="controls">
      <select id="modelSelect" title="Select active model"><option value="">Loading models…</option></select>
      <button id="toolsBtn" title="Tools &amp; MCP settings">Tools</button>
      <button id="compactBtn" title="Compact earlier conversation messages">Compact</button>
      <button id="workspaceBtn" title="Toggle Workspace &amp; Deliverables sidebar">Workspace</button>
      <button id="arenaBtn" title="Compare 2 models side-by-side on the same prompt">Arena</button>
      <button id="fusionBtn" title="Combine multiple models (Weight Merge, Logit/Proxy Tuning, Think Relay, MoA)">Fusion</button>
      <button id="modelsBtn" title="Browse curated models, check RAM fit, and pull directly">Models</button>
      <button id="setupBtn" title="Open first-run setup wizard and storage disk selector">Setup</button>
      <button id="connectBtn" title="Copy commands to connect Claude Code, Codex, Cursor, etc.">Connect Agents</button>
      <button id="keyBtn" title="Set Bearer API key" style="display:none">API Key</button>
      <button id="themeBtn" title="Toggle Dark/Light theme">Theme</button>
    </div>
  </header>

  <div class="shell" id="shell">
    <aside class="sidebar">
      <button id="newChatBtn" class="primary">+ New Chat</button>
      <input id="threadSearch" placeholder="Search chats…">
      <div class="sidebar-section-label">Conversations</div>
      <div class="thread-list" id="threadList"></div>
      <div class="sidebar-footer" id="sidebarFooter">
        <a class="update-notice" id="updateNotice" href="#" target="_blank" rel="noopener noreferrer" title="Open release notes on GitHub">
          <span id="updateNoticeText">Update available</span>
          <span class="update-notice-sub" id="updateNoticeTag"></span>
        </a>
        <div class="version-row">
          <span class="version-label" id="versionLabel">Phollama</span>
          <button id="copyUpdateCmdBtn" class="sm" style="display:none;font-size:10.5px;padding:2px 6px" title="Copy update command">Copy cmd</button>
        </div>
      </div>
    </aside>

    <section class="chat-pane" id="chatPane">
      <div class="drop-overlay" id="dropOverlay">Drop images, code, text, JSON, or Markdown files to attach</div>
      <div class="arena-bar" id="arenaBar">
        <b>Arena</b>
        <span style="color:var(--muted)">Model A</span>
        <select id="arenaModelA"></select>
        <span style="color:var(--muted)">vs</span>
        <span style="color:var(--muted)">Model B</span>
        <select id="arenaModelB"></select>
      </div>
      <div class="arena-bar" id="fusionBar">
        <b>Fusion</b>
        <span id="fusionBarText" style="color:var(--muted);flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></span>
        <button id="fusionEditBtn" class="sm">Configure</button>
        <button id="fusionOffBtn" class="sm">Disable</button>
      </div>
      <div class="messages" id="messages"></div>
      <div class="attach-bar" id="attachBar"></div>
      <div class="composer">
        <div id="undoRewindBar" class="undo-bar">
          <span id="undoBarText">Conversation rewound.</span>
          <div class="undo-bar-actions">
            <button id="undoRewindBtn" class="sm primary">Undo</button>
            <button id="dismissUndoBtn" class="sm">Dismiss</button>
          </div>
        </div>
        <div class="voice-banner" id="voiceBanner">
          <div class="voice-banner-left">
            <span class="voice-dot"></span>
            <span id="voiceBannerText">Listening…</span>
          </div>
          <button id="voiceStopBtn" class="sm danger">Stop</button>
        </div>
        <div class="composer-box">
          <input type="file" id="fileInput" multiple style="display:none">
          <button id="attachBtn" class="icon-btn" title="Attach images, code, or text files (or drag &amp; drop / paste)" aria-label="Attach files"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg></button>
          <textarea id="prompt" rows="1" placeholder="Message Phollama…"></textarea>
          <button id="micBtn" class="icon-btn" title="Voice dictation" aria-label="Voice dictation"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/><line x1="8" y1="22" x2="16" y2="22"/></svg></button>
          <button id="sendBtn" class="primary send-btn">Send</button>
          <button id="stopBtn" class="danger send-btn" style="display:none">Stop</button>
        </div>
      </div>
    </section>

    <aside id="workspaceSidebar" class="workspace-pane">
      <div class="workspace-head">
        <span title="Workspace &amp; Deliverables" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">Workspace</span>
        <div class="workspace-head-btns">
          <button id="refreshWorkspaceBtn" class="sm" title="Refresh workspace files">Refresh</button>
          <button id="closeWorkspaceBtn" class="sm" title="Close Workspace sidebar">×</button>
        </div>
      </div>
      <div class="workspace-toolbar">
        <input id="workspaceFilter" placeholder="Filter files…">
      </div>
      <div id="workspaceFilesList" class="workspace-list"></div>
      <div id="workspacePreviewWrap" class="workspace-preview-wrap">
        <div class="ws-preview-head">
          <span id="workspacePreviewName" class="ws-preview-name"></span>
          <div style="display:flex;gap:4px;flex-shrink:0">
            <button id="wsCopyBtn" class="sm" style="display:none">Copy</button>
            <button id="wsAttachBtn" class="sm" style="display:none">Attach</button>
          </div>
        </div>
        <div id="workspacePreview" class="ws-preview"></div>
      </div>
    </aside>

    <section class="preview-pane" id="previewPane">
      <div class="preview-head">
        <span>Live Code Preview</span>
        <button id="closePreviewBtn" class="sm">Close</button>
      </div>
      <iframe id="previewFrame" sandbox="allow-scripts"></iframe>
    </section>

    <aside class="hud">
      <div class="card">
        <h3>Telemetry <span style="display:flex;gap:8px;align-items:center"><span id="gpuBadge" style="font-weight:600"></span><span id="kvHitsBadge" style="font-weight:600;color:var(--ok)"></span></span></h3>
        <div class="metrics">
          <div class="metric"><div class="k">Decode</div><div class="v" id="mTps">0.0 tok/s</div></div>
          <div class="metric"><div class="k">Prefill</div><div class="v" id="mPrefill">0.0 tok/s</div></div>
          <div class="metric"><div class="k">Spec Accept</div><div class="v" id="mSpec">0.0%</div></div>
          <div class="metric"><div class="k">Process Mem</div><div class="v" id="mRss">0 MiB</div></div>
        </div>
        <svg class="spark" id="sparkSvg" viewBox="0 0 280 52" preserveAspectRatio="none">
          <defs>
            <linearGradient id="sparkGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.28"/>
              <stop offset="100%" stop-color="var(--accent)" stop-opacity="0.0"/>
            </linearGradient>
          </defs>
          <polygon id="sparkArea" fill="url(#sparkGrad)" points="0,52 280,52 280,52 0,52"/>
          <polyline id="sparkLine" fill="none" stroke="var(--accent)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" points="0,48 280,48"/>
        </svg>
      </div>

      <div class="card">
        <h3>
          Controls
          <button id="clearKvBtn" class="sm" title="Clear Radix KV prefix cache">Clear KV</button>
        </h3>
        <div style="display:grid;gap:9px">
          <label style="font-size:11.5px;color:var(--muted)">Thinking Budget
            <select id="thinkBudget" style="width:100%;margin-top:4px">
              <option value="-1">Auto (Within Max Tok)</option>
              <option value="0">Off (No-Think / Fastest)</option>
              <option value="256">256 tokens (Quick)</option>
              <option value="1024">1024 tokens (Balanced)</option>
              <option value="4096">4096 tokens (Deep)</option>
            </select>
          </label>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
            <label style="font-size:11px;color:var(--muted)">Temp <input id="tempInput" type="number" min="0" max="2" step="0.1" value="0.7" style="width:100%;margin-top:4px;padding:5px 7px"></label>
            <label style="font-size:11px;color:var(--muted)">Max Tok <input id="maxTokInput" type="number" min="16" max="32768" step="64" value="4096" style="width:100%;margin-top:4px;padding:5px 7px"></label>
            <label style="font-size:11px;color:var(--muted)">Rep Pen <input id="repPenInput" type="number" min="1" max="2" step="0.05" value="1.0" title="Repetition penalty (1.0 = model default / off, e.g. 1.05-1.15 to discourage loops)" style="width:100%;margin-top:4px;padding:5px 7px"></label>
            <label style="font-size:11px;color:var(--muted)">Pres Pen <input id="presPenInput" type="number" min="0" max="2" step="0.1" value="0.0" title="Presence penalty (0.0 = off, e.g. 0.5-1.5 to discourage repetition loops)" style="width:100%;margin-top:4px;padding:5px 7px"></label>
          </div>
          <div style="display:flex;gap:12px;flex-wrap:wrap;font-size:11px;color:var(--muted)">
            <label style="display:inline-flex;align-items:center;gap:5px;cursor:pointer" title="Continuous concept space reasoning inside &lt;think&gt;"><input id="softThinkChk" type="checkbox"> Soft Thinking (F9)</label>
            <label style="display:inline-flex;align-items:center;gap:5px;cursor:pointer" title="Compiler/LSP in-turn KV rewind verification for generated code"><input id="verifyCodeChk" type="checkbox"> Verify Code (F6)</label>
          </div>
          <div id="ctxHint" style="font-size:11px;color:var(--muted);line-height:1.4"></div>
          <label style="font-size:11.5px;color:var(--muted)">System Prompt
            <select id="sysPreset" style="width:100%;margin-top:4px">
              <option value="">None (Model Default)</option>
              <option value="You are a senior systems engineer. Answer concisely with accurate, production-ready code.">Senior Coder</option>
              <option value="Respond concisely and clearly in the user's language. State the conclusion first and include only necessary examples.">Concise Assistant</option>
              <option value="Review the user's code strictly for bugs, race conditions, and security issues. List concrete fixes.">Strict Code Reviewer</option>
            </select>
            <textarea id="sysPrompt" rows="2" placeholder="Optional custom system prompt…" style="width:100%;margin-top:6px;font-size:12px"></textarea>
          </label>
          <label style="font-size:11.5px;color:var(--muted)">Voice Language
            <select id="voiceLang" style="width:100%;margin-top:4px">
              <option value="">Auto (Browser Default)</option>
              <option value="en-US">English (en-US)</option>
)HTML";
    s += R"HTML(              <option value="ja-JP">日本語 (ja-JP)</option>
              <option value="zh-CN">中文 (zh-CN)</option>
            </select>
          </label>
          <div class="hud-toggle-row">
            <label class="hud-check" title="Automatically compact older messages when approaching context limit"><input type="checkbox" id="autoCompactChk"> Auto-compact</label>
            <select id="compactEffortSel" title="Compaction reasoning effort" style="font-size:11px;padding:3px 20px 3px 7px;min-width:0;max-width:118px">
              <option value="off">Effort: Off</option>
              <option value="low">Effort: Low</option>
              <option value="medium">Effort: Medium</option>
              <option value="high">Effort: High</option>
            </select>
          </div>
        </div>
      </div>

      <div class="card">
        <h3>Endpoints</h3>
        <div style="display:grid;gap:1px">
          <div class="endpoint-row"><span>OpenAI</span><code>/v1/chat/completions</code></div>
          <div class="endpoint-row"><span>Anthropic</span><code>/v1/messages</code></div>
          <div class="endpoint-row"><span>Ollama</span><code>/api/chat</code></div>
          <div class="endpoint-row"><span>Catalog</span><code>/v1/catalog</code></div>
          <div class="endpoint-row"><span>Metrics</span><code>/metrics</code></div>
        </div>
      </div>
    </aside>
  </div>
</div>

<div class="modal-bg" id="connectModal">
  <div class="modal">
    <div class="modal-head">
      <h2 style="margin:0;font-size:16px">Connect Coding Agents to Phollama</h2>
      <button id="closeConnectBtn">Close</button>
    </div>
    <p class="modal-sub">Keep this Phollama server running. For <b>CLI tools</b>, click <b>Copy</b> and paste into a <b>new terminal tab</b>. For <b>IDEs</b>, paste the Base URL into app/extension settings.</p>
    <div id="connectList"></div>
  </div>
</div>

<div class="modal-bg" id="modelsModal">
  <div class="modal">
    <div class="modal-head">
      <h2 style="margin:0;font-size:16px">Model Manager &amp; Hardware Fit</h2>
      <button id="closeModelsBtn">Close</button>
    </div>
    <p class="modal-sub" id="hwSummary">Inspecting local hardware…</p>
    <div style="display:flex;gap:8px;margin-bottom:12px">
      <input id="customPullInput" placeholder="Alias or HF repo (e.g. qwen2.5-coder:7b or org/repo:Q4_K_M)" style="flex:1">
      <button id="customPullBtn" class="primary">Pull Model</button>
    </div>
    <div id="pullStatusBox" style="display:none;margin-bottom:12px" class="tool-item">
)HTML";
    s += R"HTML(      <div class="tool-head"><b id="pullStatusLabel">Pulling…</b><span id="pullStatusPct" class="tool-where">0%</span></div>
      <div class="prog-bar"><div class="prog-fill" id="pullProgFill"></div></div>
    </div>
    <div id="storageManagerBox" class="tool-item" style="margin-bottom:12px">
      <div class="tool-head">
        <div><b>Model Storage</b> <span id="modelsDirDisplay" class="tool-where" style="margin-left:6px">Loading…</span></div>
        <button id="changeDiskBtn" class="sm">Change Disk</button>
      </div>
      <div id="localModelsList" style="margin-top:8px;display:flex;flex-direction:column;gap:6px"></div>
    </div>
    <div id="catalogList"></div>
  </div>
</div>

<style>
.wiz-steps{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin:10px 0 16px}
.wiz-step{padding:7px 8px;border-radius:10px;border:1px solid var(--border);background:var(--panel2);font-size:11.5px;color:var(--muted);text-align:center;font-weight:500}
.wiz-step.active{color:var(--text);border-color:var(--accent);background:var(--accent-soft)}
.wiz-step.done{color:var(--ok);border-color:rgba(48,209,88,.28);background:var(--ok-soft)}
.hw-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:8px;margin:10px 0}
.hw-card{padding:10px 12px;border-radius:12px;border:1px solid var(--border);background:var(--panel2)}
.hw-card .k{font-size:11px;color:var(--muted);margin-bottom:3px}
.hw-card .v{font-size:13.5px;font-weight:600;color:var(--text)}
.vol-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;margin:10px 0}
.vol-card{padding:11px 12px;border-radius:12px;border:1px solid var(--border);background:var(--panel2);cursor:pointer;text-align:left;transition:border-color .15s,background .15s}
.vol-card:hover{border-color:var(--border-strong);background:var(--panel2-hover)}
.vol-card.selected{border-color:var(--accent);background:var(--accent-soft)}
.vol-head{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:4px;font-weight:600;font-size:13px;color:var(--text)}
.vol-meta{font-size:11.5px;color:var(--muted);line-height:1.45}
.wiz-foot{display:flex;align-items:center;justify-content:space-between;margin-top:16px;padding-top:12px;border-top:1px solid var(--border);gap:8px}
</style>

<div class="modal-bg" id="setupWizardModal">
  <div class="modal" style="max-width:740px">
    <div class="modal-head">
      <h2 style="margin:0;font-size:16px">Phollama Setup Wizard</h2>
      <button id="closeWizardBtn">Close</button>
    </div>
    <div class="wiz-steps" id="wizStepBar">
      <div class="wiz-step active" data-step="1">1. Hardware</div>
      <div class="wiz-step" data-step="2">2. Storage Disk</div>
      <div class="wiz-step" data-step="3">3. Download Model</div>
      <div class="wiz-step" data-step="4">4. Start Chatting</div>
    </div>

    <div id="wizPane1">
      <p class="modal-sub">Phollama diagnosed your system to recommend models that run smoothly.</p>
      <div class="hw-grid" id="wizHwGrid"></div>
      <div class="tool-item" id="wizHwNote" style="font-size:12.5px;color:var(--text-soft)">Checking hardware acceleration…</div>
    </div>

    <div id="wizPane2" style="display:none">
      <p class="modal-sub">Choose which disk stores downloaded models. External SSDs or secondary drives work great.</p>
      <div class="vol-grid" id="wizVolGrid"></div>
      <div style="display:flex;gap:8px;margin-top:10px;align-items:center">
        <input id="wizModelsDirInput" placeholder="/path/to/models" style="flex:1">
        <button id="wizPickFolderBtn" class="sm" style="display:none">Browse…</button>
      </div>
      <label style="display:flex;align-items:center;gap:8px;margin-top:10px;font-size:12.5px;color:var(--text-soft);cursor:pointer">
        <input type="checkbox" id="wizMoveExistingChk">
        <span>Move existing local models to this directory (verified copy before cleanup)</span>
      </label>
      <div id="wizMoveStatusBox" class="tool-item" style="display:none;margin-top:10px">
        <div class="tool-head"><b id="wizMoveLabel">Moving models…</b><span id="wizMovePct" class="tool-where">0%</span></div>
        <div class="prog-bar"><div class="prog-fill" id="wizMoveFill"></div></div>
      </div>
      <div id="wizStorageMsg" style="font-size:12px;color:var(--muted);margin-top:8px"></div>
    </div>

    <div id="wizPane3" style="display:none">
      <p class="modal-sub">Pick a recommended model for your hardware, or enter any HuggingFace GGUF/SafeTensors spec.</p>
      <div style="display:flex;gap:8px;margin-bottom:10px">
        <input id="wizPullInput" placeholder="e.g. qwen3:8b or org/repo:Q4_K_M" style="flex:1">
        <button id="wizPullBtn" class="primary">Download</button>
      </div>
      <div id="wizPullStatusBox" class="tool-item" style="display:none;margin-bottom:10px">
        <div class="tool-head"><b id="wizPullLabel">Downloading…</b><span id="wizPullPct" class="tool-where">0%</span></div>
        <div class="prog-bar"><div class="prog-fill" id="wizPullFill"></div></div>
      </div>
      <div id="wizRecList" style="display:flex;flex-direction:column;gap:8px;max-height:280px;overflow-y:auto"></div>
    </div>

    <div id="wizPane4" style="display:none">
      <p class="modal-sub">Setup is complete. Your hardware, storage disk, and model configuration are saved locally.</p>
      <div class="tool-item" id="wizFinishSummary" style="font-size:12.5px;line-height:1.65;color:var(--text-soft)"></div>
    </div>

    <div class="wiz-foot">
      <button id="wizBackBtn" style="visibility:hidden">Back</button>
      <div style="display:flex;gap:8px">
        <button id="wizSkipBtn" style="display:none">Skip Download</button>
        <button id="wizNextBtn" class="primary">Next</button>
      </div>
    </div>
  </div>
</div>

<div class="modal-bg" id="toolsModal">
  <div class="modal" style="max-width:860px">
    <div class="modal-head">
      <h2 style="margin:0;font-size:16px">Tools, Local Workspace &amp; MCP Manager</h2>
      <button id="closeToolsBtn">Close</button>
    </div>
    <div class="tab-bar" id="toolsTabBar">
      <button class="tab-btn active-tab" data-tab="builtin">Built-in &amp; Local</button>
      <button class="tab-btn" data-tab="mcp">MCP Servers</button>
      <button class="tab-btn" data-tab="safety">Safety &amp; Policies</button>
    </div>

    <div class="tab-panel active" id="tabPanel-builtin">
      <div class="cap-banner">
        <span id="serverToolsCapBanner">Checking server tool capabilities…</span>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <button id="presetSafeToolsBtn" class="sm">Enable Safe (Browser + Web)</button>
          <button id="presetAllToolsBtn" class="sm">Enable All Available</button>
          <button id="presetDisableToolsBtn" class="sm">Disable All</button>
          <button id="refreshToolsBtn" class="sm">Refresh</button>
        </div>
      </div>
      <div style="font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:8px 0 6px">Browser Built-in Tools</div>
      <div id="browserToolsList"></div>
      <div style="font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:12px 0 6px">Server Tools (Web Search/Fetch &amp; Local Workspace)</div>
      <div id="serverToolsList"></div>
      <div style="font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:12px 0 6px">Local Skills (SKILL.md)</div>
      <div id="localSkillsList" style="font-size:12px;color:var(--muted)">Loading…</div>
    </div>

    <div class="tab-panel" id="tabPanel-mcp">
      <div class="form-grid">
        <div style="font-weight:600;font-size:13px">Connect an MCP Server</div>
        <div style="display:grid;grid-template-columns:1fr 140px;gap:8px">
          <input id="mcpNameInput" placeholder="Server name (e.g. filesystem, docs)">
          <select id="mcpTransportSelect">
            <option value="http">HTTP / SSE</option>
            <option value="stdio">stdio (local)</option>
          </select>
        </div>
        <div id="mcpHttpFields" style="display:grid;gap:6px">
          <input id="mcpUrlInput" placeholder="MCP Endpoint URL (e.g. http://127.0.0.1:3001/mcp)">
          <textarea id="mcpHeadersInput" rows="2" placeholder='Optional Headers JSON (e.g. {"Authorization": "Bearer ..."})' style="font-size:12px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace"></textarea>
        </div>
        <div id="mcpStdioFields" style="display:none;gap:6px">
          <div id="mcpStdioHint" style="font-size:11.5px;color:var(--muted)"></div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
            <input id="mcpCommandInput" placeholder="Command (e.g. npx, python3, uvx)">
            <input id="mcpArgsInput" placeholder='Args JSON or space-sep (e.g. ["-y","@modelcontextprotocol/server-memory"])'>
          </div>
          <textarea id="mcpEnvInput" rows="2" placeholder='Optional Env JSON (e.g. {"API_KEY": "..."})' style="font-size:12px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace"></textarea>
        </div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
          <span id="mcpAddStatus" style="font-size:12px;color:var(--muted)"></span>
          <button id="mcpConnectBtn" class="primary sm">Connect MCP Server</button>
        </div>
      </div>
      <div id="mcpServerList"></div>
    </div>

    <div class="tab-panel" id="tabPanel-safety">
      <div class="tool-item">
        <div class="tool-head">
          <b>Approval Policy for Write, Shell &amp; External MCP Tools</b>
          <select id="defaultApprovalSelect">
            <option value="ask">Ask before running (Recommended)</option>
            <option value="auto">Auto-run without prompt</option>
          </select>
        </div>
        <p class="modal-sub" style="margin:6px 0 0">Read-only tools (browser time/calc, attachment search, web search/fetch, list/read/search files) run automatically by default. Write, shell, and MCP tools ask for approval unless set to Auto or approved for the active chat.</p>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button id="clearSessionApprovalsBtn" class="sm">Clear Chat Approvals</button>
        <button id="resetToolsCfgBtn" class="sm danger">Reset Tool Settings</button>
      </div>
    </div>
  </div>
</div>

<div class="modal-bg" id="fusionModal">
  <div class="modal" style="max-width:780px">
    <div class="modal-head">
      <h2 style="margin:0;font-size:16px">Model Fusion Studio</h2>
      <button id="closeFusionBtn">Close</button>
    </div>
    <p class="modal-sub">Combine multiple models using on-the-fly weight merging, token-level logit fusion / Proxy Tuning, or cross-architecture multi-stage orchestration.</p>
    <div class="tab-bar" id="fusionTabBar">
      <button class="tab-btn active-tab" data-ftab="weight">Weight Merge</button>
      <button class="tab-btn" data-ftab="logit">Logit / Proxy Tuning</button>
      <button class="tab-btn" data-ftab="relay">Think Relay</button>
      <button class="tab-btn" data-ftab="moa">Mixture-of-Agents</button>
    </div>

    <div class="tab-panel active" id="ftabPanel-weight">
      <div class="form-grid">
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px">
          <label style="font-size:11.5px;color:var(--muted)">Method
            <select id="wmMethod" style="width:100%;margin-top:4px">
              <option value="linear">Linear / Task Arithmetic</option>
              <option value="slerp">SLERP (2 models)</option>
            </select>
          </label>
          <label style="font-size:11.5px;color:var(--muted)">Dense Quant
            <select id="wmDenseQuant" style="width:100%;margin-top:4px">
              <option value="none">Preserve / Default</option>
              <option value="q4_0">Q4_0</option>
              <option value="q4_k">Q4_K</option>
              <option value="q8_0">Q8_0</option>
            </select>
          </label>
          <label style="font-size:11.5px;color:var(--muted)">Alias (Optional)
            <input id="wmAlias" placeholder="e.g. my-merged-model" style="width:100%;margin-top:4px">
          </label>
        </div>
        <div id="wmModelsList" style="display:grid;gap:6px"></div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <button id="wmAddModelBtn" class="sm">+ Add Model</button>
          <label id="wmSlerpWrap" style="display:none;font-size:11.5px;color:var(--muted);align-items:center;gap:6px">SLERP t
            <input id="wmSlerpT" type="number" min="0" max="1" step="0.05" value="0.5" style="width:74px">
          </label>
          <label id="wmWeightsWrap" style="display:flex;font-size:11.5px;color:var(--muted);align-items:center;gap:6px">Weights
            <input id="wmWeights" placeholder="0.5,0.5" style="width:130px">
          </label>
          <button id="wmBuildBtn" class="primary sm" style="margin-left:auto">Build &amp; Activate Merged Model</button>
        </div>
        <div id="wmStatus" style="font-size:12px;color:var(--muted)"></div>
      </div>
    </div>

    <div class="tab-panel" id="ftabPanel-logit">
      <div class="form-grid">
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;align-items:end">
          <label style="font-size:11.5px;color:var(--muted)">Mode
            <select id="lgMode" style="width:100%;margin-top:4px">
              <option value="logit_ensemble">Weighted Logit Ensemble (2+ models)</option>
              <option value="proxy_tuning">Proxy Tuning: Base + &alpha;&middot;(Expert &minus; SmallBase)</option>
            </select>
          </label>
          <label style="font-size:11.5px;color:var(--muted);display:flex;align-items:center;gap:6px;padding-bottom:6px">
            <input id="lgNormLogprobs" type="checkbox" checked> Normalize via Log-Softmax
          </label>
        </div>
        <div id="lgEnsembleBox" style="display:grid;gap:6px">
          <div id="lgModelsList" style="display:grid;gap:6px"></div>
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
            <button id="lgAddModelBtn" class="sm">+ Add Model</button>
            <label style="font-size:11.5px;color:var(--muted)">Weights <input id="lgWeights" placeholder="0.5,0.5" style="width:130px"></label>
          </div>
        </div>
        <div id="lgProxyBox" style="display:none;gap:6px">
          <label style="font-size:11.5px;color:var(--muted)">Base Model (Large Target)<select id="pxBase" style="width:100%;margin-top:4px"></select></label>
          <label style="font-size:11.5px;color:var(--muted)">Expert Model (Small Tuned)<select id="pxExpert" style="width:100%;margin-top:4px"></select></label>
          <label style="font-size:11.5px;color:var(--muted)">Anti-Expert Model (Small Base)<select id="pxAnti" style="width:100%;margin-top:4px"></select></label>
          <label style="font-size:11.5px;color:var(--muted)">Alpha (&alpha;)<input id="pxAlpha" type="number" step="0.1" value="1.0" style="width:90px;margin-left:8px"></label>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <input id="lgAlias" placeholder="Alias (optional)" style="width:170px">
          <button id="lgUseLiveBtn" class="sm" style="margin-left:auto">Use Live in Chat</button>
          <button id="lgSaveBtn" class="primary sm">Save Virtual Model</button>
        </div>
        <div id="lgStatus" style="font-size:12px;color:var(--muted)"></div>
      </div>
    </div>

    <div class="tab-panel" id="ftabPanel-relay">
      <div class="form-grid">
        <label style="font-size:11.5px;color:var(--muted)">Stage 1: Reasoner (&lt;think&gt;)<select id="trReasoner" style="width:100%;margin-top:4px"></select></label>
        <label style="font-size:11.5px;color:var(--muted)">Stage 2: Writer (Final Answer)<select id="trWriter" style="width:100%;margin-top:4px"></select></label>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <input id="trAlias" placeholder="Alias (optional)" style="width:170px">
          <button id="trUseLiveBtn" class="sm" style="margin-left:auto">Use Live in Chat</button>
          <button id="trSaveBtn" class="primary sm">Save Virtual Model</button>
        </div>
        <div id="trStatus" style="font-size:12px;color:var(--muted)"></div>
      </div>
    </div>

    <div class="tab-panel" id="ftabPanel-moa">
      <div class="form-grid">
        <div id="moaProposersList" style="display:grid;gap:6px"></div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <button id="moaAddProposerBtn" class="sm">+ Add Proposer</button>
          <label style="font-size:11.5px;color:var(--muted);display:flex;align-items:center;gap:6px">Proposer Max Tok
            <input id="moaPropTokens" type="number" min="32" max="4096" step="32" value="192" style="width:82px">
          </label>
        </div>
        <label style="font-size:11.5px;color:var(--muted)">Aggregator Model<select id="moaAggregator" style="width:100%;margin-top:4px"></select></label>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
          <input id="moaAlias" placeholder="Alias (optional)" style="width:170px">
          <button id="moaUseLiveBtn" class="sm" style="margin-left:auto">Use Live in Chat</button>
          <button id="moaSaveBtn" class="primary sm">Save Virtual Model</button>
        </div>
        <div id="moaStatus" style="font-size:12px;color:var(--muted)"></div>
      </div>
    </div>

    <div style="font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:12px 0 6px">Registered Fused Models</div>
    <div id="registeredFusedList" style="display:grid;gap:6px"></div>
  </div>
</div>

<iframe id="calcSandbox" sandbox="allow-scripts" style="display:none"></iframe>
<div id="toast" class="toast" role="status" aria-live="polite"></div>

<script>
)HTML";
    s += R"HTML((() => {
  const $ = id => document.getElementById(id);
  const STORAGE_KEY = 'phollama_threads_v1';
  const messagesEl = $('messages');
  const promptEl = $('prompt');
  const sendBtn = $('sendBtn');
  const stopBtn = $('stopBtn');
  const modelSelect = $('modelSelect');
  const statusBadge = $('statusBadge');
  const shell = $('shell');
  const previewFrame = $('previewFrame');

  let threads = [];
  let activeThreadId = null;
  let loadedModels = [];
  let modelCtxMap = {};
  let modelSamplingMap = {};
  let modelMetaMap = {};
  let activeLiveFusion = null;
  let tempUserEdited = false;
  let repPenUserEdited = false;
  let presPenUserEdited = false;
  let telemetryCtx = 0;
  let attachments = [];
  let arenaMode = false;
  let aborters = [];
  let tpsHistory = [];

  const TOOLS_CFG_KEY = 'phollama_tools_cfg_v2';
  const BROWSER_TOOLS = [
    {
      name: 'get_current_time',
      display_name: 'Current Date & Time',
      description: 'Get the current local date, time, timezone, and ISO timestamp from the browser.',
      category: 'browser',
      source: 'browser',
      requires_approval: false,
      default_enabled: true,
      parameters: {type: 'object', properties: {timezone: {type: 'string', description: 'Optional IANA timezone (e.g. Asia/Tokyo, UTC)'}}}
    },
    {
      name: 'calculate',
      display_name: 'Calculator (Sandboxed JS)',
      description: 'Evaluate a mathematical expression inside a sandboxed browser iframe (supports Math functions like sqrt, sin, cos, pow, log, PI).',
      category: 'browser',
      source: 'browser',
      requires_approval: false,
      default_enabled: true,
      parameters: {type: 'object', properties: {expression: {type: 'string', description: 'Math/JS expression to evaluate'}}, required: ['expression']}
    },
    {
      name: 'search_attachments',
      display_name: 'Search Attached Files',
      description: 'Search text across files attached to the current chat thread.',
      category: 'browser',
      source: 'browser',
      requires_approval: false,
      default_enabled: true,
      parameters: {type: 'object', properties: {query: {type: 'string', description: 'Text substring to search (empty lists attached filenames)'}}, required: []}
    }
  ];

  let toolPrefs = {enabled: true, toolChoice: 'auto', maxSteps: 8, defaultApproval: 'ask', perTool: {}};
  let serverToolsData = {capabilities: {}, tools: [], mcp_servers: []};
  let serverToolsReady = null;
  let sessionApprovals = {};
  let pendingToolPrompts = new Map();
  let calcPending = new Map();
  let calcSeq = 1;

  function loadToolState() {
    try {
      const raw = JSON.parse(localStorage.getItem(TOOLS_CFG_KEY) || 'null');
      if (raw && typeof raw === 'object') {
        toolPrefs = {
          enabled: typeof raw.enabled === 'boolean' ? raw.enabled : true,
          toolChoice: ['auto', 'required', 'none'].includes(raw.toolChoice) ? raw.toolChoice : 'auto',
          maxSteps: Number.isFinite(raw.maxSteps) ? Math.min(20, Math.max(1, raw.maxSteps)) : 8,
          defaultApproval: raw.defaultApproval === 'auto' ? 'auto' : 'ask',
          perTool: (raw.perTool && typeof raw.perTool === 'object') ? raw.perTool : {}
        };
      }
    } catch (_) {}
  }
  function saveToolState() {
    try { localStorage.setItem(TOOLS_CFG_KEY, JSON.stringify(toolPrefs)); } catch (_) {}
  }

  function initCalcSandbox() {
    const frame = $('calcSandbox');
    if (!frame || frame.dataset.ready) return;
    frame.dataset.ready = '1';
    frame.srcdoc = '<!doctype html><html><body><script>' +
      'window.addEventListener("message",function(e){' +
      'var d=e.data||{};if(!d.id)return;' +
      'try{' +
      'var fn=new Function("with(Math){return ("+String(d.expr||"")+")}");' +
      'var v=fn();' +
      'parent.postMessage({type:"ph_calc_res",id:d.id,ok:true,result:typeof v==="object"?JSON.stringify(v):String(v)},"*");' +
      '}catch(err){' +
      'parent.postMessage({type:"ph_calc_res",id:d.id,ok:false,error:err&&err.message?err.message:String(err)},"*");' +
      '}});' +
      '<\/script></body></html>';
    window.addEventListener('message', e => {
      const d = e.data;
      if (!d || d.type !== 'ph_calc_res' || !calcPending.has(d.id)) return;
      const p = calcPending.get(d.id);
      calcPending.delete(d.id);
      clearTimeout(p.timer);
      if (d.ok) p.resolve(d.result);
      else p.reject(new Error(d.error || 'Calculation failed'));
    });
  }

  function runSandboxedCalc(expr) {
    initCalcSandbox();
    const frame = $('calcSandbox');
    if (!frame || !frame.contentWindow) return Promise.reject(new Error('Calculator sandbox unavailable'));
    return new Promise((resolve, reject) => {
      const id = 'c_' + (calcSeq++);
      const timer = setTimeout(() => {
        if (calcPending.has(id)) {
          calcPending.delete(id);
          reject(new Error('Calculator timed out'));
        }
      }, 2000);
      calcPending.set(id, {resolve, reject, timer});
      frame.contentWindow.postMessage({id, expr}, '*');
    });
  }

  function disableAllKnownToolPrefs() {
    if (!toolPrefs.perTool) toolPrefs.perTool = {};
    BROWSER_TOOLS.forEach(t => {
      toolPrefs.perTool[t.name] = Object.assign({}, toolPrefs.perTool[t.name], {enabled: false});
    });
    (serverToolsData.tools || []).forEach(t => {
      toolPrefs.perTool[t.name] = Object.assign({}, toolPrefs.perTool[t.name], {enabled: false});
    });
    (serverToolsData.mcp_servers || []).forEach(srv => {
      (srv.tools || []).forEach(mt => {
        if (mt && mt.exposed_name) {
          toolPrefs.perTool[mt.exposed_name] = Object.assign({}, toolPrefs.perTool[mt.exposed_name], {enabled: false});
        }
      });
    });
  }
  function getToolPref(name, defaultEnabled, defaultPolicy) {
    const p = toolPrefs.perTool && toolPrefs.perTool[name];
    return {
      enabled: toolPrefs.enabled ? ((p && typeof p.enabled === 'boolean') ? p.enabled : defaultEnabled) : false,
      policy: (p && (p.policy === 'auto' || p.policy === 'ask')) ? p.policy : defaultPolicy
    };
  }
  function setToolPref(name, patch) {
    if (!toolPrefs.perTool) toolPrefs.perTool = {};
    const wasMasterDisabled = !toolPrefs.enabled;
    if (patch && patch.enabled === true && wasMasterDisabled) {
      disableAllKnownToolPrefs();
      toolPrefs.enabled = true;
    }
    const prev = toolPrefs.perTool[name] || {};
    toolPrefs.perTool[name] = Object.assign({}, prev, patch);
    if (patch && patch.enabled === false && collectActiveTools().apiTools.length === 0) {
      toolPrefs.enabled = false;
    }
    saveToolState();
    if (wasMasterDisabled && toolPrefs.enabled) renderToolsModalLists();
    updateToolsHud();
  }

  function collectActiveTools() {
    const apiTools = [];
    const byName = new Map();
    const counts = {browser: 0, web: 0, local: 0, mcp: 0, custom: 0};

    BROWSER_TOOLS.forEach(t => {
      const pref = getToolPref(t.name, t.default_enabled, 'auto');
      if (!pref.enabled) return;
      counts.browser++;
      byName.set(t.name, {kind: 'browser', def: t, policy: pref.policy});
      apiTools.push({type: 'function', function: {name: t.name, description: t.description, parameters: t.parameters}});
    });

    (serverToolsData.tools || []).forEach(t => {
      if (!t.enabled) return;
      const defEnabled = true;
      const defPolicy = t.requires_approval ? toolPrefs.defaultApproval : 'auto';
      const pref = getToolPref(t.name, defEnabled, defPolicy);
      if (!pref.enabled) return;
      if (t.category === 'web') counts.web++;
      else if (t.category === 'mcp') counts.mcp++;
      else counts.local++;
      byName.set(t.name, {kind: t.category === 'mcp' ? 'mcp' : 'server', def: t, policy: pref.policy});
      apiTools.push({type: 'function', function: {name: t.name, description: t.description || t.name, parameters: t.parameters || {type: 'object', properties: {}}}});
    });

    return {apiTools, byName, counts};
  }

  function updateToolsHud() {
    const {apiTools} = collectActiveTools();
    const activeCount = toolPrefs.enabled ? apiTools.length : 0;
    const btn = $('toolsBtn');
    if (btn) {
      btn.textContent = activeCount > 0 ? ('Tools (' + activeCount + ')') : 'Tools';
    }
  }

  function getActiveCtx() {
    const mapCtx = Number((modelSelect.value && modelCtxMap[modelSelect.value]) || 0);
    if (telemetryCtx > 0 && (!mapCtx || mapCtx > telemetryCtx)) {
      return telemetryCtx;
    }
    return mapCtx || telemetryCtx || 0;
  }
  function updateCtxHint() {
    const el = $('ctxHint');
    if (!el) return;
    const ctx = getActiveCtx();
    const mv = parseInt($('maxTokInput').value, 10);
    if (ctx > 0 && Number.isFinite(mv) && mv > ctx) {
      el.style.color = 'var(--warn)';
      el.textContent = `Server context is ${ctx} tok; Max Tok (${mv}) is capped to remaining context. Restart with --ctx-size for more.`;
    } else if (ctx > 0) {
      el.style.color = 'var(--muted)';
      el.textContent = `Context window: ${ctx} tok (prompt + output)`;
    } else {
      el.textContent = '';
    }
  }
  function syncModelSamplingDefaults() {
    const ds = modelSelect.value ? modelSamplingMap[modelSelect.value] : null;
    if (!tempUserEdited && ds && typeof ds.temperature === 'number' && Number.isFinite(ds.temperature)) {
      const t = ds.temperature;
      $('tempInput').value = Number.isInteger(t) ? t.toFixed(1) : String(Number(t.toFixed(3)));
    }
    if (!repPenUserEdited && ds && typeof ds.repeat_penalty === 'number' && Number.isFinite(ds.repeat_penalty)) {
      const rp = ds.repeat_penalty;
      $('repPenInput').value = Number.isInteger(rp) ? rp.toFixed(1) : String(Number(rp.toFixed(3)));
    }
    if (!presPenUserEdited && ds && typeof ds.presence_penalty === 'number' && Number.isFinite(ds.presence_penalty)) {
      const pp = ds.presence_penalty;
      $('presPenInput').value = Number.isInteger(pp) ? pp.toFixed(1) : String(Number(pp.toFixed(3)));
    }
  }

  function esc(s) {
    return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
  }
  // Inline Markdown on text already HTML-escaped by esc().
  function mdInline(s) {
    const codes = [];
    s = s.replace(/[\uE000\uE001]/g, '')
         .replace(/`([^`\n]+)`/g, (_, c) => {
           codes.push(c);
           return '\uE000' + (codes.length - 1) + '\uE001';
         });
    s = s.replace(/\*\*\*((?:(?!\*\*\*)[^\n])+?)\*\*\*/g, '<strong><em>$1</em></strong>')
         .replace(/\*\*(?!\s)((?:(?!\*\*)[^\n]|\*(?=\*\*))+?)(?<!\s)\*\*(?!\*)/g, '<strong>$1</strong>')
         .replace(/__([^_\n]+?)__/g, '<strong>$1</strong>')
         .replace(/(^|[^*\w])\*([^*\s][^*\n]*?)\*(?!\w)/g, '$1<em>$2</em>')
         .replace(/~~([^~\n]+?)~~/g, '<del>$1</del>')
         .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s()"'<>]+)\)/g, (m, txt, url) =>
           /&(?:quot|lt|gt|#)/i.test(url)
             ? m
             : '<a href="' + url + '" target="_blank" rel="noopener noreferrer">' + txt + '</a>');
    return s.replace(/\uE000(\d+)\uE001/g, (_, i) => '<code>' + codes[+i] + '</code>');
  }
  // Dependency-free block Markdown renderer (headings, lists, tables, quotes, rules, paragraphs).
  // Calls esc() first so model output cannot produce live HTML.
  function renderMarkdown(src) {
    const lines = esc(src).split('\n');
    const isSep = l => /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$/.test(l);
    const isTableStart = k => lines[k].includes('|') && k + 1 < lines.length && isSep(lines[k + 1]);
    const cells = l => l.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
    const listRe = /^\s*([-*+]|\d+[.)])\s+/;
    const quoteRe = /^\s*&gt;\s?/;
    const headRe = /^(#{1,6})\s+(.*)$/;
    const hrRe = /^\s*([-*_])(\s*\1){2,}\s*$/;
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      let m;
      if (!line.trim()) { i++; continue; }
      if ((m = headRe.exec(line))) {
        const n = m[1].length;
        out.push(`<h${n}>${mdInline(m[2])}</h${n}>`);
        i++;
        continue;
      }
      if (hrRe.test(line)) { out.push('<hr>'); i++; continue; }
      if (isTableStart(i)) {
        const head = cells(line);
        i += 2;
        let html = '<div class="md-table"><table><thead><tr>' + head.map(c => `<th>${mdInline(c)}</th>`).join('') + '</tr></thead><tbody>';
        while (i < lines.length && lines[i].trim() && lines[i].includes('|')) {
          html += '<tr>' + cells(lines[i]).map(c => `<td>${mdInline(c)}</td>`).join('') + '</tr>';
          i++;
        }
)HTML";
    s += R"HTML(        out.push(html + '</tbody></table></div>');
        continue;
      }
      if (quoteRe.test(line)) {
        const q = [];
        while (i < lines.length && quoteRe.test(lines[i])) { q.push(mdInline(lines[i].replace(quoteRe, ''))); i++; }
        out.push('<blockquote>' + q.join('<br>') + '</blockquote>');
        continue;
      }
      if (listRe.test(line)) {
        const tag = /^\s*\d+[.)]\s+/.test(line) ? 'ol' : 'ul';
        const items = [];
        while (i < lines.length && listRe.test(lines[i])) { items.push(`<li>${mdInline(lines[i].replace(listRe, ''))}</li>`); i++; }
        out.push(`<${tag}>${items.join('')}</${tag}>`);
        continue;
      }
      const para = [mdInline(line)];
      i++;
      while (i < lines.length && lines[i].trim() && !headRe.test(lines[i]) && !hrRe.test(lines[i]) &&
             !quoteRe.test(lines[i]) && !listRe.test(lines[i]) && !isTableStart(i)) {
        para.push(mdInline(lines[i]));
        i++;
      }
      out.push('<p>' + para.join('<br>') + '</p>');
    }
    return out.join('');
  }
  function apiHeaders() {
    const h = {'Content-Type': 'application/json'};
    const k = sessionStorage.getItem('phollama_api_key');
    if (k) h['Authorization'] = 'Bearer ' + k;
    return h;
  }

  const UI_PREFS_KEY = 'phollama_ui_prefs_v1';
  let compactAborter = null;
  let activeCompactThreadId = null;
  let activeCompactCardEl = null;
  let _toastTimer = null;

  function showToast(msg, kind) {
    const el = $('toast');
    if (!el) return;
    el.textContent = String(msg || '');
    el.className = 'toast show' + (kind ? (' ' + kind) : '');
    if (_toastTimer) clearTimeout(_toastTimer);
    _toastTimer = setTimeout(() => { el.className = 'toast'; }, 3600);
  }

  function showUndoBar(label, snapshot, kind) {
    window._rewindSnapshot = snapshot;
    const bar = $('undoRewindBar');
    const txt = $('undoBarText');
    if (txt) txt.textContent = label || 'Change applied.';
    if (bar) {
      bar.className = 'undo-bar show' + (kind ? (' ' + kind) : '');
      if (window._rewindTimer) clearTimeout(window._rewindTimer);
      window._rewindTimer = setTimeout(() => {
        bar.className = 'undo-bar';
        window._rewindSnapshot = null;
      }, 15000);
    }
  }

  function hideUndoBar() {
    const bar = $('undoRewindBar');
    if (bar) bar.className = 'undo-bar';
    if (window._rewindTimer) { clearTimeout(window._rewindTimer); window._rewindTimer = null; }
    window._rewindSnapshot = null;
  }

  function loadUiPrefs() {
    try {
      const p = JSON.parse(localStorage.getItem(UI_PREFS_KEY) || '{}');
      if (p && typeof p === 'object') {
        if ($('voiceLang') && typeof p.voiceLang === 'string') $('voiceLang').value = p.voiceLang;
        if ($('autoCompactChk') && typeof p.autoCompact === 'boolean') $('autoCompactChk').checked = p.autoCompact;
        if ($('compactEffortSel') && typeof p.compactEffort === 'string') $('compactEffortSel').value = p.compactEffort;
      }
    } catch (_) {}
  }

  function saveUiPrefs() {
    try {
      localStorage.setItem(UI_PREFS_KEY, JSON.stringify({
        voiceLang: $('voiceLang') ? $('voiceLang').value : '',
        autoCompact: $('autoCompactChk') ? !!$('autoCompactChk').checked : false,
        compactEffort: $('compactEffortSel') ? $('compactEffortSel').value : 'off'
      }));
    } catch (_) {}
  }

  function safeSessionId(id) {
    return String(id || '').replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 96);
  }

  async function ensureThreadLoaded(t) {
    if (!t || !t._lazy) return;
    try {
      const r = await fetch('/v1/sessions/' + encodeURIComponent(safeSessionId(t.id)), {headers: apiHeaders()});
      if (!r.ok) return;
      const rec = await r.json();
      if (rec && Array.isArray(rec.messages)) {
        t.messages = rec.messages;
        if (rec.title) t.title = rec.title;
        delete t._lazy;
        if (activeThreadId === t.id) { stickToBottom = true; renderMessages(); }
      }
    } catch (_) {}
  }

  async function hydrateServerSessions() {
    try {
      const r = await fetch('/v1/sessions', {headers: apiHeaders()});
      if (!r.ok) return;
      const j = await r.json();
      const list = Array.isArray(j.sessions) ? j.sessions : [];
      if (!list.length) return;
      const known = new Set(threads.map(t => safeSessionId(t.id)));
      let added = false;
      list.forEach(s => {
        if (!s || !s.id) return;
        const sid = safeSessionId(s.id);
        if (known.has(sid)) return;
        threads.push({id: sid, title: s.title || 'Saved Chat', messages: [], _lazy: true, _msgCount: s.message_count || 0});
        known.add(sid);
        added = true;
      });
      if (added) renderThreads();
    } catch (_) {}
  }

  function loadThreads() {
    try { threads = JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]'); } catch (_) { threads = []; }
    if (!Array.isArray(threads)) threads = [];
    threads.forEach(t => {
      if (!t || !Array.isArray(t.messages)) return;
      t.messages.forEach(m => {
        if (!m) return;
        if (m.meta === 'Streaming…') m.meta = 'Stopped';
        if (m.a && m.a.meta === 'Streaming…') m.a.meta = 'Stopped';
        if (m.b && m.b.meta === 'Streaming…') m.b.meta = 'Stopped';
      });
    });
    if (!threads.length) {
      createThread();
    } else {
      activeThreadId = threads[0].id;
      stickToBottom = true;
      renderThreads();
      renderMessages();
    }
    hydrateServerSessions();
  }
  function serializeSessionMessages(msgs) {
    return (msgs || []).map(m => {
      const out = {role: m.role, content: m.content || ''};
      if (m.model) out.model = m.model;
      if (m.reasoning) out.reasoning = m.reasoning;
      if (m.meta) out.meta = m.meta;
      if (Array.isArray(m.tool_calls) && m.tool_calls.length) out.tool_calls = m.tool_calls;
      if (m.tool_call_id) out.tool_call_id = m.tool_call_id;
      if (m.name) out.name = m.name;
      if (m.arguments !== undefined && m.arguments !== '') out.arguments = m.arguments;
      if (m.status) out.status = m.status;
      if (Array.isArray(m.interjections) && m.interjections.length) out.interjections = m.interjections;
      return out;
    });
  }
  function saveThreads() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(threads));
    } catch (_) {
      try {
        const slim = threads.map(t => ({
          id: t.id, title: t.title, attachedFiles: t.attachedFiles,
          messages: (t.messages || []).map(m => {
            if (t.id === activeThreadId) return m;
            if (!m || !Array.isArray(m.images)) return m;
            const cp = Object.assign({}, m);
            delete cp.images;
            return cp;
          })
        }));
        localStorage.setItem(STORAGE_KEY, JSON.stringify(slim));
      } catch (__) {}
    }
    const cur = activeThread();
    if (cur && cur.id && !cur._lazy) {
      fetch('/v1/sessions', {
        method: 'POST',
        headers: apiHeaders(),
        body: JSON.stringify({
          id: safeSessionId(cur.id),
          title: cur.title || 'Chat',
          model: $('modelSelect') ? $('modelSelect').value : '',
          messages: serializeSessionMessages(cur.messages)
        })
      }).catch(() => {});
    }
  }
  function activeThread() {
    return threads.find(t => t.id === activeThreadId) || threads[0];
  }
  function createThread(forceNew) {
    if (aborters.length) {
      rejectPendingToolPrompts();
      aborters.forEach(a => a.abort());
      fetch('/v1/cancel', {method: 'POST', headers: apiHeaders()}).catch(() => {});
    }
    resetPromptImeState();
    const cur = threads.find(x => x.id === activeThreadId);
    if (!forceNew && cur && cur.messages.length === 0) {
      renderThreads();
      renderMessages();
      promptEl.focus();
      return;
    }
    const t = {id: 't_' + Date.now() + '_' + Math.random().toString(36).slice(2,6), title: 'New Chat', messages: []};
    threads.unshift(t);
    activeThreadId = t.id;
    stickToBottom = true;
    saveThreads();
    renderThreads();
    renderMessages();
    promptEl.focus();
  }
  function renderThreads() {
    const q = ($('threadSearch').value || '').toLowerCase();
    const list = $('threadList');
    list.innerHTML = '';
    threads.filter(t => !q || t.title.toLowerCase().includes(q)).forEach(t => {
      const el = document.createElement('div');
      el.className = 'thread-item' + (t.id === activeThreadId ? ' active' : '');
      const title = document.createElement('span');
      title.className = 'thread-title';
      title.textContent = t.title;
      title.onclick = () => {
        activeThreadId = t.id;
        stickToBottom = true;
        renderThreads();
        renderMessages();
        if (t._lazy) ensureThreadLoaded(t);
      };
      const del = document.createElement('button');
      del.className = 'thread-del';
      del.textContent = '×';
      del.title = 'Delete chat';
      del.onclick = e => {
        e.stopPropagation();
        if (activeThreadId === t.id && aborters.length) {
          rejectPendingToolPrompts();
          aborters.forEach(a => a.abort());
          fetch('/v1/cancel', {method: 'POST', headers: apiHeaders()}).catch(() => {});
        }
        fetch('/v1/sessions/' + encodeURIComponent(safeSessionId(t.id)), {
          method: 'DELETE', headers: apiHeaders()
        }).catch(() => {});
        threads = threads.filter(x => x.id !== t.id);
        if (!threads.length) createThread(true);
        else { if (activeThreadId === t.id) activeThreadId = threads[0].id; saveThreads(); renderThreads(); renderMessages(); }
      };
      el.appendChild(title);
      el.appendChild(del);
      list.appendChild(el);
    });
  }

  const thinkOpenState = new WeakMap();
  let stickToBottom = true;
  let lastProgScrollTop = -1;
  let ignoreProgScrollUntil = 0;
  function setMessagesScrollTop(val) {
    messagesEl.scrollTop = val;
    lastProgScrollTop = messagesEl.scrollTop;
    ignoreProgScrollUntil = performance.now() + 80;
  }
  messagesEl.addEventListener('scroll', () => {
    if (performance.now() < ignoreProgScrollUntil && Math.abs(messagesEl.scrollTop - lastProgScrollTop) < 1.5) {
      return;
    }
    lastProgScrollTop = -1;
    stickToBottom = (messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight) <= 24;
  }, {passive: true});
  let liveWaitStatus = null;
  let waitPollTimer = null;

  function startWaitPolling(initialLabel) {
    liveWaitStatus = {label: initialLabel || 'Preparing…', pct: null};
    pollTelemetry();
    if (!waitPollTimer) {
      waitPollTimer = setInterval(pollTelemetry, 350);
    }
  }

  function stopWaitPolling() {
    if (waitPollTimer) {
      clearInterval(waitPollTimer);
      waitPollTimer = null;
    }
    liveWaitStatus = null;
  }
)HTML";
    s += R"HTML(
  function splitThink(raw) {
    const thinks = [];
    const body = String(raw || '').replace(
      /(?:<think>|\[THINK\]|<\|channel>thought\r?\n?)([\s\S]*?)(?:<\/think>|\[\/THINK\]|<channel\|>|$)/gi,
      (_, inner) => {
        const t = (inner || '').trim();
        if (t) thinks.push(t);
        return '';
      }
    ).trim();
    return {think: thinks.join('\n'), body};
  }

  function sliceThinkTailBuffer(thinkText) {
    if (thinkText.length <= 4096) return thinkText;
    const nl = thinkText.lastIndexOf('\n', thinkText.length - 1200);
    if (nl !== -1 && thinkText.length - nl <= 4096) {
      return thinkText.slice(nl + 1);
    }
    let start = Math.floor((thinkText.length - 2048) / 1024) * 1024;
    const code = thinkText.charCodeAt(start);
    if (code >= 0xDC00 && code <= 0xDFFF) start += 1;
    return thinkText.slice(start);
  }

  function syncThinkTextNode(el, nextText) {
    if (!el) return;
    const cur = el._rawText;
    if (cur === nextText) return;
    if (typeof cur === 'string' && cur.length > 0 && nextText.startsWith(cur) &&
        el.firstChild && el.firstChild.nodeType === 3 && !el.firstChild.nextSibling) {
      el.firstChild.appendData(nextText.slice(cur.length));
    } else {
      el.textContent = nextText;
    }
    el._rawText = nextText;
  }

  function toggleThinkDetails(card, det, sum, preEl, onPersist) {
    const beforeTop = sum.getBoundingClientRect().top;
    const nextOpen = !det.open;
    det.open = nextOpen;
    card.classList.toggle('is-open', nextOpen);
    if (onPersist) onPersist(nextOpen);
    const tailEl = card.querySelector(':scope > .think-live-tail');
    if (!nextOpen && tailEl && card.classList.contains('is-thinking')) {
      const fullTxt = (preEl && (typeof preEl._rawText === 'string' ? preEl._rawText : preEl.textContent)) || '';
      syncThinkTextNode(tailEl, sliceThinkTailBuffer(fullTxt));
      tailEl.scrollTop = tailEl.scrollHeight;
    }
    const afterTop = sum.getBoundingClientRect().top;
    if (Math.abs(afterTop - beforeTop) > 0.5) {
      setMessagesScrollTop(messagesEl.scrollTop + (afterTop - beforeTop));
    }
    stickToBottom = (messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight) <= 8;
  }

  function renderRichContent(container, text, reasoning, finishReason, isStreaming, hitContextLimit, toolCalls, stateObj) {
    const parsed = splitThink(text);
    const thinkText = (reasoning ? reasoning + (parsed.think ? '\n' + parsed.think : '') : parsed.think).trim();
    const hasTools = Array.isArray(toolCalls) && toolCalls.length > 0;
    const isActivelyThinking = Boolean(isStreaming && !finishReason && !hasTools && !parsed.body.trim() && !(stateObj && stateObj.thinkClosed));
    let card = container.querySelector(':scope > .think-card');
    if (thinkText) {
      if (!card) {
        card = document.createElement('div');
        card.className = 'think-card';
        const det = document.createElement('details');
        det.className = 'think';
        det.open = Boolean(stateObj && thinkOpenState.get(stateObj) === true);
        det.addEventListener('toggle', () => {
          if (stateObj) thinkOpenState.set(stateObj, det.open);
          card.classList.toggle('is-open', det.open);
        });
        const sum = document.createElement('summary');
        const sumHead = document.createElement('span');
        sumHead.className = 'think-sum-head';
        sum.appendChild(sumHead);
        const pre = document.createElement('pre');
        pre.className = 'think-pre';
        det.appendChild(sum);
        det.appendChild(pre);
        const persistOpen = open => { if (stateObj) thinkOpenState.set(stateObj, open); };
        sum.addEventListener('click', ev => {
          ev.preventDefault();
          toggleThinkDetails(card, det, sum, pre, persistOpen);
        });
        card.appendChild(det);
        container.insertBefore(card, container.firstChild);
      }
      const det = card.querySelector(':scope > details.think');
      const sum = det ? det.querySelector('summary') : null;
      const sumHead = det ? det.querySelector('.think-sum-head') : null;
      const preEl = det ? det.querySelector('pre.think-pre') : null;
      let tailEl = card.querySelector(':scope > .think-live-tail');
      const isOpen = Boolean(det && det.open);
      card.classList.toggle('is-open', isOpen);
      if (sumHead) sumHead.textContent = (isActivelyThinking ? 'Thinking\u2026 (' : 'Thinking (') + thinkText.length + ' chars)';
      if (preEl) syncThinkTextNode(preEl, thinkText);
      if (isActivelyThinking) {
        if (!tailEl) {
          tailEl = document.createElement('div');
          tailEl.className = 'think-live-tail';
          const persistOpen = open => { if (stateObj) thinkOpenState.set(stateObj, open); };
          tailEl.addEventListener('click', () => {
            const sel = window.getSelection ? String(window.getSelection()) : '';
            if (!sel && det && !det.open && sum) toggleThinkDetails(card, det, sum, preEl, persistOpen);
          });
          card.appendChild(tailEl);
        }
        card.classList.add('is-thinking');
        syncThinkTextNode(tailEl, sliceThinkTailBuffer(thinkText));
        if (!isOpen) {
          tailEl.scrollTop = tailEl.scrollHeight;
        }
      } else {
        if (tailEl) {
          tailEl.textContent = '';
          delete tailEl._rawText;
          // Force in-flow block invalidation before tearing down the live preview so WebKit repaints the full shrunk region.
          void card.offsetHeight;
          tailEl.remove();
        }
        card.classList.remove('is-thinking');
      }
    } else if (card) {
      card.remove();
    }

    let rest = container.querySelector(':scope > .rich-body');
    if (!rest) {
      rest = document.createElement('div');
      rest.className = 'rich-body';
      container.appendChild(rest);
    }
    const body = parsed.body;
    const tcKey = hasTools ? JSON.stringify(toolCalls) : '';
    const waitKey = (isStreaming && !thinkText && !body.trim() && !hasTools && liveWaitStatus)
      ? (liveWaitStatus.label + '|' + String(liveWaitStatus.pct))
      : '';
    const restKey = (isStreaming ? '1' : '0') + '|' + (thinkText ? '1' : '0') + '|' + (finishReason || '') + '|' + (hitContextLimit ? '1' : '0') + '|' + waitKey + '|' + body + '|' + tcKey;
    if (rest.dataset.rk === restKey) return;
    rest.dataset.rk = restKey;

    const openCards = new Set();
    rest.querySelectorAll('details.tool-card').forEach((d, idx) => {
      if (d.open) openCards.add(idx);
    });
    rest.innerHTML = '';

    if (isStreaming && !thinkText && !body.trim() && !hasTools) {
      const wrap = document.createElement('div');
      wrap.className = 'wait-wrap';
      const wait = document.createElement('div');
      wait.className = 'typing-indicator';
      const dots = document.createElement('span');
      dots.className = 'typing-dots';
      dots.innerHTML = '<span></span><span></span><span></span>';
      const lbl = document.createElement('span');
      lbl.textContent = (liveWaitStatus && liveWaitStatus.label) ? liveWaitStatus.label : 'Reading prompt…';
      wait.appendChild(dots);
      wait.appendChild(lbl);
      const bar = document.createElement('div');
      bar.className = 'wait-bar';
      const fill = document.createElement('div');
      if (liveWaitStatus && typeof liveWaitStatus.pct === 'number' && !Number.isNaN(liveWaitStatus.pct)) {
        fill.className = 'wait-bar-fill';
        fill.style.width = Math.max(0, Math.min(100, liveWaitStatus.pct)) + '%';
      } else {
        fill.className = 'wait-bar-fill indet';
      }
      bar.appendChild(fill);
      wrap.appendChild(wait);
      wrap.appendChild(bar);
      rest.appendChild(wrap);
      return;
    }
    if (!isStreaming && thinkText && !body.trim() && !hasTools) {
      const note = document.createElement('div');
      note.style.cssText = 'font-size:12px;color:var(--warn);margin-top:4px';
      if (finishReason === 'length' && hitContextLimit) {
        const ctx = getActiveCtx();
        const ctxLabel = ctx > 0 ? ' (' + ctx + ' tok)' : '';
)HTML";
    s += R"HTML(        note.textContent = 'Context window' + ctxLabel + ' reached during thinking: start a new chat, set Thinking Budget (e.g. 256 / 1024), or restart server with a larger --ctx-size.';
      } else if (finishReason === 'length') {
        note.textContent = 'Max Tok reached during thinking: increase Max Tok or set Thinking Budget (e.g. 256 / 1024).';
      } else {
        note.textContent = 'No final response text was generated.';
      }
      rest.appendChild(note);
      return;
    }
    const re = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
    let last = 0, match;
    while ((match = re.exec(body)) !== null) {
      if (match.index > last) {
        const span = document.createElement('div');
        span.className = 'md';
        span.innerHTML = renderMarkdown(body.slice(last, match.index));
        rest.appendChild(span);
      }
      const lang = (match[1] || 'text').toLowerCase();
      const code = match[2];
      const wrap = document.createElement('div');
      wrap.className = 'code-wrap';
      const head = document.createElement('div');
      head.className = 'code-head';
      head.innerHTML = `<span>${esc(lang)}</span>`;
      const btns = document.createElement('div');
      btns.style.display = 'flex';
      btns.style.gap = '6px';
      const copyBtn = document.createElement('button');
      copyBtn.className = 'sm';
      copyBtn.textContent = 'Copy';
      copyBtn.onclick = () => {
        navigator.clipboard.writeText(code);
        copyBtn.textContent = 'Copied!';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
      };
      btns.appendChild(copyBtn);
      if (['html','svg','javascript','js'].includes(lang)) {
        const prevBtn = document.createElement('button');
        prevBtn.className = 'sm';
        prevBtn.textContent = 'Preview';
        prevBtn.onclick = () => {
          shell.classList.add('has-preview');
          previewFrame.srcdoc = (lang === 'js' || lang === 'javascript')
            ? `<!doctype html><html><body><div id="app"></div><script>${code}<\/script></body></html>`
            : code;
        };
        btns.appendChild(prevBtn);
      }
      head.appendChild(btns);
      const pre = document.createElement('pre');
      pre.textContent = code;
      wrap.appendChild(head);
      wrap.appendChild(pre);
      rest.appendChild(wrap);
      last = re.lastIndex;
    }
    if (last < body.length) {
      const tail = document.createElement('div');
      tail.className = 'md';
      tail.innerHTML = renderMarkdown(body.slice(last));
      rest.appendChild(tail);
    }
    if (hasTools) {
      toolCalls.forEach(tc => {
        const fn = tc && tc.function ? tc.function : {};
        const det = document.createElement('details');
        det.className = 'tool-card';
        const sum = document.createElement('summary');
        sum.innerHTML = `<span>Tool Call: <code>${esc(fn.name || 'unknown')}</code></span><span class="pill-badge">${esc(tc.id || '')}</span>`;
        const pre = document.createElement('pre');
        let prettyArgs = String(fn.arguments || '{}');
        try { prettyArgs = JSON.stringify(JSON.parse(prettyArgs), null, 2); } catch (_) {}
        pre.textContent = prettyArgs;
        det.appendChild(sum);
        det.appendChild(pre);
        rest.appendChild(det);
      });
    }
)HTML";
    s += R"HTML(    if (openCards.size) {
      rest.querySelectorAll('details.tool-card').forEach((d, idx) => {
        if (openCards.has(idx)) d.open = true;
      });
    }
  }

  const ACT_COPY_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>';
  const ACT_CHECK_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>';
  const ACT_REWIND_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><polyline points="3 3 3 8 8 8"/></svg>';
  const ACT_BRANCH_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/><circle cx="18" cy="6" r="3"/><path d="M6 9v12"/><path d="M18 9a9 9 0 0 1-9 9"/></svg>';
  const ACT_REGEN_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>';

  const LIVE_INTERJECT_PREFIX = '[LIVE USER MESSAGE UPDATE - The user sent a new message while you were thinking. STOP finalizing any draft reply you already planned: you MUST re-evaluate and directly incorporate or answer this latest user message in your final response (it overrides earlier details if it changes the question, and adds required new context if it supplements it): ';
  const LEGACY_LIVE_INTERJECT_PREFIX = '[LIVE USER MESSAGE UPDATE - The user sent a new message while you were thinking. This is now the user\'s active request and overrides the original user message wherever it changes, corrects, or replaces the question: ';
  const INTERJECT_PREFIXES = [LIVE_INTERJECT_PREFIX, LEGACY_LIVE_INTERJECT_PREFIX, '[User note: '];

  function stripRawInterjectMarkers(s) {
    return String(s || '').replace(/\[LIVE USER MESSAGE UPDATE - [^\]\r\n]*\]\r?\n?/g, '').trim();
  }

  function splitAssistantInterjections(m) {
    const raw = String((m && m.reasoning) || '');
    const hasExplicit = Boolean(m && Array.isArray(m.interjections));
    const recorded = hasExplicit
      ? m.interjections.map(x => String(x || '').trim()).filter(Boolean)
      : [];
    const prefixSegments = [];
    let pos = 0;
    let recIdx = 0;
    if (hasExplicit) {
      while (pos < raw.length && recIdx < recorded.length) {
        let bestIdx = -1;
        let bestEnd = -1;
        const expected = recorded[recIdx];
        for (let pi = 0; pi < INTERJECT_PREFIXES.length; pi++) {
          const marker = INTERJECT_PREFIXES[pi] + expected + ']';
          const litPos = raw.indexOf(marker, pos);
          if (litPos !== -1 && (bestIdx === -1 || litPos < bestIdx)) {
            bestIdx = litPos;
            bestEnd = litPos + marker.length;
            if (raw[bestEnd] === '\r' && raw[bestEnd + 1] === '\n') bestEnd += 2;
            else if (raw[bestEnd] === '\n') bestEnd += 1;
          }
        }
        if (bestIdx === -1) break;
        const before = stripRawInterjectMarkers(raw.slice(pos, bestIdx));
        prefixSegments.push({think: before, note: expected});
        recIdx += 1;
        pos = bestEnd;
      }
    } else {
      // Legacy pre-bc43d56 saved sessions without explicit interjections array.
      const re = /(?:^|\r?\n)\[User note: ([^\r\n]*)\](?:\r?\n|$)/g;
      let match;
      while ((match = re.exec(raw)) !== null) {
        let bestIdx = match.index;
        while (bestIdx < match.index + match[0].length && (raw[bestIdx] === '\r' || raw[bestIdx] === '\n')) {
          bestIdx += 1;
        }
        const bestEnd = match.index + match[0].length;
        const bestText = (match[1] || '').trim();
        if (bestText) {
          const before = stripRawInterjectMarkers(raw.slice(pos, bestIdx));
          prefixSegments.push({think: before, note: bestText});
        }
        pos = bestEnd;
      }
    }
    const tailThink = stripRawInterjectMarkers(raw.slice(pos));
    const pendingNotes = recorded.slice(recIdx);
    for (let i = 0; i < pendingNotes.length; i++) {
      prefixSegments.push({think: i === 0 ? tailThink : '', note: pendingNotes[i]});
    }
    return {
      prefixSegments,
      tailThink: pendingNotes.length ? '' : tailThink,
      allNotes: prefixSegments.map(s => s.note).filter(Boolean)
    };
  }

  function appendInterjectSegmentNodes(parent, m, idx, seg, segIdx, isStreamingMsg) {
)HTML";
    s += R"HTML(    if (seg.think) {
      const aEl = document.createElement('div');
      aEl.className = 'msg assistant msg-interject-pre';
      aEl.dataset.msgIdx = String(idx);
      aEl.dataset.msgRole = 'assistant';
      aEl.dataset.ijSeg = String(segIdx);
      const head = document.createElement('div');
      head.className = 'msg-role';
      const label = document.createElement('span');
      label.textContent = m.model || 'Phollama';
      head.appendChild(label);
      aEl.appendChild(head);
      const body = document.createElement('div');
      body.className = 'msg-body';
      const card = document.createElement('div');
      card.className = 'think-card';
      const det = document.createElement('details');
      det.className = 'think';
      const openMap = (m && m._ijOpen) ? m._ijOpen : null;
      det.open = Boolean(openMap && openMap[segIdx] === true);
      card.classList.toggle('is-open', det.open);
      const persistIjOpen = open => {
        if (!m) return;
        if (!m._ijOpen) {
          Object.defineProperty(m, '_ijOpen', {value: {}, writable: true, configurable: true, enumerable: false});
        }
        m._ijOpen[segIdx] = open;
      };
      det.addEventListener('toggle', () => {
        persistIjOpen(det.open);
        card.classList.toggle('is-open', det.open);
      });
      const sum = document.createElement('summary');
      const sumHead = document.createElement('span');
      sumHead.className = 'think-sum-head';
      sumHead.textContent = 'Thinking (' + seg.think.length + ' chars)';
      sum.appendChild(sumHead);
      const pre = document.createElement('pre');
      pre.className = 'think-pre';
      pre.textContent = seg.think;
      sum.addEventListener('click', ev => {
        ev.preventDefault();
        toggleThinkDetails(card, det, sum, pre, persistIjOpen);
      });
      det.appendChild(sum);
      det.appendChild(pre);
      card.appendChild(det);
      body.appendChild(card);
      aEl.appendChild(body);
      parent.appendChild(aEl);
    }
    const uEl = document.createElement('div');
    uEl.className = 'msg user msg-interject-note';
    uEl.dataset.msgIdx = String(idx);
    uEl.dataset.msgRole = 'user';
    uEl.dataset.ijNote = String(segIdx);
    const uBody = document.createElement('div');
    uBody.className = 'msg-body';
    uBody.textContent = seg.note;
    uEl.appendChild(uBody);
    const uActs = document.createElement('div');
    uActs.className = 'msg-actions';
    const uCopy = document.createElement('button');
    uCopy.type = 'button';
    uCopy.className = 'msg-act-btn';
    uCopy.title = 'Copy';
    uCopy.setAttribute('aria-label', 'Copy');
    uCopy.innerHTML = ACT_COPY_SVG;
    uCopy.onclick = () => {
      navigator.clipboard.writeText(seg.note);
      uCopy.innerHTML = ACT_CHECK_SVG;
      uCopy.classList.add('copied');
      setTimeout(() => { uCopy.innerHTML = ACT_COPY_SVG; uCopy.classList.remove('copied'); }, 1400);
    };
    uActs.appendChild(uCopy);
    uEl.appendChild(uActs);
    parent.appendChild(uEl);
  }

  function renderMessages(isStreamingUpdate) {
)HTML";
    s += R"HTML(    const th = activeThread();
    const prevScroll = messagesEl.scrollTop;
    if (isStreamingUpdate && th.messages.length) {
      const lastIdx = th.messages.length - 1;
      const m = th.messages[lastIdx];
      const lastEl = messagesEl.lastElementChild;
      if (lastEl && lastEl.dataset.msgIdx === String(lastIdx) && lastEl.dataset.msgRole === m.role) {
        if (m.role === 'assistant') {
          const ijSplit = splitAssistantInterjections(m);
          if (lastEl.dataset.ijCount === String(ijSplit.prefixSegments.length)) {
            lastEl.classList.add('streaming');
            const metaEl = lastEl.querySelector('.msg-meta');
            if (metaEl) metaEl.textContent = m.meta || '';
            const bodyEl = lastEl.querySelector(':scope > .msg-body');
            if (bodyEl) {
              renderRichContent(bodyEl, m.content || '', ijSplit.tailThink, m.finishReason || '', true, !!m.hitContextLimit, m.tool_calls, m);
            }
            if (stickToBottom) setMessagesScrollTop(messagesEl.scrollHeight);
            else if (messagesEl.scrollTop !== prevScroll) setMessagesScrollTop(prevScroll);
            return;
          }
        }
        if (m.role === 'arena') {
          const cols = lastEl.querySelectorAll(':scope > .arena-col');
          if (cols.length === 2) {
            const splits = [splitAssistantInterjections(m.a), splitAssistantInterjections(m.b)];
            const sameCounts = [0, 1].every(sidx => cols[sidx].dataset.ijCount === String(splits[sidx].prefixSegments.length));
            if (sameCounts) {
              [m.a, m.b].forEach((side, sidx) => {
                const col = cols[sidx];
                const metaEl = col.querySelector('.arena-meta');
                if (metaEl) metaEl.textContent = side.meta || '';
                const bodyEl = col.querySelector(':scope > .msg-body');
                if (bodyEl) {
                  renderRichContent(bodyEl, side.content || '', splits[sidx].tailThink, side.finishReason || '', true, !!side.hitContextLimit, side.tool_calls, side);
                }
              });
              if (stickToBottom) setMessagesScrollTop(messagesEl.scrollHeight);
              else if (messagesEl.scrollTop !== prevScroll) setMessagesScrollTop(prevScroll);
              return;
            }
          }
        }
      }
    }
    const openDetails = new Set();
    messagesEl.querySelectorAll('.msg, .arena-col').forEach((node, i) => {
      node.querySelectorAll('details:not(.think)').forEach((d, j) => {
        if (d.open) openDetails.add(i + ':' + j);
      });
    });
    messagesEl.innerHTML = '';
    if (!th.messages.length) {
      const welcome = document.createElement('div');
      welcome.className = 'welcome-hero';
      welcome.innerHTML = `<img class="welcome-icon" src="/favicon.svg" width="56" height="56" alt="Phollama">
        <h1 class="welcome-title">Phollama</h1>
        <p class="welcome-sub">Local-first AI studio running privately on your Mac. Ask anything, drop files to analyze, compare models in Arena, or let tools &amp; MCP handle the rest.</p>
        <div class="welcome-chips">
          <button type="button" class="welcome-chip" data-prompt="Summarize the trade-offs between SQLite and PostgreSQL for a local-first desktop app.">Compare SQLite vs Postgres</button>
          <button type="button" class="welcome-chip" data-prompt="Write a clean SwiftUI glass card component with hover elevation.">SwiftUI Glass Card</button>
          <button type="button" class="welcome-chip" data-prompt="Explain how speculative decoding speeds up local LLM inference.">Speculative Decoding</button>
        </div>`;
      welcome.querySelectorAll('.welcome-chip').forEach(btn => {
        btn.onclick = () => {
          promptEl.value = btn.dataset.prompt || '';
          autoResizePrompt();
          promptEl.focus();
        };
      });
      messagesEl.appendChild(welcome);
      return;
    }
    th.messages.forEach((m, idx) => {
      if (m.role === 'arena') {
        const grid = document.createElement('div');
        grid.className = 'arena-grid';
        grid.dataset.msgIdx = String(idx);
        grid.dataset.msgRole = 'arena';
        [m.a, m.b].forEach(side => {
          const col = document.createElement('div');
          col.className = 'arena-col';
          const sideSplit = splitAssistantInterjections(side);
          col.dataset.ijCount = String(sideSplit.prefixSegments.length);
          const head = document.createElement('div');
          head.className = 'arena-col-head';
          head.innerHTML = `<span>${esc(side.model)}</span><span class="arena-meta">${esc(side.meta || '')}</span>`;
          const streamingSide = (isStreamingUpdate || aborters.length > 0) && idx === th.messages.length - 1;
          col.appendChild(head);
          if (sideSplit.prefixSegments.length) {
            const ijWrap = document.createElement('div');
            ijWrap.className = 'arena-ij-prefix';
            sideSplit.prefixSegments.forEach((seg, segIdx) => {
              appendInterjectSegmentNodes(ijWrap, side, idx, seg, segIdx, streamingSide);
            });
            col.appendChild(ijWrap);
          }
          const body = document.createElement('div');
          body.className = 'msg-body';
          renderRichContent(body, side.content || '', sideSplit.tailThink, side.finishReason || '', streamingSide, !!side.hitContextLimit, side.tool_calls, side);
          col.appendChild(body);
          grid.appendChild(col);
        });
        messagesEl.appendChild(grid);
        return;
      }
      if (m.role === 'tool') {
        const el = document.createElement('div');
        el.className = 'msg tool';
        el.dataset.msgIdx = String(idx);
        el.dataset.msgRole = 'tool';
        const head = document.createElement('div');
        head.className = 'msg-role';
        const st = m.status || 'done';
        const stLabel = st === 'running' ? 'Running…'
          : st === 'pending_approval' ? 'Awaiting Approval'
          : st === 'denied' ? 'Denied'
          : st === 'error' ? 'Error'
          : (m.meta || 'Done');
        const stCls = st === 'pending_approval' ? 'approval' : st;
        head.innerHTML = `<span>Tool Result · <b>${esc(m.name || 'tool')}</b> <span class="pill-badge">${esc(m.tool_call_id || '')}</span></span>
          <span class="tool-status ${esc(stCls)}">${esc(stLabel)}</span>`;
        el.appendChild(head);

        if (m.arguments) {
          const detArgs = document.createElement('details');
          detArgs.className = 'tool-card';
          detArgs.style.marginTop = '2px';
          const sArgs = document.createElement('summary');
          sArgs.textContent = 'Arguments';
          const pArgs = document.createElement('pre');
          let pretty = String(m.arguments || '{}');
          try { pretty = JSON.stringify(JSON.parse(pretty), null, 2); } catch (_) {}
          pArgs.textContent = pretty;
          detArgs.appendChild(sArgs);
          detArgs.appendChild(pArgs);
          el.appendChild(detArgs);
        }

        if (st === 'pending_approval') {
          const bar = document.createElement('div');
          bar.className = 'tool-approval-bar';
          const msgSpan = document.createElement('span');
          msgSpan.style.fontSize = '12px';
          msgSpan.textContent = 'Approve execution of ' + (m.name || 'tool') + '?';
          const appBtn = document.createElement('button');
          appBtn.className = 'sm primary';
          appBtn.textContent = 'Approve';
          appBtn.onclick = () => {
            const p = pendingToolPrompts.get(m.promptId);
            if (p) { pendingToolPrompts.delete(m.promptId); p.resolve({approved: true, always: false}); }
          };
          const alwaysBtn = document.createElement('button');
          alwaysBtn.className = 'sm';
          alwaysBtn.textContent = 'Always Allow (this chat)';
          alwaysBtn.onclick = () => {
            const p = pendingToolPrompts.get(m.promptId);
            if (p) { pendingToolPrompts.delete(m.promptId); p.resolve({approved: true, always: true}); }
          };
          const denyBtn = document.createElement('button');
          denyBtn.className = 'sm danger';
          denyBtn.textContent = 'Deny';
          denyBtn.onclick = () => {
            const p = pendingToolPrompts.get(m.promptId);
            if (p) { pendingToolPrompts.delete(m.promptId); p.resolve({approved: false, always: false}); }
          };
          bar.appendChild(msgSpan);
          bar.appendChild(appBtn);
          bar.appendChild(alwaysBtn);
          bar.appendChild(denyBtn);
          el.appendChild(bar);
        } else if (m.content) {
          const detOut = document.createElement('details');
          detOut.className = 'tool-card';
          detOut.open = (st === 'error' || st === 'denied');
          const sOut = document.createElement('summary');
          sOut.textContent = 'Output (' + m.content.length + ' chars)';
          const pOut = document.createElement('pre');
          pOut.textContent = m.content;
          detOut.appendChild(sOut);
          detOut.appendChild(pOut);
          el.appendChild(detOut);
        }
        messagesEl.appendChild(el);
        return;
      }
      if (m.role === 'system') {
        const el = document.createElement('div');
        el.className = 'msg system-summary';
        el.dataset.msgIdx = String(idx);
        el.dataset.msgRole = 'system';
        const det = document.createElement('details');
        det.className = 'sys-sum-det';
        const sum = document.createElement('summary');
        const left = document.createElement('span');
        left.className = 'sys-sum-left';
        const badge = document.createElement('span');
        badge.className = 'sys-sum-badge';
        badge.textContent = 'Compacted Context';
        left.appendChild(badge);
        if (m.meta) {
          const mp = document.createElement('span');
          mp.className = 'msg-meta';
          mp.textContent = m.meta;
          left.appendChild(mp);
        } else {
          const mp = document.createElement('span');
          mp.className = 'msg-meta';
          mp.textContent = (m.content || '').length + ' chars';
          left.appendChild(mp);
        }
        const cpBtn = document.createElement('button');
        cpBtn.type = 'button';
        cpBtn.className = 'msg-act-btn';
        cpBtn.title = 'Copy summary';
        cpBtn.setAttribute('aria-label', 'Copy summary');
        cpBtn.innerHTML = ACT_COPY_SVG;
        cpBtn.onclick = ev => {
          ev.preventDefault();
          ev.stopPropagation();
          navigator.clipboard.writeText(m.content || '');
          cpBtn.innerHTML = ACT_CHECK_SVG;
          cpBtn.classList.add('copied');
          setTimeout(() => { cpBtn.innerHTML = ACT_COPY_SVG; cpBtn.classList.remove('copied'); }, 1400);
        };
        sum.appendChild(left);
        sum.appendChild(cpBtn);
        const bodyDiv = document.createElement('div');
        bodyDiv.className = 'sys-sum-body md';
        const cleanSum = String(m.content || '').replace(/^\[Compacted conversation summary\]\s*/i, '');
        bodyDiv.innerHTML = renderMarkdown(cleanSum);
        det.appendChild(sum);
        det.appendChild(bodyDiv);
        el.appendChild(det);
        messagesEl.appendChild(el);
        return;
      }
      const ijSplit = (m.role === 'assistant') ? splitAssistantInterjections(m) : null;
      const streamingMsg = (isStreamingUpdate || aborters.length > 0) && idx === th.messages.length - 1;
      if (ijSplit && ijSplit.prefixSegments.length) {
        ijSplit.prefixSegments.forEach((seg, segIdx) => {
          appendInterjectSegmentNodes(messagesEl, m, idx, seg, segIdx, streamingMsg);
        });
      }
      const el = document.createElement('div');
      el.className = 'msg ' + m.role;
      el.dataset.msgIdx = String(idx);
      el.dataset.msgRole = m.role;
      if (ijSplit) el.dataset.ijCount = String(ijSplit.prefixSegments.length);
      if (streamingMsg && m.role === 'assistant') el.classList.add('streaming');
      if (m.role !== 'user') {
        const head = document.createElement('div');
        head.className = 'msg-role';
        const label = document.createElement('span');
        label.textContent = m.model || 'Phollama';
        const meta = document.createElement('span');
        meta.className = 'msg-meta';
        meta.textContent = m.meta || '';
        head.appendChild(label);
        head.appendChild(meta);
        el.appendChild(head);
      }
      const body = document.createElement('div');
      body.className = 'msg-body';
      if (m.role === 'user') {
        body.textContent = m.content || '';
        if (Array.isArray(m.images) && m.images.length) {
          const ig = document.createElement('div');
          ig.className = 'msg-images';
          m.images.forEach(imgUrl => {
            const im = document.createElement('img');
            im.src = imgUrl;
            im.className = 'msg-image-thumb';
            ig.appendChild(im);
          });
          body.appendChild(ig);
        }
      }
      else renderRichContent(body, m.content || '', ijSplit ? ijSplit.tailThink : (m.reasoning || ''), m.finishReason || '', streamingMsg, !!m.hitContextLimit, m.tool_calls, m);
      el.appendChild(body);
      const actions = document.createElement('div');
      actions.className = 'msg-actions';
      const copyB = document.createElement('button');
      copyB.type = 'button';
      copyB.className = 'msg-act-btn';
      copyB.title = 'Copy';
      copyB.setAttribute('aria-label', 'Copy');
      copyB.innerHTML = ACT_COPY_SVG;
      copyB.onclick = () => {
        navigator.clipboard.writeText(m.content || '');
        copyB.innerHTML = ACT_CHECK_SVG;
        copyB.classList.add('copied');
)HTML";
    s += R"HTML(        setTimeout(() => { copyB.innerHTML = ACT_COPY_SVG; copyB.classList.remove('copied'); }, 1400);
      };
      actions.appendChild(copyB);
      const branchB = document.createElement('button');
      branchB.type = 'button';
      branchB.className = 'msg-act-btn';
      branchB.title = 'Branch conversation from here';
      branchB.setAttribute('aria-label', 'Branch conversation from here');
      branchB.innerHTML = ACT_BRANCH_SVG;
      branchB.onclick = async () => {
        if (aborters.length || compactAborter) return;
        const safeId = safeSessionId(th.id);
        const branchedMsgs = JSON.parse(JSON.stringify(th.messages.slice(0, idx + 1)));
        const newTitle = 'Branch of ' + (th.title || 'Chat');
        let newId = 'branch_' + Date.now();
        try {
          await fetch('/v1/sessions', {method: 'POST', headers: apiHeaders(), body: JSON.stringify({id: safeId, title: th.title || 'Chat', model: $('modelSelect') ? $('modelSelect').value : '', messages: serializeSessionMessages(th.messages)})});
          const br = await fetch('/v1/sessions/' + encodeURIComponent(safeId) + '/branch', {method: 'POST', headers: apiHeaders(), body: JSON.stringify({at_index: idx, title: newTitle})});
          if (br.ok) { const bj = await br.json(); if (bj && bj.id) newId = bj.id; }
        } catch (_) {}
        threads.unshift({id: newId, title: newTitle, messages: branchedMsgs});
        activeThreadId = newId;
        stickToBottom = true;
        saveThreads();
        renderThreads();
        renderMessages();
        showToast('Branched conversation.', 'ok');
      };
      actions.appendChild(branchB);
      if (m.role === 'user') {
        const editB = document.createElement('button');
        editB.type = 'button';
        editB.className = 'msg-act-btn';
        editB.title = 'Rewind to this message';
        editB.setAttribute('aria-label', 'Rewind to this message');
        editB.innerHTML = ACT_REWIND_SVG;
        editB.onclick = () => {
          if (aborters.length || compactAborter) return;
          const snap = {threadId: th.id, messages: JSON.parse(JSON.stringify(th.messages))};
          promptEl.value = m.content || '';
          if (Array.isArray(m.images) && m.images.length) {
            m.images.forEach((u, ii) => attachments.push({name: 'image-' + (ii + 1) + '.png', isImage: true, dataUrl: u, content: ''}));
            renderAttachments();
          }
          autoResizePrompt();
          th.messages = th.messages.slice(0, idx);
          stickToBottom = true;
          saveThreads();
          renderMessages();
          showUndoBar('Conversation rewound.', snap);
          promptEl.focus();
        };
        actions.appendChild(editB);
      }
      if (m.role !== 'user' && idx === th.messages.length - 1) {
        const regenB = document.createElement('button');
        regenB.type = 'button';
        regenB.className = 'msg-act-btn';
        regenB.title = 'Regenerate response';
        regenB.setAttribute('aria-label', 'Regenerate response');
        regenB.innerHTML = ACT_REGEN_SVG;
        regenB.onclick = () => {
          if (aborters.length || compactAborter) return;
          while (th.messages.length && th.messages[th.messages.length - 1].role !== 'user') {
            th.messages.pop();
          }
          saveThreads();
          renderMessages();
          runCompletion();
        };
        actions.appendChild(regenB);
      }
      el.appendChild(actions);
      messagesEl.appendChild(el);
    });
    if (activeCompactCardEl && activeCompactThreadId === th.id) {
      messagesEl.appendChild(activeCompactCardEl);
    }
    if (openDetails.size) {
      messagesEl.querySelectorAll('.msg, .arena-col').forEach((node, i) => {
        node.querySelectorAll('details:not(.think)').forEach((d, j) => {
          if (openDetails.has(i + ':' + j)) d.open = true;
        });
      });
    }
    if (stickToBottom) setMessagesScrollTop(messagesEl.scrollHeight);
    else setMessagesScrollTop(prevScroll);
  }

  function renderAttachments() {
    const bar = $('attachBar');
    bar.innerHTML = '';
    attachments.forEach((a, i) => {
      const chip = document.createElement('span');
      chip.className = 'attach-chip';
      if (a.isImage && a.dataUrl) {
        const img = document.createElement('img');
        img.src = a.dataUrl;
        img.className = 'attach-thumb';
        chip.appendChild(img);
        const sp = document.createElement('span');
        sp.textContent = a.name;
        chip.appendChild(sp);
      } else {
        chip.innerHTML = `<span>${esc(a.name)} (${Math.max(1, Math.round((a.content || '').length / 1024))} KB)</span>`;
      }
      const x = document.createElement('button');
      x.className = 'sm';
      x.style.border = 'none';
      x.textContent = '×';
)HTML";
    s += R"HTML(      x.onclick = () => { attachments.splice(i, 1); renderAttachments(); };
      chip.appendChild(x);
      bar.appendChild(chip);
    });
  }

  function handleFiles(fileList) {
    Array.from(fileList || []).forEach(f => {
      const isImg = /^image\//i.test(f.type || '') || /\.(png|jpe?g|webp|gif)$/i.test(f.name || '');
      const limit = isImg ? (8 * 1024 * 1024) : (512 * 1024);
      if (f.size > limit) { showToast(f.name + ' exceeds size limit (' + (isImg ? '8 MB' : '512 KB') + ').', 'warn'); return; }
      const reader = new FileReader();
      reader.onload = () => {
        if (isImg) {
          attachments.push({name: f.name, isImage: true, dataUrl: String(reader.result || ''), content: ''});
        } else {
          attachments.push({name: f.name, isImage: false, content: String(reader.result || '')});
        }
        renderAttachments();
      };
      if (isImg) reader.readAsDataURL(f);
      else reader.readAsText(f);
    });
  }

  function buildApiMessages(th) {
    const msgs = [];
    const sp = ($('sysPrompt').value || '').trim();
    if (sp) msgs.push({role: 'system', content: sp});
    let lastUserIdx = -1;
    for (let i = th.messages.length - 1; i >= 0; i--) {
      if (th.messages[i] && th.messages[i].role === 'user') { lastUserIdx = i; break; }
    }
    const fmtInterject = n => '(User follow-up update that overrides conflicting parts of the earlier prompt: ' + n + ')';
    const appendToLast = (roles, block) => {
      for (let k = msgs.length - 1; k >= 0; k--) {
        if (roles.includes(msgs[k].role)) {
          if (typeof msgs[k].content === 'string') {
            msgs[k].content = msgs[k].content ? (msgs[k].content + '\n\n' + block) : block;
          } else if (Array.isArray(msgs[k].content)) {
            msgs[k].content = msgs[k].content.concat([{type: 'text', text: block}]);
          }
          break;
        }
      }
    };
    let stepInterjectNotes = [];
    th.messages.forEach((m, idx) => {
      if (m.role === 'user') {
        stepInterjectNotes = [];
        if (Array.isArray(m.images) && m.images.length) {
          const parts = [];
          if (m.content) parts.push({type: 'text', text: m.content});
          m.images.forEach(u => parts.push({type: 'image_url', image_url: {url: u}}));
          msgs.push({role: 'user', content: parts});
        } else {
          msgs.push({role: 'user', content: m.content || ''});
        }
      } else if (m.role === 'assistant') {
        if (stepInterjectNotes.length) {
          appendToLast(['tool'], stepInterjectNotes.map(fmtInterject).join('\n'));
          stepInterjectNotes = [];
        }
        const out = {role: 'assistant', content: m.content || ''};
        const ij = splitAssistantInterjections(m);
        if (idx > lastUserIdx) {
          if (m.reasoning) out.reasoning_content = m.reasoning;
          if (ij.allNotes.length) stepInterjectNotes = ij.allNotes.slice();
        } else if (idx < lastUserIdx) {
          if (ij.allNotes.length) {
            appendToLast(['user', 'tool'], ij.allNotes.map(fmtInterject).join('\n'));
          }
        }
        if (Array.isArray(m.tool_calls) && m.tool_calls.length) {
          out.tool_calls = m.tool_calls;
        }
        msgs.push(out);
      } else if (m.role === 'tool') {
        if (m.status === 'pending_approval' || m.status === 'running') return;
        msgs.push({
          role: 'tool',
          tool_call_id: m.tool_call_id || 'call_0',
          name: m.name || 'tool',
          content: m.content || ''
        });
      } else if (m.role === 'system' && m.content) {
        msgs.push({role: 'system', content: m.content});
      } else if (m.role === 'arena' && m.a && m.a.content) {
        msgs.push({role: 'assistant', content: m.a.content});
      }
    });
    if (stepInterjectNotes.length) {
      appendToLast(['tool'], stepInterjectNotes.map(fmtInterject).join('\n'));
    }
    return msgs;
  }

  async function streamSingle(modelId, apiMsgs, onUpdate, aborter, toolsPayload) {
    const tv = parseFloat($('tempInput').value);
    const rp = parseFloat($('repPenInput').value);
    const pp = parseFloat($('presPenInput').value);
    const mv = parseInt($('maxTokInput').value, 10);
    const payload = {
      model: modelId,
      messages: apiMsgs,
      stream: true,
      stream_options: {include_usage: true},
      temperature: Number.isFinite(tv) ? tv : 0.7,
      max_tokens: (Number.isFinite(mv) && mv > 0) ? mv : 2048
    };
    if ((repPenUserEdited && Number.isFinite(rp) && rp >= 1.0) || (Number.isFinite(rp) && rp > 1.0)) {
      payload.repeat_penalty = rp;
    }
    if ((presPenUserEdited && Number.isFinite(pp) && pp >= 0.0) || (Number.isFinite(pp) && pp > 0.0)) {
      payload.presence_penalty = pp;
    }
    const tb = parseInt($('thinkBudget').value, 10);
    if (!Number.isNaN(tb) && tb >= 0) payload.reasoning_budget_tokens = tb;
    if (tb !== 0) payload.answer_room = true;
    if (toolsPayload && Array.isArray(toolsPayload.tools) && toolsPayload.tools.length) {
      payload.tools = toolsPayload.tools;
      payload.tool_choice = toolsPayload.tool_choice || 'auto';
    }
    if (activeLiveFusion) {
      payload.fusion = activeLiveFusion;
    }
    if ($('autoCompactChk') && $('autoCompactChk').checked) {
      payload.x_auto_compact = true;
      payload.x_compaction_reasoning_effort = $('compactEffortSel') ? $('compactEffortSel').value : 'off';
    }
    const softThinkEl = $('softThinkChk');
    if (softThinkEl && softThinkEl.checked) payload.soft_thinking = true;
    const verifyCodeEl = $('verifyCodeChk');
    if (verifyCodeEl && verifyCodeEl.checked) payload.verify_code = true;

    const t0 = performance.now();
    let firstTokenAt = 0;
    let accText = '', accReason = '', chunkCount = 0, finishReason = '', hitContextLimit = false;
    let requestId = '';
    let finalMetrics = null;
    const toolMap = new Map();
    const getToolList = () => Array.from(toolMap.entries()).sort((a, b) => a[0] - b[0]).map(e => e[1]);

    const res = await fetch('/v1/chat/completions', {
      method: 'POST', headers: apiHeaders(), body: JSON.stringify(payload), signal: aborter.signal
    });
    if (!res.ok) throw new Error('HTTP ' + res.status + ' ' + await res.text());
    requestId = res.headers.get('x-request-id') || '';
    onUpdate(accText, accReason, 'Streaming…', getToolList(), {requestId, inThink: true, thinkClosed: false});
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      let chunkUpdated = false;
      let chunkLiveMeta = null;
      for (const line of lines) {
        const s = line.trim();
        if (!s.startsWith('data:')) continue;
        const d = s.slice(5).trim();
        if (d === '[DONE]') continue;
        let j = null;
        try { j = JSON.parse(d); } catch (_) { continue; }
        if (j && j.error) {
          const em = typeof j.error === 'string' ? j.error : (j.error.message || JSON.stringify(j.error));
          throw new Error(em);
        }
        try {
          if (!requestId && j.id) requestId = j.id;
          if (j.x_phollama_metrics) {
            finalMetrics = j.x_phollama_metrics;
            if (j.x_phollama_metrics.hit_context_limit) hitContextLimit = true;
          }
          const ch = j.choices && j.choices[0];
          if (ch && ch.finish_reason) finishReason = ch.finish_reason;
          const delta = ch && ch.delta;
          if (delta) {
            const hasToken = !!(delta.reasoning_content || delta.content || (Array.isArray(delta.tool_calls) && delta.tool_calls.length));
            if (hasToken && !firstTokenAt) firstTokenAt = performance.now();
            if (delta.reasoning_content) { accReason += delta.reasoning_content; chunkCount++; }
            if (delta.content) { accText += delta.content; chunkCount++; }
            if (Array.isArray(delta.tool_calls)) {
              delta.tool_calls.forEach(tc => {
                if (!tc) return;
                const tidx = Number.isInteger(tc.index) ? tc.index : toolMap.size;
                if (!toolMap.has(tidx)) {
                  toolMap.set(tidx, {id: tc.id || ('call_' + tidx), type: tc.type || 'function', function: {name: '', arguments: ''}});
                }
                const cur = toolMap.get(tidx);
                if (tc.id) cur.id = tc.id;
                if (tc.type) cur.type = tc.type;
                if (tc.function) {
                  if (tc.function.name) cur.function.name += tc.function.name;
                  if (tc.function.arguments) cur.function.arguments += tc.function.arguments;
                }
                chunkCount++;
              });
            }
            const parsedLive = accText ? splitThink(accText) : {think: '', body: ''};
            const inlineThinkClosed = /<\/think>|\[\/THINK\]|<channel\|>/i.test(accText);
            const thinkClosed = Boolean(toolMap.size > 0 || (accReason.length > 0 ? accText.length > 0 : (inlineThinkClosed || parsedLive.body.length > 0)));
            const inThink = !thinkClosed;
            chunkLiveMeta = {requestId, inThink, thinkClosed};
            chunkUpdated = true;
          }
        } catch (_) {}
      }
      if (chunkUpdated) {
        const sec = Math.max(0.01, (performance.now() - (firstTokenAt || t0)) / 1000);
        onUpdate(accText, accReason, sec.toFixed(2) + 's · ~' + (chunkCount / sec).toFixed(1) + ' tok/s', getToolList(), chunkLiveMeta);
      }
    }
    const sec = Math.max(0.01, (performance.now() - (firstTokenAt || t0)) / 1000);
    let meta = (finalMetrics && Number(finalMetrics.tokens_per_sec) > 0)
      ? (((Number(finalMetrics.decode_ms) || 0) / 1000).toFixed(2) + 's · ' + Number(finalMetrics.tokens_per_sec).toFixed(1) + ' tok/s')
      : (sec.toFixed(2) + 's · ~' + (chunkCount / sec).toFixed(1) + ' tok/s');
    if (finishReason === 'length') meta += hitContextLimit ? ' · ctx_limit' : ' · max_tokens';
    if (finalMetrics && finalMetrics.auto_compacted) {
      showToast('Context was automatically compacted for this turn.', 'ok');
    }
    const interjectionsApplied = (finalMetrics && typeof finalMetrics.interjections_applied === 'number')
      ? finalMetrics.interjections_applied
      : null;
    return {content: accText, reasoning: accReason, tool_calls: getToolList(), meta, finishReason, hitContextLimit, interjectionsApplied};
  }

  function rejectPendingToolPrompts() {
    pendingToolPrompts.forEach(p => {
      const e = new Error('Aborted');
      e.name = 'AbortError';
      p.reject(e);
    });
    pendingToolPrompts.clear();
  }

  function waitToolPrompt(entry, status, th) {
    const pid = 'tp_' + Date.now() + '_' + Math.random().toString(36).slice(2, 7);
    entry.status = status;
    entry.promptId = pid;
    if (activeThreadId === th.id) renderMessages();
    return new Promise((resolve, reject) => {
      pendingToolPrompts.set(pid, {resolve, reject});
    });
  }

  async function runBrowserTool(name, args, th) {
    if (name === 'get_current_time') {
      const tz = args && args.timezone ? String(args.timezone) : Intl.DateTimeFormat().resolvedOptions().timeZone;
      const now = new Date();
      let formatted = now.toString();
      try {
        formatted = new Intl.DateTimeFormat('en-US', {timeZone: tz, dateStyle: 'full', timeStyle: 'long'}).format(now);
      } catch (_) {}
      return JSON.stringify({iso: now.toISOString(), timezone: tz, local: formatted}, null, 2);
    }
    if (name === 'calculate') {
      const expr = args && args.expression ? String(args.expression) : '';
      if (!expr.trim()) throw new Error('Missing expression');
      const res = await runSandboxedCalc(expr);
      return JSON.stringify({expression: expr, result: res}, null, 2);
    }
)HTML";
    s += R"HTML(    if (name === 'search_attachments') {
      const q = args && args.query ? String(args.query) : '';
      const files = Array.isArray(th.attachedFiles) ? th.attachedFiles.slice() : [];
      if (!files.length) {
        (th.messages || []).forEach(m => {
          if (m.role !== 'user' || !m.content) return;
          const re = /\[Attached file: ([^\]]+)\]\n```\n([\s\S]*?)```/g;
          let mt;
          while ((mt = re.exec(m.content)) !== null) {
            files.push({name: mt[1], content: mt[2]});
          }
        });
      }
      if (!files.length) return 'No files are attached in this chat thread.';
      if (!q.trim()) {
        return JSON.stringify({files: files.map(f => ({name: f.name, bytes: (f.content || '').length}))}, null, 2);
      }
      const ql = q.toLowerCase();
      const hits = [];
      files.forEach(f => {
        String(f.content || '').split('\n').forEach((line, i) => {
          if (line.toLowerCase().includes(ql) && hits.length < 50) {
            hits.push(f.name + ':' + (i + 1) + ': ' + line.slice(0, 200));
          }
        });
      });
      return hits.length ? hits.join('\n') : ('No matches for "' + q + '" across ' + files.length + ' attached file(s).');
    }
    throw new Error('Unknown browser tool: ' + name);
  }

  async function executeSingleToolCall(tc, byName, th, aborter) {
    const fn = (tc && tc.function) ? tc.function : {};
    const toolName = fn.name || 'unknown';
    const rawArgs = fn.arguments || '{}';
    const toolEntry = {
      role: 'tool',
      tool_call_id: tc.id || 'call_0',
      name: toolName,
      arguments: rawArgs,
      content: '',
      status: 'running',
      meta: 'Running…'
    };
    th.messages.push(toolEntry);
    if (activeThreadId === th.id) renderMessages();

    const reg = byName.get(toolName);
    if (!reg) {
      toolEntry.status = 'error';
      toolEntry.content = JSON.stringify({error: 'Tool is not enabled or unknown: ' + toolName});
      return;
    }

    let parsedArgs = {};
    try {
      parsedArgs = (typeof rawArgs === 'string' && rawArgs.trim()) ? JSON.parse(rawArgs) : {};
      if (!parsedArgs || typeof parsedArgs !== 'object' || Array.isArray(parsedArgs)) {
        throw new Error('Arguments must be a JSON object');
      }
    } catch (e) {
      toolEntry.status = 'error';
      toolEntry.content = JSON.stringify({error: 'Invalid JSON arguments: ' + e.message});
      return;
    }

    const t0 = performance.now();
    try {
      if (!sessionApprovals[th.id]) sessionApprovals[th.id] = new Set();
      if (reg.policy === 'ask' && !sessionApprovals[th.id].has(toolName)) {
        const ans = await waitToolPrompt(toolEntry, 'pending_approval', th);
        delete toolEntry.promptId;
        if (!ans.approved) {
          toolEntry.status = 'denied';
          toolEntry.content = JSON.stringify({denied: true, reason: 'User denied tool execution'});
          return;
        }
        if (ans.always) sessionApprovals[th.id].add(toolName);
        toolEntry.status = 'running';
        if (activeThreadId === th.id) renderMessages();
      }

      if (reg.kind === 'browser') {
        toolEntry.content = await runBrowserTool(toolName, parsedArgs, th);
        toolEntry.status = 'done';
        toolEntry.meta = Math.round(performance.now() - t0) + ' ms';
        return;
      }

      const r = await fetch('/v1/tools/execute', {
        method: 'POST',
        headers: apiHeaders(),
        body: JSON.stringify({name: toolName, arguments: parsedArgs}),
        signal: aborter.signal
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        const msg = (data && data.error && data.error.message) ? data.error.message : ('HTTP ' + r.status);
        toolEntry.status = 'error';
        toolEntry.content = JSON.stringify({error: msg});
        return;
      }
      toolEntry.status = data.ok ? 'done' : 'error';
      toolEntry.content = data.ok ? String(data.content || '') : JSON.stringify({error: data.error || 'Tool failed', output: data.content || ''});
      toolEntry.meta = (data.duration_ms ? Math.round(data.duration_ms) : Math.round(performance.now() - t0)) + ' ms' + (data.truncated ? ' · truncated' : '');
    } catch (e) {
      if (e.name === 'AbortError') throw e;
      toolEntry.status = 'error';
      toolEntry.content = JSON.stringify({error: e.message || String(e)});
    } finally {
      if (activeThreadId === th.id) renderMessages();
    }
  }

  const IS_APPLE_PLATFORM = /Mac|iPhone|iPad|iPod/i.test((navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || navigator.userAgent || '');
  const INTERJECT_SHORTCUT_HINT = IS_APPLE_PLATFORM ? 'Cmd+Enter' : 'Ctrl+Enter';
  let liveThinkTargets = [];
  let interjectInFlight = false;
  function syncPromptInterjectHint() {
    const active = aborters.length > 0 && liveThinkTargets.some(t => t && t.inThink);
    promptEl.placeholder = active ? ('Thinking… (' + INTERJECT_SHORTCUT_HINT + ' to interject)') : 'Message Phollama…';
  }
  async function interjectLiveThinking() {
)HTML";
    s += R"HTML(    const text = promptEl.value.trim();
    const targets = liveThinkTargets.filter(t => t && t.inThink);
    if (!text || !aborters.length || !targets.length || interjectInFlight) return;
    interjectInFlight = true;
    try {
      const results = await Promise.all(targets.map(t =>
        fetch('/v1/interject', {
          method: 'POST',
          headers: apiHeaders(),
          body: JSON.stringify({request_id: t.requestId || '', text})
        }).then(r => ({ok: r.ok, status: r.status, target: t})).catch(() => ({ok: false, status: 0, target: t}))
      ));
      let anyOk = false;
      let saw409 = false;
      results.forEach(res => {
        if (!res.ok) {
          if (res.status === 409) saw409 = true;
          return;
        }
        anyOk = true;
        if (res.target && res.target.entry) {
          if (!Array.isArray(res.target.entry.interjections)) res.target.entry.interjections = [];
          res.target.entry.interjections.push(text);
        }
      });
      if (anyOk) {
        clearPromptInput();
        stickToBottom = true;
        saveThreads();
        renderMessages(false);
      } else if (saw409) {
        showToast('Thinking already finished; wait for the reply to complete.', 'warn');
      }
    } finally {
      interjectInFlight = false;
    }
  }

  function reconcileAppliedInterjections(targetEntry, res, restoredSet) {
    if (!targetEntry || !res || typeof res.interjectionsApplied !== 'number') return;
    if (!Array.isArray(targetEntry.interjections)) return;
    if (targetEntry.interjections.length > res.interjectionsApplied) {
      const missed = targetEntry.interjections.splice(res.interjectionsApplied);
      const toRestore = missed.filter(txt => {
        if (!restoredSet) return true;
        if (restoredSet.has(txt)) return false;
        restoredSet.add(txt);
        return true;
      });
      if (toRestore.length) {
        const restoreTxt = toRestore.join('\n');
        promptEl.value = promptEl.value ? (restoreTxt + '\n' + promptEl.value) : restoreTxt;
        autoResizePrompt();
        showToast('Thinking finished right as your note arrived; press Enter to send it next.', 'warn');
      }
    }
  }

  async function runCompletion() {
    const th = activeThread();
    sendBtn.style.display = 'none';
    stopBtn.style.display = '';
    aborters = [];
    liveThinkTargets = [];
    syncPromptInterjectHint();

    try {
      if (arenaMode) {
        const apiMsgs = buildApiMessages(th);
        const mA = $('arenaModelA').value || modelSelect.value || 'default';
        const mB = $('arenaModelB').value || modelSelect.value || 'default';
        const entry = {role: 'arena', a: {model: mA, content: '', reasoning: '', interjections: [], meta: 'Streaming…'}, b: {model: mB, content: '', reasoning: '', interjections: [], meta: 'Streaming…'}};
        th.messages.push(entry);
        renderMessages();
        const a1 = new AbortController(), a2 = new AbortController();
        aborters.push(a1, a2);
        liveThinkTargets = [null, null];
        const restoredArenaNotes = new Set();
        await Promise.all([
          streamSingle(mA, apiMsgs, (c, r, meta, tcs, lm) => { entry.a.content = c; entry.a.reasoning = r; entry.a.meta = meta; entry.a.tool_calls = tcs; if (lm) { entry.a.requestId = lm.requestId; entry.a.thinkClosed = lm.thinkClosed; liveThinkTargets[0] = Object.assign({}, lm, {entry: entry.a}); syncPromptInterjectHint(); } if (activeThreadId === th.id) renderMessages(true); }, a1, null)
            .then(res => { liveThinkTargets[0] = null; syncPromptInterjectHint(); Object.assign(entry.a, res); reconcileAppliedInterjections(entry.a, res, restoredArenaNotes); })
            .catch(e => { liveThinkTargets[0] = null; syncPromptInterjectHint(); if (e.name === 'AbortError') entry.a.meta = 'Stopped'; else entry.a.content = 'Error: ' + e.message; }),
          streamSingle(mB, apiMsgs, (c, r, meta, tcs, lm) => { entry.b.content = c; entry.b.reasoning = r; entry.b.meta = meta; entry.b.tool_calls = tcs; if (lm) { entry.b.requestId = lm.requestId; entry.b.thinkClosed = lm.thinkClosed; liveThinkTargets[1] = Object.assign({}, lm, {entry: entry.b}); syncPromptInterjectHint(); } if (activeThreadId === th.id) renderMessages(true); }, a2, null)
            .then(res => { liveThinkTargets[1] = null; syncPromptInterjectHint(); Object.assign(entry.b, res); reconcileAppliedInterjections(entry.b, res, restoredArenaNotes); })
            .catch(e => { liveThinkTargets[1] = null; syncPromptInterjectHint(); if (e.name === 'AbortError') entry.b.meta = 'Stopped'; else entry.b.content = 'Error: ' + e.message; })
        ]);
      } else {
        if (serverToolsReady) { try { await serverToolsReady; } catch (_) {} }
        const model = modelSelect.value || 'default';
        const maxSteps = toolPrefs.enabled ? Math.min(20, Math.max(1, toolPrefs.maxSteps || 8)) : 1;
        for (let step = 0; step < maxSteps; step++) {
          const apiMsgs = buildApiMessages(th);
          const {apiTools, byName} = collectActiveTools();
          const toolsPayload = (toolPrefs.enabled && apiTools.length)
            ? {tools: apiTools, tool_choice: toolPrefs.toolChoice || 'auto'}
            : null;
          const displayModel = activeLiveFusion
            ? (activeLiveFusion.alias || ('fusion:' + activeLiveFusion.mode))
            : model;
          const entry = {role: 'assistant', model: displayModel, content: '', reasoning: '', interjections: [], tool_calls: [], meta: 'Streaming…'};
          th.messages.push(entry);
          const ac = new AbortController();
          aborters = [ac];
          liveThinkTargets = [];
          syncPromptInterjectHint();
          startWaitPolling('Loading ' + model + '…');
          if (activeThreadId === th.id) renderMessages();
          const res = await streamSingle(model, apiMsgs, (c, r, meta, tcs, lm) => {
            if (c || r || (tcs && tcs.length)) stopWaitPolling();
            entry.content = c; entry.reasoning = r; entry.meta = meta; entry.tool_calls = tcs;
            if (lm) { entry.requestId = lm.requestId; entry.thinkClosed = lm.thinkClosed; liveThinkTargets = [Object.assign({}, lm, {entry})]; syncPromptInterjectHint(); }
            if (activeThreadId === th.id) renderMessages(true);
          }, ac, toolsPayload);
          liveThinkTargets = [];
          syncPromptInterjectHint();
          Object.assign(entry, res);
          reconcileAppliedInterjections(entry, res, null);
          const hasNextTools = toolPrefs.enabled && res.tool_calls && res.tool_calls.length > 0;
          if (!hasNextTools) break;
          saveThreads();
          if (activeThreadId === th.id) renderMessages();

          for (const tc of res.tool_calls) {
            if (ac.signal.aborted) break;
            await executeSingleToolCall(tc, byName, th, ac);
            saveThreads();
          }
          if (ac.signal.aborted) break;
          if (step + 1 === maxSteps) {
            entry.meta = (entry.meta ? entry.meta + ' · ' : '') + 'max_tool_steps';
          }
        }
      }
      saveThreads();
      if ((arenaMode && (($('arenaModelA').value && modelMetaMap[$('arenaModelA').value] && !modelMetaMap[$('arenaModelA').value].loaded) ||
                         ($('arenaModelB').value && modelMetaMap[$('arenaModelB').value] && !modelMetaMap[$('arenaModelB').value].loaded))) ||
          (!arenaMode && modelSelect.value && modelMetaMap[modelSelect.value] && !modelMetaMap[modelSelect.value].loaded)) {
        refreshModels();
      }
      pollTelemetry();
    } catch (err) {
      const last = th.messages[th.messages.length - 1];
      if (err.name === 'AbortError') {
        if (last && last.role === 'assistant') last.meta = (last.meta === 'Streaming…' ? 'Stopped' : last.meta + ' (stopped)');
        if (last && last.role === 'tool') { last.status = 'denied'; last.content = JSON.stringify({aborted: true}); }
      } else {
        if (last && last.role === 'assistant') { last.content = 'Error: ' + err.message; last.meta = 'Error'; }
      }
      saveThreads();
      if (activeThreadId === th.id) renderMessages();
    } finally {
      stopWaitPolling();
      rejectPendingToolPrompts();
      aborters = [];
      liveThinkTargets = [];
      syncPromptInterjectHint();
      sendBtn.style.display = '';
      stopBtn.style.display = 'none';
      if (activeThreadId === th.id) renderMessages();
    }
  }

  async function send() {
    let text = promptEl.value.trim();
    if ((!text && !attachments.length) || aborters.length) return;
    if (!loadedModels.length) {
      showToast('No models loaded. Click Models to pull one, or start with --models-dir <path>.', 'warn');
      return;
    }
    const th = activeThread();
    const textAtts = attachments.filter(a => !a.isImage);
    const imgAtts = attachments.filter(a => a.isImage && a.dataUrl).map(a => a.dataUrl);
    if (attachments.length) {
      if (!Array.isArray(th.attachedFiles)) th.attachedFiles = [];
      textAtts.forEach(a => th.attachedFiles.push({name: a.name, content: a.content}));
      if (textAtts.length) {
        const filesBlock = textAtts.map(a => `[Attached file: ${a.name}]\n\`\`\`\n${a.content}\n\`\`\``).join('\n\n');
        text = text ? (filesBlock + '\n\n' + text) : filesBlock;
      }
      attachments = [];
      renderAttachments();
    }
    clearPromptInput();
    if (!th.messages.length) {
      th.title = (text || 'Image prompt').replace(/\s+/g, ' ').slice(0, 36);
      renderThreads();
    }
    const umsg = {role: 'user', content: text};
    if (imgAtts.length) umsg.images = imgAtts;
    th.messages.push(umsg);
    stickToBottom = true;
    saveThreads();
    renderMessages();
    await runCompletion();
  }

  function autoResizePrompt() {
    if (!promptEl.value) {
      if (promptEl.style.height && promptEl.style.height !== '34px') {
        promptEl.style.height = '34px';
      }
      return;
    }
    const curH = promptEl.clientHeight || 34;
    if (curH <= 34 && promptEl.scrollHeight <= 34) return;
    promptEl.style.height = '34px';
    const nextPx = Math.min(180, Math.max(34, promptEl.scrollHeight)) + 'px';
    if (promptEl.style.height !== nextPx) promptEl.style.height = nextPx;
  }
  promptEl.addEventListener('input', autoResizePrompt);

  sendBtn.onclick = send;
  stopBtn.onclick = () => {
    rejectPendingToolPrompts();
    aborters.forEach(a => a.abort());
    fetch('/v1/cancel', {method: 'POST', headers: apiHeaders()}).catch(() => {});
  };
  let imeComposing = false;
  let imeEnterDuringComp = false;
  let pendingPostCompEnter = false;
  let lastCompEnd = 0;
  function resetPromptImeState() {
    imeComposing = false;
    imeEnterDuringComp = false;
    pendingPostCompEnter = false;
  }
  function clearPromptInput() {
    const wasFocused = (document.activeElement === promptEl);
    resetPromptImeState();
    promptEl.value = '';
    if (wasFocused) {
      promptEl.blur();
      promptEl.focus();
    }
    promptEl.style.height = '34px';
  }
  promptEl.addEventListener('blur', resetPromptImeState);
  promptEl.addEventListener('compositionstart', () => {
    imeComposing = true;
    imeEnterDuringComp = false;
    pendingPostCompEnter = false;
  });
  promptEl.addEventListener('compositionend', () => {
    imeComposing = false;
    pendingPostCompEnter = !imeEnterDuringComp;
    imeEnterDuringComp = false;
    lastCompEnd = performance.now();
  });
  promptEl.addEventListener('keydown', e => {
    if (!e.isComposing && e.keyCode !== 229 && imeComposing) {
      imeComposing = false;
    }
    if (e.key !== 'Enter') {
      if (!e.isComposing && !imeComposing) pendingPostCompEnter = false;
      return;
    }
    if (e.shiftKey || e.altKey) return;
    if (e.metaKey || e.ctrlKey) {
      pendingPostCompEnter = false;
      e.preventDefault();
      if (aborters.length > 0) {
        interjectLiveThinking();
      } else {
        send();
      }
      return;
    }
    if (e.isComposing || imeComposing) {
      imeEnterDuringComp = true;
      return;
    }
    if (e.keyCode === 229 || (pendingPostCompEnter && (performance.now() - lastCompEnd) < 50)) {
      pendingPostCompEnter = false;
      e.preventDefault();
      return;
    }
    pendingPostCompEnter = false;
    e.preventDefault();
    send();
  });

  $('newChatBtn').onclick = createThread;
  $('threadSearch').oninput = renderThreads;
  $('toggleSidebarBtn').onclick = () => shell.classList.toggle('sidebar-hidden');
  $('closePreviewBtn').onclick = () => shell.classList.remove('has-preview');
  try {
    const savedTheme = localStorage.getItem('phollama_theme');
    if (savedTheme === 'light' || savedTheme === 'dark') document.documentElement.dataset.theme = savedTheme;
  } catch (_) {}
  $('themeBtn').onclick = () => {
    const h = document.documentElement;
    h.dataset.theme = h.dataset.theme === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('phollama_theme', h.dataset.theme); } catch (_) {}
  };
  $('sysPreset').onchange = () => { $('sysPrompt').value = $('sysPreset').value; };
)HTML";
    s += R"HTML(  $('thinkBudget').onchange = () => {
    const tb = parseInt($('thinkBudget').value, 10);
    const mv = parseInt($('maxTokInput').value, 10);
    if (tb > 0 && (!Number.isFinite(mv) || mv <= tb)) {
      $('maxTokInput').value = String(Math.min(32768, tb + 1024));
    }
    updateCtxHint();
  };
  $('tempInput').addEventListener('input', () => { tempUserEdited = true; });
  $('tempInput').addEventListener('change', () => { tempUserEdited = true; });
  $('repPenInput').addEventListener('input', () => { repPenUserEdited = true; });
  $('repPenInput').addEventListener('change', () => { repPenUserEdited = true; });
  $('presPenInput').addEventListener('input', () => { presPenUserEdited = true; });
  $('presPenInput').addEventListener('change', () => { presPenUserEdited = true; });
  $('maxTokInput').addEventListener('input', updateCtxHint);
  modelSelect.addEventListener('change', () => {
    if (activeLiveFusion) {
      activeLiveFusion = null;
      updateFusionBar();
    }
    updateCtxHint();
    syncModelSamplingDefaults();
  });
  $('arenaBtn').onclick = () => {
    arenaMode = !arenaMode;
    $('arenaBtn').classList.toggle('active-tab', arenaMode);
    $('arenaBar').classList.toggle('show', arenaMode);
    if (arenaMode && activeLiveFusion) {
      activeLiveFusion = null;
      updateFusionBar();
    }
  };

  const shortModelName = s => String(s || '').split(/[\\/]/).pop().replace(/\.gguf$/i, '');

  function updateFusionBar() {
    const bar = $('fusionBar');
    const txt = $('fusionBarText');
    const btn = $('fusionBtn');
    const selMeta = modelMetaMap[modelSelect.value];
    if (activeLiveFusion) {
      btn.classList.add('active-tab');
      bar.classList.add('show');
      txt.textContent = 'Live: ' + activeLiveFusion.mode + ' (' + (activeLiveFusion.models || []).map(shortModelName).join(' + ') + ')';
    } else if (selMeta && selMeta.fusion) {
      btn.classList.add('active-tab');
      bar.classList.add('show');
      txt.textContent = 'Active: ' + selMeta.fusion.mode + ' (' + (selMeta.fusion.models || []).map(shortModelName).join(' + ') + ')';
    } else {
      btn.classList.remove('active-tab');
      bar.classList.remove('show');
      txt.textContent = '';
    }
  }

  function buildFusionModelRow(containerId, defaultIdx) {
    const cont = $(containerId);
    const row = document.createElement('div');
    row.style.cssText = 'display:flex;gap:6px;align-items:center';
    const sel = document.createElement('select');
    sel.style.flex = '1';
    const baseModels = loadedModels.filter(id => !(modelMetaMap[id] && modelMetaMap[id].fusion));
    const pool = baseModels.length ? baseModels : loadedModels;
    sel.innerHTML = pool.map(id => `<option value="${esc(id)}">${esc(id)}</option>`).join('');
    if (pool.length > defaultIdx) sel.selectedIndex = defaultIdx;
    const rm = document.createElement('button');
    rm.className = 'sm';
    rm.textContent = 'x';
    rm.onclick = () => { if (cont.children.length > 2) row.remove(); };
    row.appendChild(sel);
    row.appendChild(rm);
    cont.appendChild(row);
  }

  function getSelectedFusionModels(containerId) {
    return Array.from($(containerId).querySelectorAll('select')).map(s => s.value).filter(Boolean);
  }

  function parseCsvWeights(str) {
    if (!str || !str.trim()) return [];
    return str.split(',').map(x => parseFloat(x.trim())).filter(n => Number.isFinite(n));
  }

  function populateFusionSelects() {
    const baseModels = loadedModels.filter(id => !(modelMetaMap[id] && modelMetaMap[id].fusion));
    const pool = baseModels.length ? baseModels : loadedModels;
    const opts = pool.map(id => `<option value="${esc(id)}">${esc(id)}</option>`).join('');
    ['pxBase','pxExpert','pxAnti','trReasoner','trWriter','moaAggregator'].forEach(id => {
      const el = $(id);
      if (!el) return;
      const prev = el.value;
      el.innerHTML = opts;
      if (pool.includes(prev)) el.value = prev;
      else if (id === 'trWriter' && pool.length > 1) el.selectedIndex = 1;
      else if (id === 'pxExpert' && pool.length > 1) el.selectedIndex = 1;
      else if (id === 'pxAnti' && pool.length > 2) el.selectedIndex = 2;
    });
    if (!$('wmModelsList').children.length) {
      buildFusionModelRow('wmModelsList', 0);
      buildFusionModelRow('wmModelsList', pool.length > 1 ? 1 : 0);
    }
    if (!$('lgModelsList').children.length) {
      buildFusionModelRow('lgModelsList', 0);
      buildFusionModelRow('lgModelsList', pool.length > 1 ? 1 : 0);
    }
    if (!$('moaProposersList').children.length) {
      buildFusionModelRow('moaProposersList', 0);
      buildFusionModelRow('moaProposersList', pool.length > 1 ? 1 : 0);
    }
    renderRegisteredFusedModels();
  }

  function renderRegisteredFusedModels() {
    const list = $('registeredFusedList');
    if (!list) return;
    const fused = loadedModels.filter(id => modelMetaMap[id] && modelMetaMap[id].fusion);
    if (!fused.length) {
      list.innerHTML = '<div style="font-size:12px;color:var(--muted)">No fused models registered yet.</div>';
      return;
    }
    list.innerHTML = fused.map(id => {
      const f = modelMetaMap[id].fusion;
      return `<div class="tool-item" style="display:flex;align-items:center;justify-content:space-between;gap:8px">` +
        `<div style="min-width:0"><b style="font-size:12.5px">${esc(id)}</b>` +
        `<div style="font-size:11px;color:var(--muted)">${esc(f.mode)} &middot; ${esc((f.models || []).map(shortModelName).join(' + '))}</div></div>` +
        `<div style="display:flex;gap:6px">` +
        `<button class="sm" data-fsel="${esc(id)}">Select</button>` +
        `<button class="sm danger" data-fdel="${esc(id)}">Unload</button>` +
        `</div></div>`;
    }).join('');
    list.querySelectorAll('[data-fsel]').forEach(b => {
      b.onclick = () => {
        activeLiveFusion = null;
        modelSelect.value = b.dataset.fsel;
        updateFusionBar();
        $('fusionModal').classList.remove('open');
      };
    });
    list.querySelectorAll('[data-fdel]').forEach(b => {
      b.onclick = async () => {
        await fetch('/v1/models/fusion/delete', {
          method: 'POST', headers: apiHeaders(), body: JSON.stringify({id: b.dataset.fdel})
        });
        await refreshModels();
        renderRegisteredFusedModels();
      };
    });
  }

  async function saveFusionModel(cfg, statusElId) {
    const st = $(statusElId);
    const buildBtn = (statusElId === 'wmStatus') ? $('wmBuildBtn') : null;
    if (buildBtn) buildBtn.disabled = true;
    st.innerHTML =
      '<div class="fusion-status-live">' +
        '<div class="fusion-status-row">' +
          '<span class="typing-dots"><span></span><span></span><span></span></span>' +
          '<span class="fusion-shimmer" data-fmsg>Building fused model…</span>' +
          '<span class="fusion-pct" data-fpct></span>' +
        '</div>' +
        '<div class="wait-bar"><div class="wait-bar-fill indet" data-fbar></div></div>' +
      '</div>';
    const fmsg = st.querySelector('[data-fmsg]');
    const fpct = st.querySelector('[data-fpct]');
    const fbar = st.querySelector('[data-fbar]');
    let pollInFlight = false;
    const pollTimer = setInterval(async () => {
      if (pollInFlight) return;
      pollInFlight = true;
      try {
        const pr = await fetch('/v1/telemetry', {headers: apiHeaders()});
        if (!pr.ok) return;
        const t = await pr.json();
        const ld = t && t.loading;
        if (ld && ld.active) {
          const rawP = Number(ld.progress || 0);
          const pct = Math.max(1, Math.min(99, Math.round(rawP * 100)));
          const stage = ld.stage ? (' (' + ld.stage + ')') : '';
          if (fmsg) fmsg.textContent = 'Building fused model' + stage + '…';
          if (fpct) fpct.textContent = pct + '%';
          if (fbar && rawP > 0.01) {
            fbar.className = 'wait-bar-fill';
            fbar.style.width = pct + '%';
          }
        }
      } catch (_) {} finally {
        pollInFlight = false;
      }
    }, 180);
    try {
      const r = await fetch('/v1/models/fusion', {
        method: 'POST', headers: apiHeaders(), body: JSON.stringify(cfg)
      });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) {
        st.innerHTML = '<span class="fusion-err">Error: ' + esc((j && j.error && j.error.message) ? j.error.message : ('HTTP ' + r.status)) + '</span>';
        return;
      }
      st.innerHTML = '<span class="fusion-ok">Registered: ' + esc(j.id) + '</span>';
      activeLiveFusion = null;
      await refreshModels();
      if (j.id) modelSelect.value = j.id;
      updateFusionBar();
      renderRegisteredFusedModels();
    } catch (e) {
      st.innerHTML = '<span class="fusion-err">Error: ' + esc(e.message || e) + '</span>';
    } finally {
      clearInterval(pollTimer);
      if (buildBtn) buildBtn.disabled = false;
    }
  }

  function applyLiveFusion(cfg, statusElId) {
    activeLiveFusion = cfg;
    if (arenaMode) {
      arenaMode = false;
      $('arenaBtn').classList.remove('active-tab');
      $('arenaBar').classList.remove('show');
    }
    updateFusionBar();
    $(statusElId).textContent = 'Active live in chat.';
    $('fusionModal').classList.remove('open');
  }

  $('fusionBtn').onclick = () => { populateFusionSelects(); $('fusionModal').classList.add('open'); };
  $('fusionEditBtn').onclick = () => { populateFusionSelects(); $('fusionModal').classList.add('open'); };
  $('fusionOffBtn').onclick = () => { activeLiveFusion = null; updateFusionBar(); };
  $('closeFusionBtn').onclick = () => $('fusionModal').classList.remove('open');
  $('fusionModal').onclick = e => { if (e.target === $('fusionModal')) $('fusionModal').classList.remove('open'); };
  $('fusionTabBar').querySelectorAll('button').forEach(btn => {
    btn.onclick = () => {
      $('fusionTabBar').querySelectorAll('button').forEach(b => b.classList.remove('active-tab'));
      btn.classList.add('active-tab');
      const t = btn.dataset.ftab;
      ['weight','logit','relay','moa'].forEach(k => {
        $('ftabPanel-' + k).classList.toggle('active', k === t);
      });
    };
  });
  $('wmMethod').onchange = () => {
    const isSlerp = $('wmMethod').value === 'slerp';
    $('wmSlerpWrap').style.display = isSlerp ? 'flex' : 'none';
    $('wmWeightsWrap').style.display = isSlerp ? 'none' : 'flex';
  };
  $('wmAddModelBtn').onclick = () => buildFusionModelRow('wmModelsList', 0);
  $('wmBuildBtn').onclick = () => {
    const method = $('wmMethod').value;
    const cfg = {
      mode: 'weight_merge',
      merge_method: method,
      models: getSelectedFusionModels('wmModelsList'),
      dense_quant: $('wmDenseQuant').value,
      alias: $('wmAlias').value.trim()
    };
    if (method === 'slerp') cfg.slerp_t = parseFloat($('wmSlerpT').value) || 0.5;
    else {
      const ws = parseCsvWeights($('wmWeights').value);
      if (ws.length) cfg.weights = ws;
    }
    saveFusionModel(cfg, 'wmStatus');
  };
  $('lgMode').onchange = () => {
    const isProxy = $('lgMode').value === 'proxy_tuning';
    $('lgEnsembleBox').style.display = isProxy ? 'none' : 'grid';
    $('lgProxyBox').style.display = isProxy ? 'grid' : 'none';
  };
  $('lgAddModelBtn').onclick = () => buildFusionModelRow('lgModelsList', 0);
  function collectLogitCfg() {
    const mode = $('lgMode').value;
    const cfg = {mode, normalize_logprobs: $('lgNormLogprobs').checked, alias: $('lgAlias').value.trim()};
    if (mode === 'proxy_tuning') {
      cfg.models = [$('pxBase').value, $('pxExpert').value, $('pxAnti').value];
      cfg.proxy_alpha = parseFloat($('pxAlpha').value);
      if (!Number.isFinite(cfg.proxy_alpha)) cfg.proxy_alpha = 1.0;
    } else {
      cfg.models = getSelectedFusionModels('lgModelsList');
      const ws = parseCsvWeights($('lgWeights').value);
      if (ws.length) cfg.weights = ws;
    }
    return cfg;
  }
  $('lgUseLiveBtn').onclick = () => applyLiveFusion(collectLogitCfg(), 'lgStatus');
  $('lgSaveBtn').onclick = () => saveFusionModel(collectLogitCfg(), 'lgStatus');
  function collectRelayCfg() {
    return {mode: 'think_relay', models: [$('trReasoner').value, $('trWriter').value], alias: $('trAlias').value.trim()};
  }
  $('trUseLiveBtn').onclick = () => applyLiveFusion(collectRelayCfg(), 'trStatus');
  $('trSaveBtn').onclick = () => saveFusionModel(collectRelayCfg(), 'trStatus');
  $('moaAddProposerBtn').onclick = () => buildFusionModelRow('moaProposersList', 0);
  function collectMoaCfg() {
    const cfg = {mode: 'moa', models: getSelectedFusionModels('moaProposersList'), aggregator_model: $('moaAggregator').value, alias: $('moaAlias').value.trim()};
    const pt = parseInt($('moaPropTokens') ? $('moaPropTokens').value : '', 10);
    if (Number.isFinite(pt) && pt > 0) cfg.moa_proposer_max_tokens = pt;
    return cfg;
  }
  $('moaUseLiveBtn').onclick = () => applyLiveFusion(collectMoaCfg(), 'moaStatus');
  $('moaSaveBtn').onclick = () => saveFusionModel(collectMoaCfg(), 'moaStatus');
)HTML";
    s += R"HTML(
  $('clearKvBtn').onclick = async () => {
    const b = $('clearKvBtn');
    try {
      const r = await fetch('/v1/cache/clear', {method: 'POST', headers: apiHeaders()});
      b.textContent = r.ok ? 'Cleared!' : 'Error';
    } catch (_) { b.textContent = 'Error'; }
    setTimeout(() => { b.textContent = 'Clear KV'; }, 1400);
  };

  $('attachBtn').onclick = () => $('fileInput').click();
  $('fileInput').onchange = e => { handleFiles(e.target.files); e.target.value = ''; };

  // Undo banner handlers (shared by Rewind and Compact)
  if ($('undoRewindBtn')) {
    $('undoRewindBtn').onclick = () => {
      const snap = window._rewindSnapshot;
      if (snap) {
        const th = threads.find(t => t.id === snap.threadId);
        if (th) { th.messages = snap.messages; stickToBottom = true; saveThreads(); renderMessages(); showToast('Restored previous messages.', 'ok'); }
      }
      hideUndoBar();
    };
  }
  if ($('dismissUndoBtn')) {
    $('dismissUndoBtn').onclick = hideUndoBar;
  }

  // Persist HUD controls
  if ($('voiceLang')) $('voiceLang').addEventListener('change', saveUiPrefs);
  if ($('autoCompactChk')) $('autoCompactChk').addEventListener('change', saveUiPrefs);
  if ($('compactEffortSel')) $('compactEffortSel').addEventListener('change', saveUiPrefs);

  // Paste images directly from clipboard
  promptEl.addEventListener('paste', e => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    const files = [];
    for (let i = 0; i < items.length; i++) {
      if (items[i].kind === 'file' && /^image\//i.test(items[i].type || '')) {
        const f = items[i].getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length) {
      handleFiles(files);
      showToast('Attached ' + files.length + ' image(s) from clipboard.', 'ok');
    }
  });

  // Voice dictation (Web Speech API)
  const MIC_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/><line x1="8" y1="22" x2="16" y2="22"/></svg>';
  const STOP_SVG = '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2.5"/></svg>';
  let _speechRec = null;
  function setVoiceUi(active, langLabel) {
    const mb = $('micBtn');
    const vb = $('voiceBanner');
    const vt = $('voiceBannerText');
    if (mb) {
      mb.classList.toggle('recording', !!active);
      mb.innerHTML = active ? STOP_SVG : MIC_SVG;
      mb.title = active ? 'Stop dictation' : 'Voice dictation';
    }
    if (vb) vb.classList.toggle('show', !!active);
    if (vt) vt.textContent = langLabel ? ('Listening (' + langLabel + ')…') : 'Listening…';
  }
  if ($('voiceStopBtn')) {
    $('voiceStopBtn').onclick = () => {
      if (_speechRec) { try { _speechRec.stop(); } catch (_) {} _speechRec = null; }
      setVoiceUi(false, '');
    };
  }
  if ($('micBtn')) {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      $('micBtn').disabled = true;
      $('micBtn').title = 'Voice dictation unavailable in this browser';
    } else {
      $('micBtn').onclick = () => {
        if (_speechRec) {
          try { _speechRec.stop(); } catch (_) {}
          _speechRec = null;
          setVoiceUi(false, '');
          return;
        }
        _speechRec = new SR();
        _speechRec.interimResults = true;
        _speechRec.continuous = false;
        const lang = $('voiceLang') ? $('voiceLang').value : '';
        if (lang) _speechRec.lang = lang;
        const base = promptEl.value;
        setVoiceUi(true, lang);
        _speechRec.onresult = ev => {
          let transcript = '';
          for (let i = 0; i < ev.results.length; i++) transcript += ev.results[i][0].transcript;
          promptEl.value = (base ? (base + ' ') : '') + transcript;
          autoResizePrompt();
          const vt = $('voiceBannerText');
          if (vt && transcript.trim()) vt.textContent = (lang ? ('[' + lang + '] ') : '') + transcript.trim().slice(-64);
        };
        _speechRec.onend = () => { _speechRec = null; setVoiceUi(false, ''); };
        _speechRec.onerror = ev => {
          _speechRec = null;
          setVoiceUi(false, '');
          const code = (ev && ev.error) ? String(ev.error) : 'unknown';
          if (code !== 'aborted' && code !== 'no-speech') {
            showToast('Voice dictation error: ' + code, 'error');
          }
        };
        try { _speechRec.start(); } catch (e) {
          _speechRec = null;
          setVoiceUi(false, '');
          showToast('Could not start voice dictation.', 'error');
        }
      };
    }
  }

  // Streaming Compact button with live inline progress card
  if ($('compactBtn')) {
    $('compactBtn').onclick = async () => {
      if (aborters.length || compactAborter) return;
      const th = activeThread();
      if (!th || !Array.isArray(th.messages)) return;
      const nonSysCount = th.messages.filter(m => m.role !== 'system').length;
      if (nonSysCount < 3) {
        showToast('Need at least 3 messages to compact.', 'warn');
        return;
      }
      const effort = $('compactEffortSel') ? $('compactEffortSel').value : 'off';
      const keepRecent = Math.min(4, Math.max(1, nonSysCount - 2));
      const estSummarize = Math.max(1, nonSysCount - keepRecent);
      const preCompactSnap = {threadId: th.id, messages: JSON.parse(JSON.stringify(th.messages))};
      const btn = $('compactBtn');
      const ac = new AbortController();
      compactAborter = ac;
      activeCompactThreadId = th.id;
      btn.disabled = true;
      btn.classList.add('active-tab');
      btn.textContent = 'Compacting…';

      const card = document.createElement('div');
      card.className = 'compact-progress-card';
      card.innerHTML =
        '<div class="compact-progress-head">' +
          '<div class="compact-progress-title">' +
            '<span class="typing-dots"><span></span><span></span><span></span></span>' +
            '<span class="fusion-shimmer" data-ctitle>Compacting conversation…</span>' +
          '</div>' +
          '<button class="sm danger" type="button" data-ccancel>Cancel</button>' +
        '</div>' +
        '<div class="compact-progress-meta">' +
          '<span data-cstage>Summarizing ' + estSummarize + ' earlier messages · effort: ' + esc(effort) + '</span>' +
          '<span data-ctime>0.0s</span>' +
          '<span data-ctoks></span>' +
        '</div>' +
        '<div class="wait-bar"><div class="wait-bar-fill indet"></div></div>' +
        '<div class="compact-preview" style="display:none" data-cprev></div>';
      const ctitle = card.querySelector('[data-ctitle]');
      const cstage = card.querySelector('[data-cstage]');
      const ctime = card.querySelector('[data-ctime]');
      const ctoks = card.querySelector('[data-ctoks]');
      const cprev = card.querySelector('[data-cprev]');
      const ccancel = card.querySelector('[data-ccancel]');
      ccancel.onclick = () => {
        ac.abort();
        fetch('/v1/cancel', {method: 'POST', headers: apiHeaders()}).catch(() => {});
      };
      activeCompactCardEl = card;
      messagesEl.appendChild(card);
      messagesEl.scrollTop = messagesEl.scrollHeight;

      const t0 = performance.now();
      const timer = setInterval(() => {
        if (ctime) ctime.textContent = ((performance.now() - t0) / 1000).toFixed(1) + 's';
      }, 100);

      let accRaw = '';
      let doneEvent = null;
      try {
        const r = await fetch('/v1/compact', {
          method: 'POST',
          headers: apiHeaders(),
          signal: ac.signal,
          body: JSON.stringify({
            model: $('modelSelect').value,
            messages: th.messages.map(m => ({role: m.role, content: m.content || ''})),
            keep_recent: keepRecent,
            reasoning_effort: effort,
            stream: true
          })
        });
        if (!r.ok) {
          throw new Error('HTTP ' + r.status + ' ' + await r.text());
        }
        const reader = r.body.getReader();
        const dec = new TextDecoder();
        let buf = '';
        while (true) {
          const {value, done} = await reader.read();
          if (done) break;
          buf += dec.decode(value, {stream: true});
          const lines = buf.split('\n');
          buf = lines.pop() || '';
          for (const line of lines) {
            const s = line.trim();
            if (!s.startsWith('data:')) continue;
            const d = s.slice(5).trim();
            if (!d || d === '[DONE]') continue;
            let j = null;
            try { j = JSON.parse(d); } catch (_) { continue; }
            if (j.type === 'progress') {
              const cnt = Number(j.summarizing_messages || estSummarize);
              if (cstage) cstage.textContent = 'Summarizing ' + cnt + ' earlier messages · effort: ' + (j.reasoning_effort || effort);
            } else if (j.type === 'delta') {
              accRaw += String(j.delta || '');
              const parsed = splitThink(accRaw);
              const previewTxt = (parsed.body || parsed.think || '').trim();
              if (previewTxt && cprev) {
                cprev.style.display = 'block';
                cprev.textContent = previewTxt;
                cprev.scrollTop = cprev.scrollHeight;
              }
              if (ctoks && Number(j.generated_tokens) > 0) {
                ctoks.textContent = Number(j.generated_tokens) + ' tok';
              }
              if (ctitle && previewTxt) ctitle.textContent = 'Writing summary…';
              const nearBottom = (messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight) < 120;
              if (nearBottom) messagesEl.scrollTop = messagesEl.scrollHeight;
            } else if (j.type === 'done') {
              doneEvent = j;
            } else if (j.type === 'error') {
              const err = new Error(j.error || 'Compaction failed');
              if (j.cancelled) err.name = 'AbortError';
              throw err;
            }
          }
        }
        if (doneEvent && Array.isArray(doneEvent.messages)) {
          const sec = ((Number(doneEvent.elapsed_ms) || (performance.now() - t0)) / 1000).toFixed(1);
          if (doneEvent.did_compact === false) {
            showToast('Conversation is already compact.', 'warn');
          } else {
            const metaLine = doneEvent.original_messages + ' -> ' + doneEvent.compacted_messages +
              ' msgs · ' + doneEvent.original_tokens + ' -> ' + doneEvent.compacted_tokens + ' tok · ' + sec + 's';
            let metaAssigned = false;
            th.messages = doneEvent.messages.map(m => {
              const item = {role: m.role, content: m.content || ''};
              if (!metaAssigned && m.role === 'system' && /^\[Compacted conversation summary\]/i.test(item.content)) {
                item.meta = metaLine;
                metaAssigned = true;
              }
              return item;
            });
            stickToBottom = true;
            saveThreads();
            showUndoBar('Compacted: ' + metaLine, preCompactSnap, 'ok');
          }
        } else {
          throw new Error('Compaction stream ended unexpectedly.');
        }
      } catch (e) {
        if (e && e.name === 'AbortError') {
          showToast('Compaction cancelled.', 'warn');
        } else {
          showToast('Compact failed: ' + (e && e.message ? e.message : String(e)), 'error');
        }
      } finally {
        clearInterval(timer);
        if (card.parentNode) card.parentNode.removeChild(card);
        activeCompactCardEl = null;
        activeCompactThreadId = null;
        compactAborter = null;
        btn.disabled = false;
        btn.classList.remove('active-tab');
        btn.textContent = 'Compact';
        renderMessages();
      }
    };
  }

  // Workspace & Deliverables sidebar
  let _wsFilesCache = [];
  let _wsActivePath = '';
  let _wsPreviewText = '';
  let _wsWorkdir = '';

  function renderWorkspaceList() {
    const list = $('workspaceFilesList');
    if (!list) return;
    const q = ($('workspaceFilter') ? $('workspaceFilter').value : '').trim().toLowerCase();
    const filtered = _wsFilesCache.filter(f => !q || String(f.path || '').toLowerCase().includes(q));
    list.innerHTML = '';
    if (!filtered.length) {
      const msg = _wsFilesCache.length
        ? 'No files match "' + q + '".'
        : (_wsWorkdir
            ? 'No workspace files or deliverables found.'
            : 'Workspace root is not configured. Restart with --enable-local-tools --tools-root <dir> to browse project files.');
      list.innerHTML = '<div class="ws-empty">' + esc(msg) + '</div>';
      return;
    }
    filtered.forEach(f => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'ws-file-btn' + (f.path === _wsActivePath ? ' active' : '');
      const tag = document.createElement('span');
      tag.className = 'ws-kind-tag';
      tag.textContent = f.kind === 'image' ? 'IMG' : (f.source === 'artifact' ? 'ART' : 'FILE');
      const name = document.createElement('span');
      name.style.cssText = 'overflow:hidden;text-overflow:ellipsis';
      name.textContent = f.path;
      btn.appendChild(tag);
      btn.appendChild(name);
      btn.onclick = async () => {
        _wsActivePath = f.path;
        renderWorkspaceList();
        const wrap = $('workspacePreviewWrap');
        const prev = $('workspacePreview');
        const pname = $('workspacePreviewName');
        const cbtn = $('wsCopyBtn');
        const abtn = $('wsAttachBtn');
        if (wrap) wrap.classList.add('show');
        if (pname) pname.textContent = f.path;
        if (cbtn) cbtn.style.display = 'none';
        if (abtn) abtn.style.display = 'none';
        _wsPreviewText = '';
        if (f.kind === 'image' && f.url) {
)HTML";
    s += R"HTML(          prev.innerHTML = '<img src="' + esc(f.url) + '" alt="' + esc(f.path) + '">';
        } else {
          prev.textContent = 'Loading…';
          try {
            const fr = await fetch('/v1/workspace/file?path=' + encodeURIComponent(f.path), {headers: apiHeaders()});
            if (fr.ok) {
              _wsPreviewText = await fr.text();
              prev.textContent = _wsPreviewText.slice(0, 12000);
              if (cbtn) cbtn.style.display = '';
              if (abtn) abtn.style.display = '';
            } else {
              prev.textContent = 'Failed to load file (HTTP ' + fr.status + ').';
            }
          } catch (_) {
            prev.textContent = 'Failed to load file.';
          }
        }
      };
      list.appendChild(btn);
    });
  }

  async function refreshWorkspaceSidebar() {
    const list = $('workspaceFilesList');
    if (!list) return;
    list.innerHTML = '<div class="ws-empty">Loading…</div>';
    try {
      const r = await fetch('/v1/workspace/files', {headers: apiHeaders()});
      const j = await r.json();
      _wsFilesCache = Array.isArray(j.files) ? j.files : [];
      _wsWorkdir = j.workdir || '';
      renderWorkspaceList();
    } catch (_) {
      list.innerHTML = '<div class="ws-empty">Workspace endpoint unavailable.</div>';
    }
  }
  function setWorkspaceOpen(open) {
    shell.classList.toggle('has-workspace', !!open);
    if ($('workspaceBtn')) $('workspaceBtn').classList.toggle('active-tab', !!open);
    if (open) refreshWorkspaceSidebar();
  }
  if ($('workspaceBtn')) {
    $('workspaceBtn').onclick = () => setWorkspaceOpen(!shell.classList.contains('has-workspace'));
  }
  if ($('closeWorkspaceBtn')) $('closeWorkspaceBtn').onclick = () => setWorkspaceOpen(false);
  if ($('refreshWorkspaceBtn')) $('refreshWorkspaceBtn').onclick = refreshWorkspaceSidebar;
  if ($('workspaceFilter')) $('workspaceFilter').oninput = renderWorkspaceList;
  if ($('wsCopyBtn')) {
    $('wsCopyBtn').onclick = () => {
      if (!_wsPreviewText) return;
      navigator.clipboard.writeText(_wsPreviewText);
      showToast('Copied ' + _wsActivePath, 'ok');
    };
  }
  if ($('wsAttachBtn')) {
    $('wsAttachBtn').onclick = () => {
      if (!_wsPreviewText || !_wsActivePath) return;
      attachments.push({name: _wsActivePath, isImage: false, content: _wsPreviewText.slice(0, 512 * 1024)});
      renderAttachments();
      showToast('Attached ' + _wsActivePath, 'ok');
    };
  }

  // Load local skills list in Tools modal
  async function refreshSkillsList() {
    const el = $('localSkillsList');
    if (!el) return;
    el.innerHTML = '<div style="font-size:12px;color:var(--muted)">Loading…</div>';
    try {
      const r = await fetch('/v1/skills', {headers: apiHeaders()});
      const j = await r.json();
      const skills = Array.isArray(j.skills) ? j.skills : [];
      if (!skills.length) {
        el.innerHTML = '<div style="font-size:12px;color:var(--muted)">No SKILL.md files loaded. Place SKILL.md in .phollama/skills/ or pass --skills-dir.</div>';
        return;
      }
      el.innerHTML = '';
      skills.forEach(sk => {
        const row = document.createElement('div');
        row.className = 'tool-row';
        const main = document.createElement('div');
        main.className = 'tool-row-main';
        const title = document.createElement('div');
        title.style.cssText = 'display:flex;align-items:center;gap:6px;flex-wrap:wrap';
        title.innerHTML = '<b>' + esc(sk.name || sk.id || 'skill') + '</b><span class="pill-badge">skill</span>';
        const desc = document.createElement('div');
        desc.className = 'tool-meta-line';
        desc.textContent = sk.description || '';
        main.appendChild(title);
        if (sk.description) main.appendChild(desc);
        row.appendChild(main);
        el.appendChild(row);
      });
    } catch (_) {
      el.innerHTML = '<div style="font-size:12px;color:var(--muted)">Skills endpoint unavailable.</div>';
    }
  }
  const chatPane = $('chatPane');
  chatPane.addEventListener('dragover', e => { e.preventDefault(); $('dropOverlay').classList.add('show'); });
  chatPane.addEventListener('dragleave', e => { if (e.target === $('dropOverlay')) $('dropOverlay').classList.remove('show'); });
  chatPane.addEventListener('drop', e => {
    e.preventDefault();
    $('dropOverlay').classList.remove('show');
    handleFiles(e.dataTransfer.files);
  });

  $('keyBtn').onclick = () => {
    const cur = sessionStorage.getItem('phollama_api_key') || '';
    const v = prompt('Enter Phollama API key (stored in sessionStorage only):', cur);
    if (v === null) return;
    if (v.trim()) sessionStorage.setItem('phollama_api_key', v.trim());
    else sessionStorage.removeItem('phollama_api_key');
    refreshModels();
    refreshServerTools();
    refreshUpdateStatus();
  };

  let latestUpdateCmd = 'Phollama update';
  let updateRetryCount = 0;
  let updateRetryTimer = null;
  async function refreshUpdateStatus() {
    try {
      const r = await fetch('/v1/update', {headers: apiHeaders()});
      if (!r.ok) return;
      const d = await r.json();
      const lbl = $('versionLabel');
      if (lbl) {
        lbl.textContent = d.current_version ? ('Phollama ' + d.current_version) : 'Phollama';
      }
      const notice = $('updateNotice');
      const tagEl = $('updateNoticeTag');
      const copyBtn = $('copyUpdateCmdBtn');
      if (d.update_available && d.latest_version && notice && tagEl) {
        const safeUrl = (typeof d.release_url === 'string' &&
                         (d.release_url.startsWith('https://') || d.release_url.startsWith('http://')))
          ? d.release_url
          : 'https://github.com/yuuichieguchi/Phollama/releases';
        notice.href = safeUrl;
        tagEl.textContent = d.latest_version;
        notice.classList.add('show');
        latestUpdateCmd = d.update_command || 'Phollama update';
        if (copyBtn) copyBtn.style.display = '';
      } else {
        if (notice) notice.classList.remove('show');
        if (copyBtn) copyBtn.style.display = 'none';
      }
      if (d.checking && !d.checked && updateRetryCount < 5) {
        updateRetryCount += 1;
        if (updateRetryTimer) clearTimeout(updateRetryTimer);
        updateRetryTimer = setTimeout(refreshUpdateStatus, 1500);
      }
    } catch (_) {}
  }
  $('copyUpdateCmdBtn').onclick = () => {
    navigator.clipboard.writeText(latestUpdateCmd);
    const b = $('copyUpdateCmdBtn');
    b.textContent = 'Copied!';
    setTimeout(() => { b.textContent = 'Copy cmd'; }, 1400);
  };

  function populateConnectModal() {
    const base = window.location.origin;
    const model = modelSelect.value || 'default';
    const key = sessionStorage.getItem('phollama_api_key') || 'phollama';
    const tools = [
      ['Claude Code', 'Run in a new terminal', `ANTHROPIC_BASE_URL="${base}" ANTHROPIC_AUTH_TOKEN="${key}" claude --model ${model}`],
      ['OpenAI Codex CLI', 'Run in a new terminal', `OPENAI_BASE_URL="${base}/v1" OPENAI_API_KEY="${key}" codex --model ${model}`],
      ['OpenCode', 'Run in a new terminal', `OPENAI_BASE_URL="${base}/v1" OPENAI_API_KEY="${key}" opencode`],
      ['Cursor IDE', 'Settings -> Models -> Override OpenAI Base URL', `${base}/v1`],
      ['Cline / Roo Code', 'Extension Settings -> OpenAI Compatible -> Base URL', `${base}/v1`],
      ['Aider', 'Run in a new terminal', `OPENAI_API_BASE="${base}/v1" OPENAI_API_KEY="${key}" aider --model openai/${model}`],
      ['OpenClaw', 'Run in a new terminal', `OPENAI_BASE_URL="${base}/v1" OPENAI_API_KEY="${key}" openclaw --model ${model}`],
      ['Ollama Clients', 'Run in a new terminal', `export OLLAMA_HOST="${base}"`]
    ];
    const list = $('connectList');
    list.innerHTML = '';
    tools.forEach(([name, where, cmd]) => {
      const item = document.createElement('div');
      item.className = 'tool-item';
      const head = document.createElement('div');
      head.className = 'tool-head';
      head.innerHTML = `<div style="display:flex;align-items:center;gap:8px"><b>${esc(name)}</b><span class="tool-where">${esc(where)}</span></div>`;
      const btn = document.createElement('button');
      btn.className = 'sm';
      btn.textContent = 'Copy';
      btn.onclick = () => {
        navigator.clipboard.writeText(cmd);
        btn.textContent = 'Copied!';
        setTimeout(() => { btn.textContent = 'Copy'; }, 1400);
      };
      head.appendChild(btn);
      const pre = document.createElement('pre');
      pre.textContent = cmd;
      item.appendChild(head);
      item.appendChild(pre);
      list.appendChild(item);
    });
  }

  async function pullModelFromUi(spec) {
    if (!spec) return;
    const box = $('pullStatusBox');
    box.style.display = '';
    $('pullStatusLabel').textContent = 'Pulling ' + spec + '…';
    $('pullStatusPct').textContent = '0%';
    $('pullProgFill').style.width = '2%';
    try {
      const res = await fetch('/v1/models/pull', {
        method: 'POST', headers: apiHeaders(), body: JSON.stringify({name: spec, stream: true})
      });
      if (!res.ok) throw new Error('HTTP ' + res.status + ' ' + await res.text());
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const {value, done} = await reader.read();
        if (done) break;
        buf += dec.decode(value, {stream: true});
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const l of lines) {
          if (!l.trim()) continue;
          let j = null;
          try { j = JSON.parse(l); } catch (_) { continue; }
          if (j.error) throw new Error(j.error);
          if (j.total > 0) {
            const pct = Math.min(100, Math.round((j.completed / j.total) * 100));
            $('pullStatusPct').textContent = pct + '%';
            $('pullProgFill').style.width = pct + '%';
          }
          if (j.status) $('pullStatusLabel').textContent = spec + ' — ' + j.status;
        }
      }
      $('pullStatusLabel').textContent = 'Pulled ' + spec + ' (ready!)';
      $('pullStatusPct').textContent = '100%';
      $('pullProgFill').style.width = '100%';
      await refreshModels();
    } catch (e) {
      $('pullStatusLabel').textContent = 'Pull failed: ' + e.message;
    }
  }

  let wizState = { step: 1, status: null, selectedDir: '', selectedModel: '' };

  function fmtBytes(b) {
    const n = Number(b || 0);
    if (n >= 1024**3) return (n / (1024**3)).toFixed(1) + ' GiB';
    if (n >= 1024**2) return (n / (1024**2)).toFixed(1) + ' MiB';
    if (n >= 1024) return (n / 1024).toFixed(1) + ' KiB';
    return n + ' B';
  }

  function renderWizardStep() {
    const step = wizState.step;
    for (let i = 1; i <= 4; i++) {
      const pane = $('wizPane' + i);
      if (pane) pane.style.display = (i === step) ? '' : 'none';
      const pill = document.querySelector('#wizStepBar .wiz-step[data-step="' + i + '"]');
      if (pill) {
        pill.className = 'wiz-step' + (i === step ? ' active' : (i < step ? ' done' : ''));
      }
    }
    $('wizBackBtn').style.visibility = (step > 1) ? 'visible' : 'hidden';
    const hasModels = (wizState.status && Number(wizState.status.model_count || 0) > 0) || !!wizState.selectedModel;
    $('wizSkipBtn').style.display = (step === 3) ? '' : 'none';
    if (step === 2) $('wizNextBtn').textContent = 'Save Storage & Next';
    else if (step === 4) $('wizNextBtn').textContent = 'Start Chatting';
    else $('wizNextBtn').textContent = 'Next';
    if (step === 3 && !hasModels) {
      $('wizSkipBtn').textContent = 'Skip for Now';
    } else if (step === 3) {
      $('wizSkipBtn').textContent = 'Keep Existing';
    }
    if (step === 4) {
      const st = wizState.status || {};
      const m = wizState.selectedModel || st.default_model || '(none selected yet)';
      $('wizFinishSummary').innerHTML =
        `<div><b>Models directory:</b> <code>${esc(st.models_dir || wizState.selectedDir || '')}</code></div>` +
        `<div><b>Active model:</b> <code>${esc(m)}</code></div>` +
        `<div><b>Local models detected:</b> ${Number(st.model_count || 0)}</div>`;
    }
  }

  async function refreshWizardStatus() {
    const r = await fetch('/v1/setup/status', {headers: apiHeaders()});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const st = await r.json();
    wizState.status = st;
    if (!wizState.selectedDir) wizState.selectedDir = st.models_dir || '';
    if (!wizState.selectedModel && st.default_model) wizState.selectedModel = st.default_model;

    const hw = st.hardware || {};
    const accel = hw.has_metal ? 'Apple Metal' : (hw.has_cuda ? 'NVIDIA CUDA' : (hw.has_hip ? 'AMD ROCm/HIP' : (hw.has_sycl ? 'Intel SYCL' : (hw.has_vulkan ? 'Vulkan' : 'CPU'))));
    $('wizHwGrid').innerHTML =
      `<div class="hw-card"><div class="k">System</div><div class="v">${esc((hw.os || 'Local') + ' / ' + (hw.arch || ''))}</div></div>` +
      `<div class="hw-card"><div class="k">Memory</div><div class="v">${fmtBytes(hw.total_ram_bytes)}</div></div>` +
      `<div class="hw-card"><div class="k">Accelerator</div><div class="v">${esc(accel)}</div></div>` +
      `<div class="hw-card"><div class="k">Free Disk</div><div class="v">${fmtBytes(hw.free_disk_bytes)}</div></div>`;
    $('wizHwNote').textContent = (hw.cpu_brand || 'CPU') + ' (' + (hw.cpu_cores || 1) + ' cores) · GPU: ' + (hw.gpu_name || accel) +
      (hw.gpu_vram_bytes > 0 ? ' (' + fmtBytes(hw.gpu_vram_bytes) + ' VRAM)' : (hw.is_unified_memory ? ' (Unified Memory)' : ''));

    const vg = $('wizVolGrid');
    vg.innerHTML = '';
    const vols = st.volumes || [];
    vols.forEach(v => {
      const btn = document.createElement('button');
      btn.type = 'button';
      const active = (wizState.selectedDir && wizState.selectedDir === v.suggested_models_dir);
      btn.className = 'vol-card' + (active ? ' selected' : '');
      btn.innerHTML =
        `<div class="vol-head"><span>${esc(v.name)}</span><span class="tool-where">${v.is_external ? 'External' : 'Internal'}</span></div>` +
        `<div class="vol-meta">${fmtBytes(v.free_bytes)} free of ${fmtBytes(v.total_bytes)}<br><code>${esc(v.suggested_models_dir)}</code></div>`;
      btn.onclick = () => {
        wizState.selectedDir = v.suggested_models_dir;
        $('wizModelsDirInput').value = wizState.selectedDir;
        vg.querySelectorAll('.vol-card').forEach(el => el.classList.remove('selected'));
        btn.classList.add('selected');
      };
      vg.appendChild(btn);
    });
    $('wizModelsDirInput').value = wizState.selectedDir || st.models_dir || '';
    const hasNativePicker = !!(window.phollamaDesktop && typeof window.phollamaDesktop.pickFolder === 'function');
    $('wizPickFolderBtn').style.display = hasNativePicker ? '' : 'none';
    $('wizMoveExistingChk').disabled = !((st.local_models || []).length > 0);

    const rl = $('wizRecList');
    rl.innerHTML = '';
    (st.recommendations || []).forEach(rec => {
      const item = document.createElement('div');
      item.className = 'tool-item';
      const head = document.createElement('div');
      head.className = 'tool-head';
      head.innerHTML = `<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
        <b>${esc(rec.alias)}</b>
        <span class="tool-where fit-${esc(rec.fit)}">${esc(rec.fit)}</span>
        <span class="tool-where">${Number(rec.disk_gib || 0).toFixed(1)} GiB</span>
      </div>`;
      const b = document.createElement('button');
      b.className = 'sm primary';
      b.textContent = 'Download';
      b.onclick = () => downloadModelInWizard(rec.alias);
      head.appendChild(b);
      item.appendChild(head);
      if (rec.description) {
        const d = document.createElement('div');
        d.style.cssText = 'font-size:11.5px;color:var(--muted);margin-top:4px';
        d.textContent = rec.description;
        item.appendChild(d);
      }
      rl.appendChild(item);
    });
    return st;
  }

  async function moveModelsStream(payload, boxId, labelId, pctId, fillId) {
    const box = $(boxId);
    box.style.display = '';
    $(labelId).textContent = 'Preparing move…';
    $(pctId).textContent = '0%';
    $(fillId).style.width = '2%';
    const res = await fetch('/v1/models/move', {
      method: 'POST', headers: apiHeaders(), body: JSON.stringify(Object.assign({}, payload, {stream: true}))
    });
    if (!res.ok) throw new Error('HTTP ' + res.status + ' ' + await res.text());
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const l of lines) {
        if (!l.trim()) continue;
        let j = null;
        try { j = JSON.parse(l); } catch (_) { continue; }
        if (j.error) throw new Error(j.error);
        if (j.total > 0) {
          const pct = Math.min(100, Math.round((j.completed / j.total) * 100));
          $(pctId).textContent = pct + '%';
          $(fillId).style.width = pct + '%';
        }
        if (j.status) $(labelId).textContent = (j.model ? j.model + ': ' : '') + j.status;
      }
    }
    $(labelId).textContent = 'Move complete';
    $(pctId).textContent = '100%';
    $(fillId).style.width = '100%';
  }

  async function downloadModelInWizard(spec) {
    if (!spec) return;
    const box = $('wizPullStatusBox');
    box.style.display = '';
    $('wizPullLabel').textContent = 'Downloading ' + spec + '…';
    $('wizPullPct').textContent = '0%';
    $('wizPullFill').style.width = '2%';
    try {
      const res = await fetch('/v1/models/pull', {
        method: 'POST', headers: apiHeaders(), body: JSON.stringify({name: spec, stream: true})
      });
      if (!res.ok) throw new Error('HTTP ' + res.status + ' ' + await res.text());
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      let pulledId = '';
      while (true) {
        const {value, done} = await reader.read();
        if (done) break;
        buf += dec.decode(value, {stream: true});
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const l of lines) {
          if (!l.trim()) continue;
          let j = null;
          try { j = JSON.parse(l); } catch (_) { continue; }
          if (j.error) throw new Error(j.error);
          if (j.model) pulledId = j.model;
          if (j.total > 0) {
            const pct = Math.min(100, Math.round((j.completed / j.total) * 100));
            $('wizPullPct').textContent = pct + '%';
            $('wizPullFill').style.width = pct + '%';
          }
          if (j.status) $('wizPullLabel').textContent = spec + ' (' + j.status + ')';
        }
      }
      $('wizPullLabel').textContent = 'Ready: ' + (pulledId || spec);
      $('wizPullPct').textContent = '100%';
      $('wizPullFill').style.width = '100%';
      if (pulledId) wizState.selectedModel = pulledId;
      await refreshModels();
      await refreshWizardStatus();
    } catch (e) {
      $('wizPullLabel').textContent = 'Download failed: ' + e.message;
    }
  }

  async function openSetupWizard(startStep) {
    wizState.step = startStep || 1;
    $('setupWizardModal').classList.add('open');
    $('wizStorageMsg').textContent = '';
    try {
      await refreshWizardStatus();
    } catch (e) {
      $('wizHwNote').textContent = 'Failed to load setup status: ' + e.message;
    }
    renderWizardStep();
  }
  window.phollamaOpenWizard = () => openSetupWizard(1);

  $('closeWizardBtn').onclick = () => $('setupWizardModal').classList.remove('open');
  $('setupBtn').onclick = () => openSetupWizard(1);
  $('changeDiskBtn').onclick = () => { $('modelsModal').classList.remove('open'); openSetupWizard(2); };
  $('wizBackBtn').onclick = () => { if (wizState.step > 1) { wizState.step--; renderWizardStep(); } };
  $('wizSkipBtn').onclick = () => { if (wizState.step === 3) { wizState.step = 4; renderWizardStep(); } };
  $('wizPullBtn').onclick = () => downloadModelInWizard($('wizPullInput').value.trim());
  $('wizPickFolderBtn').onclick = async () => {
    if (!window.phollamaDesktop || !window.phollamaDesktop.pickFolder) return;
    const p = await window.phollamaDesktop.pickFolder(wizState.selectedDir || '');
    if (p) {
      wizState.selectedDir = p;
      $('wizModelsDirInput').value = p;
    }
  };
  $('wizNextBtn').onclick = async () => {
    if (wizState.step === 2) {
      const targetDir = $('wizModelsDirInput').value.trim();
      if (!targetDir) { $('wizStorageMsg').textContent = 'Please select or enter a models directory.'; return; }
      $('wizStorageMsg').textContent = 'Saving storage path…';
      try {
        const curDir = (wizState.status && wizState.status.models_dir) || '';
        const wantMove = $('wizMoveExistingChk').checked && curDir && targetDir !== curDir;
        if (wantMove) {
          await moveModelsStream({src_dir: curDir, dst_dir: targetDir, all: true, set_default: true},
            'wizMoveStatusBox', 'wizMoveLabel', 'wizMovePct', 'wizMoveFill');
        }
        const r = await fetch('/v1/storage/config', {
          method: 'POST', headers: apiHeaders(), body: JSON.stringify({models_dir: targetDir})
        });
        if (!r.ok) throw new Error('HTTP ' + r.status + ' ' + await r.text());
        wizState.selectedDir = targetDir;
        await refreshModels();
        await refreshWizardStatus();
        $('wizStorageMsg').textContent = 'Saved: ' + targetDir;
        wizState.step = 3;
        renderWizardStep();
      } catch (e) {
        $('wizStorageMsg').textContent = 'Error: ' + e.message;
      }
      return;
    }
    if (wizState.step === 4) {
      try {
        await fetch('/v1/storage/config', {
          method: 'POST', headers: apiHeaders(),
          body: JSON.stringify({setup_completed: true, default_model: wizState.selectedModel || ''})
        });
        if (wizState.selectedModel) {
          await fetch('/v1/models/select', {
            method: 'POST', headers: apiHeaders(),
            body: JSON.stringify({model: wizState.selectedModel})
          }).catch(() => {});
        }
      } catch (_) {}
      $('setupWizardModal').classList.remove('open');
      await refreshModels();
      const inp = $('promptInput');
      if (inp) inp.focus();
      return;
    }
    wizState.step++;
    renderWizardStep();
  };

  async function openModelsModal() {
    $('modelsModal').classList.add('open');
    const list = $('catalogList');
    const localEl = $('localModelsList');
    list.innerHTML = '<div style="color:var(--muted)">Loading catalog…</div>';
    if (localEl) localEl.innerHTML = '';
    try {
      const sr = await fetch('/v1/setup/status', {headers: apiHeaders()});
      if (sr.ok) {
        const st = await sr.json();
        $('modelsDirDisplay').textContent = st.models_dir || '';
        const lmodels = st.local_models || [];
        if (localEl) {
          if (!lmodels.length) {
            localEl.innerHTML = '<div style="font-size:12px;color:var(--muted)">No local models in this directory yet.</div>';
          } else {
            lmodels.forEach(lm => {
              const row = document.createElement('div');
              row.style.cssText = 'display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:12px';
              row.innerHTML = `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap"><b>${esc(lm.name)}</b> <span class="tool-where">${fmtBytes(lm.size_bytes)}</span></span>`;
              const mv = document.createElement('button');
              mv.className = 'sm';
              mv.textContent = 'Move';
              mv.onclick = async () => {
                let dst = '';
                if (window.phollamaDesktop && window.phollamaDesktop.pickFolder) {
                  dst = await window.phollamaDesktop.pickFolder(st.models_dir || '');
                } else {
                  dst = window.prompt('Move ' + lm.name + ' to directory:', st.models_dir || '') || '';
                }
                if (!dst) return;
                try {
                  await moveModelsStream({src_dir: st.models_dir, dst_dir: dst, model: lm.path},
                    'pullStatusBox', 'pullStatusLabel', 'pullStatusPct', 'pullProgFill');
                  await refreshModels();
                  openModelsModal();
                } catch (err) {
                  $('pullStatusBox').style.display = '';
                  $('pullStatusLabel').textContent = 'Move failed: ' + err.message;
                }
              };
              row.appendChild(mv);
              localEl.appendChild(row);
            });
          }
        }
      }
      const r = await fetch('/v1/catalog', {headers: apiHeaders()});
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const j = await r.json();
      const hw = j.hardware || {};
      const ramGib = ((hw.total_ram_bytes || 0) / (1024**3)).toFixed(1);
      $('hwSummary').textContent = `${hw.cpu_brand || hw.os || 'Local'} · ${ramGib} GiB RAM · ${hw.gpu_name || 'CPU'}`;
      list.innerHTML = '';
      (j.recommendations || []).forEach(rec => {
        const item = document.createElement('div');
        item.className = 'tool-item';
        const head = document.createElement('div');
        head.className = 'tool-head';
        head.innerHTML = `<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <b>${esc(rec.alias)}</b>
          <span class="tool-where fit-${esc(rec.fit)}">${esc(rec.fit)}</span>
          <span class="tool-where">${esc(rec.category || '')} · ${Number(rec.disk_gib || 0).toFixed(1)} GiB</span>
        </div>`;
        const pullB = document.createElement('button');
        pullB.className = 'sm primary';
        pullB.textContent = 'Pull';
        pullB.onclick = () => pullModelFromUi(rec.alias);
        head.appendChild(pullB);
        item.appendChild(head);
        if (rec.description) {
          const desc = document.createElement('div');
          desc.style.cssText = 'font-size:12px;color:var(--muted);margin-top:6px';
          desc.textContent = rec.description;
          item.appendChild(desc);
        }
        list.appendChild(item);
      });
    } catch (e) {
      list.innerHTML = '<div style="color:var(--danger)">Failed to load catalog: ' + esc(e.message) + '</div>';
    }
  }

  async function refreshServerTools() {
    try {
      const r = await fetch('/v1/tools', {headers: apiHeaders()});
      if (!r.ok) return;
      serverToolsData = await r.json();
      renderToolsModalLists();
      updateToolsHud();
    } catch (_) {}
  }

  function makeToolRow(opts) {
    const row = document.createElement('div');
    row.className = 'tool-row';
    const main = document.createElement('div');
    main.className = 'tool-row-main';
    const title = document.createElement('div');
    title.style.cssText = 'display:flex;align-items:center;gap:6px;flex-wrap:wrap';
    title.innerHTML = `<b>${esc(opts.name)}</b><span class="pill-badge">${esc(opts.category || '')}</span>`;
    if (opts.badge) title.innerHTML += `<span class="pill-badge">${esc(opts.badge)}</span>`;
    const desc = document.createElement('div');
    desc.className = 'tool-meta-line';
    desc.textContent = opts.disabledReason ? (opts.description + ' [' + opts.disabledReason + ']') : (opts.description || '');
    main.appendChild(title);
    main.appendChild(desc);

    const ctrl = document.createElement('div');
    ctrl.className = 'tool-row-ctrl';
    const sel = document.createElement('select');
    sel.style.cssText = 'font-size:11.5px;padding:3px 6px';
    sel.innerHTML = '<option value="auto">Auto</option><option value="ask">Ask</option>';
    sel.value = opts.policy;
    sel.disabled = !!opts.disabled;
    sel.onchange = () => opts.onPolicy(sel.value);

    const chk = document.createElement('input');
    chk.type = 'checkbox';
    chk.checked = !!opts.enabled && !opts.disabled;
    chk.disabled = !!opts.disabled;
    chk.onchange = () => opts.onToggle(chk.checked);

    ctrl.appendChild(sel);
    ctrl.appendChild(chk);
    if (opts.extraBtn) ctrl.appendChild(opts.extraBtn);
)HTML";
    s += R"HTML(    row.appendChild(main);
    row.appendChild(ctrl);
    return row;
  }

  function renderToolsModalLists() {
    const caps = serverToolsData.capabilities || {};
    const banner = $('serverToolsCapBanner');
    if (banner) {
      banner.textContent = 'Web: ' + (caps.web_tools ? 'on' : 'off') +
        ' · Local: ' + (caps.local_tools ? (caps.tools_workdir || 'on') + (caps.shell_tool ? ' (shell on)' : ' (shell off)') : 'off (--enable-local-tools)') +
        ' · MCP: ' + (caps.mcp ? (caps.mcp_stdio ? 'http+stdio' : 'http') : 'off');
    }
)HTML";
    s += R"HTML(    const stdioHint = $('mcpStdioHint');
    if (stdioHint) {
      stdioHint.textContent = caps.mcp_stdio
        ? 'stdio MCP is enabled on this server.'
        : 'stdio MCP is currently disabled on server; restart with --enable-mcp-stdio to enable local commands.';
    }

    const bList = $('browserToolsList');
    if (bList) {
      bList.innerHTML = '';
      BROWSER_TOOLS.forEach(t => {
        const pref = getToolPref(t.name, t.default_enabled, 'auto');
        bList.appendChild(makeToolRow({
          name: t.name, category: 'browser', description: t.description,
          enabled: pref.enabled, policy: pref.policy, disabled: false,
          onToggle: v => setToolPref(t.name, {enabled: v}),
          onPolicy: v => setToolPref(t.name, {policy: v})
        }));
      });
    }

    const sList = $('serverToolsList');
    if (sList) {
      sList.innerHTML = '';
      (serverToolsData.tools || []).filter(t => t.source === 'builtin').forEach(t => {
        const defEnabled = true;
        const defPolicy = t.requires_approval ? toolPrefs.defaultApproval : 'auto';
        const pref = getToolPref(t.name, defEnabled, defPolicy);
        sList.appendChild(makeToolRow({
          name: t.name, category: t.category, description: t.description,
          enabled: pref.enabled, policy: pref.policy, disabled: !t.enabled,
          disabledReason: t.enabled ? '' : t.disabled_reason,
          onToggle: v => setToolPref(t.name, {enabled: v}),
          onPolicy: v => setToolPref(t.name, {policy: v})
        }));
      });
    }

    const mList = $('mcpServerList');
    if (mList) {
      mList.innerHTML = '';
      const srvs = serverToolsData.mcp_servers || [];
      if (!srvs.length) {
        mList.innerHTML = '<div style="color:var(--muted);font-size:12.5px">No MCP servers connected yet.</div>';
      } else {
        srvs.forEach(srv => {
          const card = document.createElement('div');
          card.className = 'tool-item';
          const head = document.createElement('div');
          head.className = 'tool-head';
          const targetDesc = srv.transport === 'http' ? (srv.config && srv.config.url || '') : (srv.config && srv.config.command || '');
          head.innerHTML = `<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <b>${esc(srv.name || srv.id)}</b>
            <span class="pill-badge">${esc(srv.transport)}</span>
            <span class="pill-badge">${esc(srv.status)} · ${esc(String(srv.tool_count || 0))} tools</span>
          </div>`;
          const btns = document.createElement('div');
          btns.style.cssText = 'display:flex;gap:6px';
          const refB = document.createElement('button');
          refB.className = 'sm';
          refB.textContent = 'Refresh';
          refB.onclick = async () => {
            refB.disabled = true;
            await fetch('/v1/mcp/servers/' + encodeURIComponent(srv.id) + '/refresh', {method: 'POST', headers: apiHeaders()});
            await refreshServerTools();
          };
          const delB = document.createElement('button');
          delB.className = 'sm danger';
          delB.textContent = 'Remove';
          delB.onclick = async () => {
            await fetch('/v1/mcp/servers/' + encodeURIComponent(srv.id), {method: 'DELETE', headers: apiHeaders()});
            await refreshServerTools();
          };
          btns.appendChild(refB);
          btns.appendChild(delB);
          head.appendChild(btns);
          card.appendChild(head);
          if (targetDesc) {
            const sub = document.createElement('div');
            sub.className = 'tool-meta-line';
            sub.textContent = targetDesc;
            card.appendChild(sub);
          }
          const toolsBox = document.createElement('div');
          toolsBox.style.marginTop = '8px';
          (srv.tools || []).forEach(mt => {
            const pref = getToolPref(mt.exposed_name, true, toolPrefs.defaultApproval);
            toolsBox.appendChild(makeToolRow({
              name: mt.exposed_name, category: 'mcp', badge: mt.original_name,
              description: mt.description || '',
              enabled: pref.enabled, policy: pref.policy, disabled: false,
              onToggle: v => setToolPref(mt.exposed_name, {enabled: v}),
              onPolicy: v => setToolPref(mt.exposed_name, {policy: v})
            }));
          });
          card.appendChild(toolsBox);
          mList.appendChild(card);
        });
      }
    }

    const defApp = $('defaultApprovalSelect');
    if (defApp) defApp.value = toolPrefs.defaultApproval || 'ask';
  }

  function openToolsModal() {
    renderToolsModalLists();
    $('toolsModal').classList.add('open');
    refreshServerTools();
    refreshSkillsList();
  }

  $('toolsBtn').onclick = openToolsModal;
  $('closeToolsBtn').onclick = () => $('toolsModal').classList.remove('open');
  $('toolsModal').onclick = e => { if (e.target === $('toolsModal')) $('toolsModal').classList.remove('open'); };
  $('refreshToolsBtn').onclick = refreshServerTools;
  $('defaultApprovalSelect').onchange = e => { toolPrefs.defaultApproval = e.target.value === 'auto' ? 'auto' : 'ask'; saveToolState(); renderToolsModalLists(); };
  $('clearSessionApprovalsBtn').onclick = () => { sessionApprovals = {}; showToast('Cleared per-chat tool approvals.', 'ok'); };
  $('resetToolsCfgBtn').onclick = () => {
    toolPrefs = {enabled: true, toolChoice: 'auto', maxSteps: 8, defaultApproval: 'ask', perTool: {}};
    saveToolState();
    renderToolsModalLists();
    updateToolsHud();
  };

  $('presetSafeToolsBtn').onclick = () => {
    toolPrefs.enabled = true;
    BROWSER_TOOLS.forEach(t => { toolPrefs.perTool[t.name] = {enabled: true, policy: 'auto'}; });
    (serverToolsData.tools || []).forEach(t => {
      const isWeb = t.category === 'web' && t.enabled;
      toolPrefs.perTool[t.name] = {enabled: isWeb, policy: t.requires_approval ? 'ask' : 'auto'};
    });
    saveToolState();
    renderToolsModalLists();
    updateToolsHud();
  };
  $('presetAllToolsBtn').onclick = () => {
    toolPrefs.enabled = true;
    BROWSER_TOOLS.forEach(t => { toolPrefs.perTool[t.name] = {enabled: true, policy: 'auto'}; });
    (serverToolsData.tools || []).forEach(t => {
      if (t.enabled) toolPrefs.perTool[t.name] = {enabled: true, policy: t.requires_approval ? toolPrefs.defaultApproval : 'auto'};
    });
    saveToolState();
    renderToolsModalLists();
    updateToolsHud();
  };
  $('presetDisableToolsBtn').onclick = () => {
    disableAllKnownToolPrefs();
    toolPrefs.enabled = false;
    saveToolState();
    renderToolsModalLists();
    updateToolsHud();
  };

  document.querySelectorAll('#toolsTabBar .tab-btn').forEach(b => {
    b.onclick = () => {
      const target = b.dataset.tab;
      document.querySelectorAll('#toolsTabBar .tab-btn').forEach(x => x.classList.toggle('active-tab', x === b));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === 'tabPanel-' + target));
    };
  });
  $('mcpTransportSelect').onchange = e => {
    const isStdio = e.target.value === 'stdio';
    $('mcpHttpFields').style.display = isStdio ? 'none' : 'grid';
    $('mcpStdioFields').style.display = isStdio ? 'grid' : 'none';
  };
  $('mcpConnectBtn').onclick = async () => {
    const st = $('mcpAddStatus');
    const tr = $('mcpTransportSelect').value;
    const payload = {name: ($('mcpNameInput').value || '').trim(), transport: tr};
    try {
      if (tr === 'http') {
        payload.url = ($('mcpUrlInput').value || '').trim();
        const hdrRaw = ($('mcpHeadersInput').value || '').trim();
        if (hdrRaw) payload.headers = JSON.parse(hdrRaw);
      } else {
        payload.command = ($('mcpCommandInput').value || '').trim();
        const argsRaw = ($('mcpArgsInput').value || '').trim();
        if (argsRaw) payload.args = argsRaw.startsWith('[') ? JSON.parse(argsRaw) : argsRaw.split(/\s+/);
        const envRaw = ($('mcpEnvInput').value || '').trim();
        if (envRaw) payload.env = JSON.parse(envRaw);
      }
      st.style.color = 'var(--muted)';
      st.textContent = 'Connecting…';
      const r = await fetch('/v1/mcp/servers', {method: 'POST', headers: apiHeaders(), body: JSON.stringify(payload)});
      const j = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error((j.error && j.error.message) ? j.error.message : ('HTTP ' + r.status));
      st.style.color = 'var(--ok)';
      st.textContent = 'Connected (' + (j.server && j.server.tool_count || 0) + ' tools)';
      if (!toolPrefs.enabled) {
        disableAllKnownToolPrefs();
        toolPrefs.enabled = true;
      }
      saveToolState();
      await refreshServerTools();
    } catch (e) {
      st.style.color = 'var(--danger)';
      st.textContent = 'Error: ' + e.message;
    }
  };

  $('connectBtn').onclick = () => { populateConnectModal(); $('connectModal').classList.add('open'); };
  $('closeConnectBtn').onclick = () => $('connectModal').classList.remove('open');
  $('connectModal').onclick = e => { if (e.target === $('connectModal')) $('connectModal').classList.remove('open'); };
  $('modelsBtn').onclick = openModelsModal;
  $('closeModelsBtn').onclick = () => $('modelsModal').classList.remove('open');
  $('modelsModal').onclick = e => { if (e.target === $('modelsModal')) $('modelsModal').classList.remove('open'); };
  $('customPullBtn').onclick = () => pullModelFromUi($('customPullInput').value.trim());
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      $('connectModal').classList.remove('open');
      $('modelsModal').classList.remove('open');
      $('toolsModal').classList.remove('open');
      $('fusionModal').classList.remove('open');
    }
  });

  async function refreshModels() {
    try {
      const hr = await fetch('/health');
      if (hr.ok) {
        const hj = await hr.json();
        if (hj.auth_required) $('keyBtn').style.display = '';
      }
      const r = await fetch('/v1/models', {headers: apiHeaders()});
      if (!r.ok) {
        if (r.status === 401) $('keyBtn').style.display = '';
        setStatus('offline', r.status === 401 ? 'Auth Required' : 'Offline');
        return;
      }
      const j = await r.json();
      const prevMain = modelSelect.value;
      const prevA = $('arenaModelA').value;
      const prevB = $('arenaModelB').value;
      modelCtxMap = {};
      modelSamplingMap = {};
      modelMetaMap = {};
      (j.data || []).forEach(m => {
        if (m && m.id) {
          modelCtxMap[m.id] = Number(m.context_window || m.context_length || m.max_context_length || 0);
          modelSamplingMap[m.id] = m.default_sampling || null;
          modelMetaMap[m.id] = m;
        }
      });
      loadedModels = (j.data || []).map(m => m.id);
      if (loadedModels.length) {
        const opts = loadedModels.map(id => `<option value="${esc(id)}">${esc(id)}</option>`).join('');
        modelSelect.innerHTML = opts;
        $('arenaModelA').innerHTML = opts;
        $('arenaModelB').innerHTML = opts;
        if (loadedModels.includes(prevMain)) modelSelect.value = prevMain;
        if (loadedModels.includes(prevA)) $('arenaModelA').value = prevA;
        if (loadedModels.includes(prevB)) $('arenaModelB').value = prevB;
        else if (loadedModels.length > 1) $('arenaModelB').selectedIndex = 1;
      } else {
        modelSelect.innerHTML = '<option value="">No models loaded</option>';
      }
      updateFusionBar();
      updateCtxHint();
      syncModelSamplingDefaults();
      setStatus('online', 'Online');
    } catch (_) {
      setStatus('offline', 'Offline');
    }
  }

  function setStatus(state, label) {
    statusBadge.textContent = label;
    statusBadge.classList.remove('online', 'offline');
    if (state === 'online') statusBadge.classList.add('online');
    if (state === 'offline') statusBadge.classList.add('offline');
  }

  let wasOffline = false;
  async function pollTelemetry() {
    try {
      const r = await fetch('/v1/telemetry', {headers: apiHeaders()});
      if (r.status === 401) {
        $('keyBtn').style.display = '';
        setStatus('offline', 'Auth Required');
)HTML";
    s += R"HTML(        return;
      }
      if (!r.ok) {
        setStatus('offline', 'Offline');
        wasOffline = true;
        return;
      }
      if (wasOffline) { wasOffline = false; refreshModels(); refreshServerTools(); refreshUpdateStatus(); }
      setStatus('online', 'Online');
      const t = await r.json();
      const eng = t.engine || {};
      const sys = t.system || {};
      if (aborters.length > 0) {
        const ld = t.loading || {};
        const slots = Array.isArray(eng.slots) ? eng.slots : [];
        const pf = slots.find(s => s && s.phase === 'prefill' && Number(s.prompt_tokens || 0) > 0);
        const dc = slots.find(s => s && s.phase === 'decode');
        if (ld.active) {
          const pct = Math.max(0, Math.min(99, Math.round(Number(ld.progress || 0) * 100)));
          const st = ld.stage ? (' (' + ld.stage + ')') : '';
          liveWaitStatus = {label: 'Loading ' + (ld.model || 'model') + '… ' + pct + '%' + st, pct: pct > 0 ? pct : null};
        } else if (pf) {
          const done = Number(pf.prefill_done_tokens || 0);
          const tot = Number(pf.prompt_tokens || 0);
          const pct = tot > 0 ? Math.max(0, Math.min(99, Math.round((done / tot) * 100))) : 0;
          liveWaitStatus = {label: 'Reading prompt… ' + done + ' / ' + tot + ' tok (' + pct + '%)', pct: (done > 0 && pct > 0) ? pct : null};
        } else if (dc) {
          const gen = Number(dc.generated_tokens || 0);
          const dtps = Number(dc.current_tok_per_sec || 0);
          const extra = gen > 0
            ? (' ' + gen + ' tok' + (dtps > 0 ? (' · ' + dtps.toFixed(dtps < 1 ? 2 : 1) + ' tok/s') : ''))
            : '';
          liveWaitStatus = {label: 'Generating…' + extra, pct: null};
        } else {
          liveWaitStatus = null;
        }
        const th = activeThread();
        const last = th && th.messages && th.messages[th.messages.length - 1];
        if (last && last.role === 'assistant' && !last.content && !last.reasoning && (!last.tool_calls || !last.tool_calls.length)) {
          renderMessages(true);
        }
      }
      telemetryCtx = Number(eng.n_ctx_per_slot || 0);
      updateCtxHint();
      const tps = Number(eng.last_decode_tps || 0);
      const prefillTps = Number(eng.last_prefill_tps || 0);
      const drafted = Number(eng.total_drafted_tokens || 0);
      const accepted = Number(eng.total_accepted_draft_tokens || 0);
      const spec = drafted > 0 ? (accepted / drafted) * 100.0 : 0;
      const memBytes = Number(sys.phys_footprint_bytes || sys.rss_bytes || 0);
      const memMib = memBytes / (1024 * 1024);
      const memStr = memMib >= 1024 ? (memMib / 1024).toFixed(2) + ' GiB' : Math.round(memMib) + ' MiB';
      const kvHits = Number(eng.total_radix_hits || 0) + Number(eng.total_disk_kv_hits || 0);
      $('mTps').textContent = tps.toFixed(1) + ' tok/s';
      $('mPrefill').textContent = prefillTps.toFixed(1) + ' tok/s';
      $('mSpec').textContent = spec.toFixed(1) + '%';
      $('mRss').textContent = memStr;
      $('kvHitsBadge').textContent = kvHits > 0 ? ('KV hits: ' + kvHits) : '';
      const gb = $('gpuBadge');
      if (gb) {
        if (!eng.model_name) {
          gb.textContent = '';
        } else if (eng.is_photon) {
          gb.textContent = 'PHOTON';
          gb.style.color = 'var(--accent)';
        } else if (Number(eng.n_gpu_layers || 0) <= 0) {
          gb.textContent = 'CPU (0 GPU layers)';
          gb.style.color = 'var(--warn)';
        } else {
          const gl = Number(eng.n_gpu_layers);
          gb.textContent = gl >= 999 ? 'GPU' : ('GPU ' + gl + 'L');
          gb.style.color = 'var(--ok)';
        }
      }

      tpsHistory.push(tps);
      if (tpsHistory.length > 40) tpsHistory.shift();
      const maxV = Math.max(10, ...tpsHistory);
      const coords = tpsHistory.map((v, idx) => {
        const x = (idx / Math.max(1, tpsHistory.length - 1)) * 280;
        const y = 46 - (v / maxV) * 38;
        return x.toFixed(1) + ',' + y.toFixed(1);
      });
      const pts = coords.join(' ');
      if (pts) {
        $('sparkLine').setAttribute('points', pts);
        const areaEl = $('sparkArea');
        if (areaEl) areaEl.setAttribute('points', '0,52 ' + pts + ' 280,52');
      }
    } catch (_) {
      setStatus('offline', 'Offline');
      wasOffline = true;
    }
  }

  loadUiPrefs();
  loadToolState();
  initCalcSandbox();
  loadThreads();
  updateToolsHud();
  refreshModels();
  fetch('/v1/setup/status', {headers: apiHeaders()})
    .then(r => r.ok ? r.json() : null)
    .then(st => { if (st && !st.setup_completed && Number(st.model_count || 0) === 0) openSetupWizard(1); })
    .catch(() => {});
  refreshUpdateStatus();
  serverToolsReady = refreshServerTools();
  pollTelemetry();
  setInterval(pollTelemetry, 2000);
})();
</script>
</body>
</html>
)HTML";
    return s;
  }();
  return kHtml;
}

}  // namespace phollama
