#include "server_launcher.hpp"
#include "phollama/computer_use.hpp"
#include "phollama/json.hpp"

#include <windows.h>
#include <shellapi.h>
#include <shobjidl.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>

#if defined(PHOLLAMA_HAS_WEBVIEW2)
#include <wrl.h>
#include "WebView2.h"
using Microsoft::WRL::Callback;
using Microsoft::WRL::ComPtr;
#endif

namespace {

phollama_desktop::ServerLauncher g_launcher;

std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

std::string wide_to_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

std::string json_escape_win(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    out += "\"";
    return out;
}

std::string extract_json_string_field(const std::string& json, const char* key) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return {};
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return {};
    pos = json.find('"', pos + 1);
    if (pos == std::string::npos) return {};
    ++pos;
    std::string out;
    while (pos < json.size()) {
        char c = json[pos++];
        if (c == '\\' && pos < json.size()) {
            char e = json[pos++];
            if (e == '"' || e == '\\' || e == '/') out += e;
            else if (e == 'n') out += '\n';
            else if (e == 'r') out += '\r';
            else if (e == 't') out += '\t';
            else out += e;
        } else if (c == '"') {
            break;
        } else {
            out += c;
        }
    }
    return out;
}

std::string pick_folder_win32(HWND owner, const std::string& initial_path = {}) {
    std::string result;
    IFileOpenDialog* dlg = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL,
                                   IID_IFileOpenDialog, reinterpret_cast<void**>(&dlg)))) {
        DWORD opts = 0;
        dlg->GetOptions(&opts);
        dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM);
        if (!initial_path.empty()) {
            namespace fs = std::filesystem;
            std::error_code ec;
            fs::path probe(initial_path);
            while (!probe.empty()) {
                if (fs::exists(probe, ec) && fs::is_directory(probe, ec)) {
                    IShellItem* init_item = nullptr;
                    std::wstring wp = utf8_to_wide(probe.string());
                    if (SUCCEEDED(SHCreateItemFromParsingName(wp.c_str(), nullptr, IID_PPV_ARGS(&init_item))) && init_item) {
                        dlg->SetFolder(init_item);
                        init_item->Release();
                    }
                    break;
                }
                fs::path parent = probe.parent_path();
                if (parent == probe) break;
                probe = parent;
            }
        }
        if (SUCCEEDED(dlg->Show(owner))) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(dlg->GetResult(&item))) {
                PWSTR path = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path)) && path) {
                    result = wide_to_utf8(path);
                    CoTaskMemFree(path);
                }
                item->Release();
            }
        }
        dlg->Release();
    }
    return result;
}

#if defined(PHOLLAMA_HAS_WEBVIEW2)
ComPtr<ICoreWebView2Controller> g_controller;
ComPtr<ICoreWebView2> g_webview;
#endif

constexpr int kEmergencyHotkeyId = 0x5048;
constexpr UINT WM_PHOLLAMA_BRIDGE_REPLY = WM_APP + 1;

LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
#if defined(PHOLLAMA_HAS_WEBVIEW2)
        case WM_SIZE:
            if (g_controller) {
                RECT bounds{};
                GetClientRect(hwnd, &bounds);
                g_controller->put_Bounds(bounds);
            }
            break;
        case WM_PHOLLAMA_BRIDGE_REPLY: {
            std::wstring* payload = reinterpret_cast<std::wstring*>(lp);
            if (payload) {
                if (g_webview) {
                    g_webview->PostWebMessageAsString(payload->c_str());
                }
                delete payload;
            }
            return 0;
        }
#endif
        case WM_HOTKEY:
            if (wp == kEmergencyHotkeyId) {
                phollama::computer_use::shared_computer_use_driver().trigger_emergency_stop(
                    "Emergency stop triggered via Ctrl+Alt+Esc");
#if defined(PHOLLAMA_HAS_WEBVIEW2)
                if (g_webview) {
                    g_webview->ExecuteScript(
                        L"if(window.phollamaOnComputerUseHalted)window.phollamaOnComputerUseHalted('Ctrl+Alt+Esc');",
                        nullptr);
                }
#endif
            }
            return 0;
        case WM_DESTROY:
            UnregisterHotKey(hwnd, kEmergencyHotkeyId);
            g_launcher.stop();
            PostQuitMessage(0);
            return 0;
        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

} // namespace

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE, LPSTR cmdLine, int nCmdShow) {
    if (cmdLine && std::strstr(cmdLine, "--smoke-test") != nullptr) {
        return phollama_desktop::ServerLauncher::run_smoke_test();
    }
    if (cmdLine && std::strstr(cmdLine, "--mcp-computer-use") != nullptr) {
        return phollama::computer_use::run_computer_use_mcp_stdio(__argc, __argv);
    }
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);

    std::string err;
    if (!g_launcher.start(err, 25000)) {
        std::wstring werr = utf8_to_wide(err);
        MessageBoxW(nullptr, werr.c_str(), L"Phollama failed to start", MB_ICONERROR | MB_OK);
        CoUninitialize();
        return 1;
    }

    const wchar_t* cls_name = L"PhollamaDesktopWindow";
    WNDCLASSW wc{};
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = hInst;
    wc.lpszClassName = cls_name;
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    wc.hbrBackground = CreateSolidBrush(RGB(18, 18, 20));
    RegisterClassW(&wc);

    HWND hwnd = CreateWindowExW(0, cls_name, L"Phollama", WS_OVERLAPPEDWINDOW,
                                CW_USEDEFAULT, CW_USEDEFAULT, 1280, 820,
                                nullptr, nullptr, hInst, nullptr);
    RegisterHotKey(hwnd, kEmergencyHotkeyId, MOD_CONTROL | MOD_ALT, VK_ESCAPE);
    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

#if defined(PHOLLAMA_HAS_WEBVIEW2)
    std::wstring url_w = utf8_to_wide(g_launcher.base_url());
    CreateCoreWebView2EnvironmentWithOptions(nullptr, nullptr, nullptr,
        Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>(
            [hwnd, url_w](HRESULT result, ICoreWebView2Environment* env) -> HRESULT {
                if (FAILED(result) || !env) {
                    ShellExecuteW(hwnd, L"open", url_w.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                    return result;
                }
                env->CreateCoreWebView2Controller(hwnd,
                    Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>(
                        [hwnd, url_w](HRESULT hr, ICoreWebView2Controller* controller) -> HRESULT {
                            if (FAILED(hr) || !controller) {
                                ShellExecuteW(hwnd, L"open", url_w.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                                return hr;
                            }
                            g_controller = controller;
                            g_controller->get_CoreWebView2(&g_webview);
                            RECT bounds{};
                            GetClientRect(hwnd, &bounds);
                            g_controller->put_Bounds(bounds);
                            if (g_webview) {
                                EventRegistrationToken token{};
                                g_webview->add_WebMessageReceived(
                                    Callback<ICoreWebView2WebMessageReceivedEventHandler>(
                                        [hwnd](ICoreWebView2* sender, ICoreWebView2WebMessageReceivedEventArgs* args) -> HRESULT {
                                            LPWSTR raw = nullptr;
                                            if (FAILED(args->TryGetWebMessageAsString(&raw)) || !raw) {
                                                return S_OK;
                                            }
                                            std::string msg = wide_to_utf8(raw);
                                            CoTaskMemFree(raw);
                                            std::string action = extract_json_string_field(msg, "action");
                                            if (action == "pickFolder") {
                                                std::string id = extract_json_string_field(msg, "id");
                                                std::string init_path = extract_json_string_field(msg, "initialPath");
                                                std::string picked = pick_folder_win32(hwnd, init_path);
                                                std::string reply = std::string("{\"id\":") + json_escape_win(id) +
                                                                    ",\"value\":" + (picked.empty() ? "null" : json_escape_win(picked)) + "}";
                                                std::wstring wreply = utf8_to_wide(reply);
                                                sender->PostWebMessageAsString(wreply.c_str());
                                            } else if (action == "computerUse") {
                                                std::string id;
                                                std::string tname;
                                                std::string args_json = "{}";
                                                try {
                                                    phollama::JsonValue mv = phollama::JsonValue::parse(msg);
                                                    id = mv.at_or_null("id").as_string();
                                                    tname = mv.at_or_null("name").as_string();
                                                    args_json = mv.at_or_null("argsJson").as_string_or("{}");
                                                } catch (...) {
                                                    id = extract_json_string_field(msg, "id");
                                                    tname = extract_json_string_field(msg, "name");
                                                }
                                                std::thread([hwnd, id, tname, args_json]() {
                                                    phollama::JsonValue parsed;
                                                    try {
                                                        parsed = phollama::JsonValue::parse(args_json);
                                                    } catch (...) {
                                                        parsed = phollama::JsonValue(phollama::JsonObject{});
                                                    }
                                                    auto res = phollama::computer_use::shared_computer_use_driver().execute_tool(tname, parsed);
                                                    phollama::JsonObject ro;
                                                    ro["ok"] = res.ok;
                                                    ro["content"] = res.content;
                                                    ro["error"] = res.error;
                                                    ro["duration_ms"] = res.duration_ms;
                                                    if (!res.images.empty()) {
                                                        phollama::JsonArray imgs;
                                                        for (const auto& im : res.images) {
                                                            phollama::JsonObject io;
                                                            io["mime_type"] = im.mime_type;
                                                            io["data"] = im.data_base64;
                                                            io["width"] = static_cast<int64_t>(im.width);
                                                            io["height"] = static_cast<int64_t>(im.height);
                                                            imgs.emplace_back(std::move(io));
                                                        }
                                                        ro["images"] = std::move(imgs);
                                                    }
                                                    phollama::JsonObject wrap;
                                                    wrap["id"] = id;
                                                    wrap["value"] = std::move(ro);
                                                    std::wstring* wreply = new std::wstring(utf8_to_wide(phollama::JsonValue(std::move(wrap)).dump()));
                                                    PostMessageW(hwnd, WM_PHOLLAMA_BRIDGE_REPLY, 0, reinterpret_cast<LPARAM>(wreply));
                                                }).detach();
                                            } else if (action == "emergencyStopComputerUse") {
                                                phollama::computer_use::shared_computer_use_driver().trigger_emergency_stop(
                                                    "Emergency stop triggered from UI");
                                            } else if (action == "openExternal") {
                                                std::string u = extract_json_string_field(msg, "url");
                                                if (u.rfind("https://", 0) == 0 || u.rfind("http://", 0) == 0) {
                                                    std::wstring wu = utf8_to_wide(u);
                                                    ShellExecuteW(hwnd, L"open", wu.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                                                }
                                            } else if (action == "copyText") {
                                                std::string text;
                                                try {
                                                    phollama::JsonValue mv = phollama::JsonValue::parse(msg);
                                                    text = mv.at_or_null("text").as_string();
                                                } catch (...) {
                                                    text = extract_json_string_field(msg, "text");
                                                }
                                                std::wstring wtext = utf8_to_wide(text);
                                                if (OpenClipboard(hwnd)) {
                                                    EmptyClipboard();
                                                    const size_t bytes = (wtext.size() + 1) * sizeof(wchar_t);
                                                    HGLOBAL hmem = GlobalAlloc(GMEM_MOVEABLE, bytes);
                                                    if (hmem) {
                                                        void* dst = GlobalLock(hmem);
                                                        if (dst) {
                                                            std::memcpy(dst, wtext.c_str(), bytes);
                                                            GlobalUnlock(hmem);
                                                            if (!SetClipboardData(CF_UNICODETEXT, hmem)) {
                                                                GlobalFree(hmem);
                                                            }
                                                        } else {
                                                            GlobalFree(hmem);
                                                        }
                                                    }
                                                    CloseClipboard();
                                                }
                                            }
                                            return S_OK;
                                        }).Get(), &token);
                                g_webview->AddScriptToExecuteOnDocumentCreated(
                                    L"(function(){"
                                    L"if(window.phollamaDesktop)return;"
                                    L"var pending={};var seq=1;"
                                    L"if(window.chrome&&window.chrome.webview){"
                                    L"  window.chrome.webview.addEventListener('message',function(ev){"
                                    L"    try{var d=JSON.parse(ev.data);var fn=pending[d.id];if(fn){delete pending[d.id];fn(d.value);}}catch(_){}"
                                    L"  });"
                                    L"}"
                                    L"window.phollamaDesktop={"
                                    L"  isDesktop:true,"
                                    L"  hasComputerUse:true,"
                                    L"  pickFolder:function(initialPath){"
                                    L"    return new Promise(function(resolve){"
                                    L"      if(!(window.chrome&&window.chrome.webview)){resolve('');return;}"
                                    L"      var id=String(seq++);pending[id]=resolve;"
                                    L"      window.chrome.webview.postMessage(JSON.stringify({action:'pickFolder',id:id,initialPath:initialPath||''}));"
                                    L"    });"
                                    L"  },"
                                    L"  computerUse:function(name,args){"
                                    L"    return new Promise(function(resolve){"
                                    L"      if(!(window.chrome&&window.chrome.webview)){resolve({ok:false,error:'Desktop bridge unavailable'});return;}"
                                    L"      var id=String(seq++);pending[id]=resolve;"
                                    L"      window.chrome.webview.postMessage(JSON.stringify({action:'computerUse',id:id,name:name||'',argsJson:JSON.stringify(args||{})}));"
                                    L"    });"
                                    L"  },"
                                    L"  emergencyStopComputerUse:function(){"
                                    L"    if(window.chrome&&window.chrome.webview){"
                                    L"      window.chrome.webview.postMessage(JSON.stringify({action:'emergencyStopComputerUse'}));"
                                    L"    }"
                                    L"  },"
                                    L"  openExternal:function(url){"
                                    L"    if(window.chrome&&window.chrome.webview){"
                                    L"      window.chrome.webview.postMessage(JSON.stringify({action:'openExternal',url:url||''}));"
                                    L"    }"
                                    L"  },"
                                    L"  copyText:function(text){"
                                    L"    if(window.chrome&&window.chrome.webview){"
                                    L"      window.chrome.webview.postMessage(JSON.stringify({action:'copyText',text:String(text||'')}));"
                                    L"      return true;"
                                    L"    }"
                                    L"    return false;"
                                    L"  }"
                                    L"};"
                                    L"})();", nullptr);
                                g_webview->Navigate(url_w.c_str());
                            }
                            return S_OK;
                        }).Get());
                return S_OK;
            }).Get());
    (void)pick_folder_win32;
#else
    std::wstring url_w = utf8_to_wide(g_launcher.base_url());
    ShellExecuteW(hwnd, L"open", url_w.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    (void)pick_folder_win32;
#endif

    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    g_launcher.stop();
    CoUninitialize();
    return 0;
}
