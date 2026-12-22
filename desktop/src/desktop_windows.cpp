#include "server_launcher.hpp"

#include <windows.h>
#include <shellapi.h>
#include <shobjidl.h>

#include <cstring>
#include <string>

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

std::string pick_folder_win32(HWND owner) {
    std::string result;
    IFileOpenDialog* dlg = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL,
                                   IID_IFileOpenDialog, reinterpret_cast<void**>(&dlg)))) {
        DWORD opts = 0;
        dlg->GetOptions(&opts);
        dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM);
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
#endif
        case WM_DESTROY:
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
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = CreateSolidBrush(RGB(18, 18, 20));
    RegisterClassW(&wc);

    HWND hwnd = CreateWindowExW(0, cls_name, L"Phollama", WS_OVERLAPPEDWINDOW,
                                CW_USEDEFAULT, CW_USEDEFAULT, 1280, 820,
                                nullptr, nullptr, hInst, nullptr);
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
                                g_webview->AddScriptToExecuteOnDocumentCreated(
                                    L"(function(){if(window.phollamaDesktop)return;"
                                    L"window.phollamaDesktop={isDesktop:true,"
                                    L"pickFolder:function(){return Promise.resolve('');}};"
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
