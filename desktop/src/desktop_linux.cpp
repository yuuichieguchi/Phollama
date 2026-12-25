#include "server_launcher.hpp"
#include "phollama/computer_use.hpp"
#include "phollama/json.hpp"

#include <gtk/gtk.h>
#include <webkit2/webkit2.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>

namespace {

phollama_desktop::ServerLauncher g_launcher;
GtkWidget* g_window = nullptr;
WebKitWebView* g_webview = nullptr;

std::string json_escape(const std::string& s) {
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

std::string nearest_existing_dir(const std::string& path_str) {
    if (path_str.empty()) return {};
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path probe(path_str);
    while (!probe.empty()) {
        if (fs::exists(probe, ec) && fs::is_directory(probe, ec)) {
            return probe.string();
        }
        fs::path parent = probe.parent_path();
        if (parent == probe) break;
        probe = parent;
    }
    return {};
}

void on_bridge_message(WebKitUserContentManager*, WebKitJavascriptResult* js_res, gpointer) {
    JSCValue* val = webkit_javascript_result_get_js_value(js_res);
    if (!val || !jsc_value_is_object(val)) return;

    JSCValue* act_v = jsc_value_object_get_property(val, "action");
    gchar* act_s = act_v ? jsc_value_to_string(act_v) : nullptr;
    std::string action = act_s ? act_s : "";
    g_free(act_s);
    if (act_v) g_object_unref(act_v);

    if (action == "pickFolder") {
        JSCValue* id_v = jsc_value_object_get_property(val, "id");
        gchar* id_s = id_v ? jsc_value_to_string(id_v) : g_strdup("0");
        if (id_v) g_object_unref(id_v);

        JSCValue* init_v = jsc_value_object_get_property(val, "initialPath");
        gchar* init_s = (init_v && jsc_value_is_string(init_v)) ? jsc_value_to_string(init_v) : nullptr;
        const std::string init_dir = nearest_existing_dir(init_s ? init_s : "");
        g_free(init_s);
        if (init_v) g_object_unref(init_v);

        GtkWidget* dlg = gtk_file_chooser_dialog_new(
            "Select Models Folder",
            GTK_WINDOW(g_window),
            GTK_FILE_CHOOSER_ACTION_SELECT_FOLDER,
            "_Cancel", GTK_RESPONSE_CANCEL,
            "_Select", GTK_RESPONSE_ACCEPT,
            nullptr);
        if (!init_dir.empty()) {
            gtk_file_chooser_set_current_folder(GTK_FILE_CHOOSER(dlg), init_dir.c_str());
        }
        std::string js;
        if (gtk_dialog_run(GTK_DIALOG(dlg)) == GTK_RESPONSE_ACCEPT) {
            gchar* folder = gtk_file_chooser_get_filename(GTK_FILE_CHOOSER(dlg));
            js = "window.__phollamaBridgeReply(" + json_escape(id_s ? id_s : "0") + "," +
                 json_escape(folder ? folder : "") + ");";
            g_free(folder);
        } else {
            js = "window.__phollamaBridgeReply(" + json_escape(id_s ? id_s : "0") + ",null);";
        }
        gtk_widget_destroy(dlg);
        g_free(id_s);
        webkit_web_view_run_javascript(g_webview, js.c_str(), nullptr, nullptr, nullptr);
    } else if (action == "computerUse") {
        JSCValue* id_v = jsc_value_object_get_property(val, "id");
        gchar* id_s = id_v ? jsc_value_to_string(id_v) : g_strdup("0");
        if (id_v) g_object_unref(id_v);
        JSCValue* name_v = jsc_value_object_get_property(val, "name");
        gchar* name_s = (name_v && jsc_value_is_string(name_v)) ? jsc_value_to_string(name_v) : nullptr;
        if (name_v) g_object_unref(name_v);
        JSCValue* args_v = jsc_value_object_get_property(val, "argsJson");
        gchar* args_s = (args_v && jsc_value_is_string(args_v)) ? jsc_value_to_string(args_v) : nullptr;
        if (args_v) g_object_unref(args_v);

        std::string call_id = id_s ? id_s : "0";
        std::string tname = name_s ? name_s : "";
        std::string args_json = args_s ? args_s : "{}";
        g_free(id_s);
        g_free(name_s);
        g_free(args_s);

        std::thread([call_id = std::move(call_id), tname = std::move(tname), args_json = std::move(args_json)]() {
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
            std::string* js = new std::string(
                "window.__phollamaBridgeReply(" + json_escape(call_id) + "," +
                phollama::JsonValue(std::move(ro)).dump() + ");");
            g_idle_add([](gpointer data) -> gboolean {
                std::string* js_ptr = static_cast<std::string*>(data);
                if (g_webview) {
                    webkit_web_view_run_javascript(g_webview, js_ptr->c_str(), nullptr, nullptr, nullptr);
                }
                delete js_ptr;
                return G_SOURCE_REMOVE;
            }, js);
        }).detach();
    } else if (action == "emergencyStopComputerUse") {
        phollama::computer_use::shared_computer_use_driver().trigger_emergency_stop("Emergency stop triggered from UI");
    } else if (action == "openExternal") {
        JSCValue* url_v = jsc_value_object_get_property(val, "url");
        gchar* url_s = url_v ? jsc_value_to_string(url_v) : nullptr;
        if (url_s && (std::strncmp(url_s, "https://", 8) == 0 || std::strncmp(url_s, "http://", 7) == 0)) {
            gtk_show_uri_on_window(GTK_WINDOW(g_window), url_s, GDK_CURRENT_TIME, nullptr);
        }
        g_free(url_s);
        if (url_v) g_object_unref(url_v);
    } else if (action == "copyText") {
        JSCValue* txt_v = jsc_value_object_get_property(val, "text");
        gchar* txt_s = (txt_v && jsc_value_is_string(txt_v)) ? jsc_value_to_string(txt_v) : nullptr;
        GtkClipboard* cb = gtk_clipboard_get(GDK_SELECTION_CLIPBOARD);
        if (cb) {
            gtk_clipboard_set_text(cb, txt_s ? txt_s : "", -1);
            gtk_clipboard_store(cb);
        }
        g_free(txt_s);
        if (txt_v) g_object_unref(txt_v);
    }
}

gboolean on_window_key_press(GtkWidget*, GdkEventKey* ev, gpointer) {
    if (!ev) return FALSE;
    const guint mods = ev->state & (GDK_CONTROL_MASK | GDK_MOD1_MASK | GDK_SHIFT_MASK);
    if (ev->keyval == GDK_KEY_Escape &&
        (mods & GDK_CONTROL_MASK) && (mods & GDK_MOD1_MASK)) {
        phollama::computer_use::shared_computer_use_driver().trigger_emergency_stop("Emergency stop triggered via Ctrl+Alt+Esc");
        if (g_webview) {
            webkit_web_view_run_javascript(
                g_webview,
                "if(window.phollamaOnComputerUseHalted)window.phollamaOnComputerUseHalted('Ctrl+Alt+Esc');",
                nullptr, nullptr, nullptr);
        }
        return TRUE;
    }
    return FALSE;
}

void on_destroy(GtkWidget*, gpointer) {
    g_launcher.stop();
    gtk_main_quit();
}

const char* kBridgeScript =
    "(function(){"
    "if(window.phollamaDesktop)return;"
    "var pending={};var seq=1;"
    "window.__phollamaBridgeReply=function(id,val){"
    "  var fn=pending[id];if(fn){delete pending[id];fn(val);}"
    "};"
    "window.phollamaDesktop={"
    "  isDesktop:true,"
    "  hasComputerUse:true,"
    "  pickFolder:function(initialPath){"
    "    return new Promise(function(resolve){"
    "      var id=String(seq++);"
    "      pending[id]=resolve;"
    "      window.webkit.messageHandlers.phollamaBridge.postMessage({action:'pickFolder',id:id,initialPath:initialPath||''});"
    "    });"
    "  },"
    "  computerUse:function(name,args){"
    "    return new Promise(function(resolve){"
    "      var id=String(seq++);"
    "      pending[id]=resolve;"
    "      window.webkit.messageHandlers.phollamaBridge.postMessage({action:'computerUse',id:id,name:name||'',argsJson:JSON.stringify(args||{})});"
    "    });"
    "  },"
    "  emergencyStopComputerUse:function(){"
    "    window.webkit.messageHandlers.phollamaBridge.postMessage({action:'emergencyStopComputerUse'});"
    "  },"
    "  openExternal:function(url){"
    "    window.webkit.messageHandlers.phollamaBridge.postMessage({action:'openExternal',url:url||''});"
    "  },"
    "  copyText:function(text){"
    "    window.webkit.messageHandlers.phollamaBridge.postMessage({action:'copyText',text:String(text||'')});"
    "    return true;"
    "  }"
    "};"
    "})();";

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke-test") == 0) {
            return phollama_desktop::ServerLauncher::run_smoke_test();
        }
        if (std::strcmp(argv[i], "--mcp-computer-use") == 0) {
            return phollama::computer_use::run_computer_use_mcp_stdio(argc, argv);
        }
    }

    std::string err;
    if (!g_launcher.start(err, 25000)) {
        std::cerr << "PhollamaDesktop error: " << err << "\n";
        return 1;
    }

    gtk_init(&argc, &argv);
    g_window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(g_window), "Phollama");
    gtk_window_set_default_size(GTK_WINDOW(g_window), 1280, 820);
    g_signal_connect(g_window, "destroy", G_CALLBACK(on_destroy), nullptr);
    g_signal_connect(g_window, "key-press-event", G_CALLBACK(on_window_key_press), nullptr);

    WebKitUserContentManager* ucm = webkit_user_content_manager_new();
    WebKitUserScript* script = webkit_user_script_new(
        kBridgeScript,
        WEBKIT_USER_CONTENT_INJECT_TOP_FRAME,
        WEBKIT_USER_SCRIPT_INJECT_AT_DOCUMENT_START,
        nullptr, nullptr);
    webkit_user_content_manager_add_script(ucm, script);
    webkit_user_script_unref(script);
    webkit_user_content_manager_register_script_message_handler(ucm, "phollamaBridge");
    g_signal_connect(ucm, "script-message-received::phollamaBridge", G_CALLBACK(on_bridge_message), nullptr);

    g_webview = WEBKIT_WEB_VIEW(webkit_web_view_new_with_user_content_manager(ucm));
    gtk_container_add(GTK_CONTAINER(g_window), GTK_WIDGET(g_webview));

    const std::string url = g_launcher.base_url();
    webkit_web_view_load_uri(g_webview, url.c_str());

    gtk_widget_show_all(g_window);
    gtk_main();
    g_launcher.stop();
    return 0;
}
