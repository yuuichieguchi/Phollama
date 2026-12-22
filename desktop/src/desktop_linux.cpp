#include "server_launcher.hpp"

#include <gtk/gtk.h>
#include <webkit2/webkit2.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>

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
    } else if (action == "openExternal") {
        JSCValue* url_v = jsc_value_object_get_property(val, "url");
        gchar* url_s = url_v ? jsc_value_to_string(url_v) : nullptr;
        if (url_s && (std::strncmp(url_s, "https://", 8) == 0 || std::strncmp(url_s, "http://", 7) == 0)) {
            gtk_show_uri_on_window(GTK_WINDOW(g_window), url_s, GDK_CURRENT_TIME, nullptr);
        }
        g_free(url_s);
        if (url_v) g_object_unref(url_v);
    }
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
    "  pickFolder:function(initialPath){"
    "    return new Promise(function(resolve){"
    "      var id=String(seq++);"
    "      pending[id]=resolve;"
    "      window.webkit.messageHandlers.phollamaBridge.postMessage({action:'pickFolder',id:id,initialPath:initialPath||''});"
    "    });"
    "  },"
    "  openExternal:function(url){"
    "    window.webkit.messageHandlers.phollamaBridge.postMessage({action:'openExternal',url:url||''});"
    "  }"
    "};"
    "})();";

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke-test") == 0) {
            return phollama_desktop::ServerLauncher::run_smoke_test();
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
