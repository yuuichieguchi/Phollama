#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>

#include "server_launcher.hpp"
#include "phollama/storage_config.hpp"

#include <cstring>
#include <string>

static NSString* kBridgeName = @"phollamaBridge";

static NSString* bridge_js_source() {
    return @"(function(){"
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
            "  },"
            "  revealPath:function(path){"
            "    window.webkit.messageHandlers.phollamaBridge.postMessage({action:'revealPath',path:path||''});"
            "  }"
            "};"
            "})();";
}

@interface PhollamaAppDelegate : NSObject <NSApplicationDelegate, WKScriptMessageHandler, WKNavigationDelegate, WKUIDelegate>
@property (strong) NSWindow* window;
@property (strong) WKWebView* webView;
@property (assign) phollama_desktop::ServerLauncher* launcher;
@end

@implementation PhollamaAppDelegate

- (void)buildMenuBar {
    NSMenu* mainMenu = [[NSMenu alloc] initWithTitle:@""];

    // App menu
    NSMenuItem* appItem = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    NSMenu* appMenu = [[NSMenu alloc] initWithTitle:@"Phollama"];
    [appMenu addItemWithTitle:@"About Phollama" action:@selector(orderFrontStandardAboutPanel:) keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Hide Phollama" action:@selector(hide:) keyEquivalent:@"h"];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Quit Phollama" action:@selector(terminate:) keyEquivalent:@"q"];
    [appItem setSubmenu:appMenu];
    [mainMenu addItem:appItem];

    // Edit menu (enables Cmd+C/V/X/A/Z in WKWebView inputs)
    NSMenuItem* editItem = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    NSMenu* editMenu = [[NSMenu alloc] initWithTitle:@"Edit"];
    [editMenu addItemWithTitle:@"Undo" action:@selector(undo:) keyEquivalent:@"z"];
    [editMenu addItemWithTitle:@"Redo" action:@selector(redo:) keyEquivalent:@"Z"];
    [editMenu addItem:[NSMenuItem separatorItem]];
    [editMenu addItemWithTitle:@"Cut" action:@selector(cut:) keyEquivalent:@"x"];
    [editMenu addItemWithTitle:@"Copy" action:@selector(copy:) keyEquivalent:@"c"];
    [editMenu addItemWithTitle:@"Paste" action:@selector(paste:) keyEquivalent:@"v"];
    [editMenu addItemWithTitle:@"Select All" action:@selector(selectAll:) keyEquivalent:@"a"];
    [editItem setSubmenu:editMenu];
    [mainMenu addItem:editItem];

    // View menu
    NSMenuItem* viewItem = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    NSMenu* viewMenu = [[NSMenu alloc] initWithTitle:@"View"];
    [viewMenu addItemWithTitle:@"Reload" action:@selector(handleReload:) keyEquivalent:@"r"];
    [viewMenu addItemWithTitle:@"Setup Wizard" action:@selector(handleOpenWizard:) keyEquivalent:@","];
    [viewMenu addItem:[NSMenuItem separatorItem]];
    [viewMenu addItemWithTitle:@"Open in Browser" action:@selector(handleOpenBrowser:) keyEquivalent:@"b"];
    [viewMenu addItemWithTitle:@"Reveal Models Folder" action:@selector(handleRevealModels:) keyEquivalent:@""];
    [viewItem setSubmenu:viewMenu];
    [mainMenu addItem:viewItem];

    [NSApp setMainMenu:mainMenu];
}

- (void)handleReload:(id)sender {
    (void)sender;
    [self.webView reload];
}

- (void)handleOpenWizard:(id)sender {
    (void)sender;
    [self.webView evaluateJavaScript:@"if(window.phollamaOpenWizard)window.phollamaOpenWizard();" completionHandler:nil];
}

- (void)handleOpenBrowser:(id)sender {
    (void)sender;
    if (self.launcher && self.launcher->port() > 0) {
        NSString* urlStr = [NSString stringWithUTF8String:self.launcher->base_url().c_str()];
        [[NSWorkspace sharedWorkspace] openURL:[NSURL URLWithString:urlStr]];
    }
}

- (void)handleRevealModels:(id)sender {
    (void)sender;
    auto cfg = phollama::load_app_storage_config();
    std::string dir = cfg.models_dir;
    if (dir.empty()) {
        if (const char* home = std::getenv("HOME")) {
            dir = std::string(home) + "/.phollama/models";
        }
    }
    if (!dir.empty()) {
        NSString* nsDir = [NSString stringWithUTF8String:dir.c_str()];
        [[NSFileManager defaultManager] createDirectoryAtPath:nsDir withIntermediateDirectories:YES attributes:nil error:nil];
        [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:nsDir isDirectory:YES]];
    }
}

- (void)replyBridge:(NSString*)callId value:(NSString*)value {
    NSString* js;
    if (value == nil) {
        js = [NSString stringWithFormat:@"window.__phollamaBridgeReply(%@, null);", [self jsonQuote:callId]];
    } else {
        js = [NSString stringWithFormat:@"window.__phollamaBridgeReply(%@, %@);", [self jsonQuote:callId], [self jsonQuote:value]];
    }
    [self.webView evaluateJavaScript:js completionHandler:nil];
}

- (NSString*)jsonQuote:(NSString*)s {
    NSArray* arr = @[s ?: @""];
    NSData* d = [NSJSONSerialization dataWithJSONObject:arr options:0 error:nil];
    NSString* jsonArr = [[NSString alloc] initWithData:d encoding:NSUTF8StringEncoding];
    if (jsonArr.length >= 2) {
        return [jsonArr substringWithRange:NSMakeRange(1, jsonArr.length - 2)];
    }
    return @"\"\"";
}

- (void)userContentController:(WKUserContentController*)userContentController
      didReceiveScriptMessage:(WKScriptMessage*)message {
    (void)userContentController;
    if (![message.name isEqualToString:kBridgeName]) return;
    if (![message.body isKindOfClass:[NSDictionary class]]) return;
    NSDictionary* dict = (NSDictionary*)message.body;
    NSString* action = dict[@"action"];

    if ([action isEqualToString:@"pickFolder"]) {
        NSString* callId = dict[@"id"] ?: @"0";
        NSString* initialPath = dict[@"initialPath"];
        NSOpenPanel* panel = [NSOpenPanel openPanel];
        panel.canChooseFiles = NO;
        panel.canChooseDirectories = YES;
        panel.canCreateDirectories = YES;
        panel.allowsMultipleSelection = NO;
        panel.prompt = @"Select Folder";
        if ([initialPath isKindOfClass:[NSString class]] && initialPath.length > 0) {
            NSFileManager* fm = [NSFileManager defaultManager];
            NSString* probe = initialPath;
            while (probe.length > 1) {
                BOOL isDir = NO;
                if ([fm fileExistsAtPath:probe isDirectory:&isDir] && isDir) {
                    panel.directoryURL = [NSURL fileURLWithPath:probe isDirectory:YES];
                    break;
                }
                NSString* parent = [probe stringByDeletingLastPathComponent];
                if ([parent isEqualToString:probe] || parent.length == 0) break;
                probe = parent;
            }
        }
        [panel beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse result) {
            if (result == NSModalResponseOK && panel.URL.path.length > 0) {
                [self replyBridge:callId value:panel.URL.path];
            } else {
                [self replyBridge:callId value:nil];
            }
        }];
    } else if ([action isEqualToString:@"openExternal"]) {
        NSString* urlStr = dict[@"url"];
        if ([urlStr isKindOfClass:[NSString class]] && urlStr.length > 0) {
            NSURL* u = [NSURL URLWithString:urlStr];
            if (u && ([u.scheme isEqualToString:@"https"] || [u.scheme isEqualToString:@"http"])) {
                [[NSWorkspace sharedWorkspace] openURL:u];
            }
        }
    } else if ([action isEqualToString:@"revealPath"]) {
        NSString* path = dict[@"path"];
        if ([path isKindOfClass:[NSString class]] && path.length > 0) {
            [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:path isDirectory:YES]];
        }
    }
}

- (WKWebView*)webView:(WKWebView*)webView
createWebViewWithConfiguration:(WKWebViewConfiguration*)configuration
    forNavigationAction:(WKNavigationAction*)navigationAction
        windowFeatures:(WKWindowFeatures*)windowFeatures {
    (void)webView;
    (void)configuration;
    (void)windowFeatures;
    NSURL* url = navigationAction.request.URL;
    if (url && ([url.scheme isEqualToString:@"https"] || [url.scheme isEqualToString:@"http"])) {
        [[NSWorkspace sharedWorkspace] openURL:url];
    }
    return nil;
}

- (void)showErrorPage:(const std::string&)errMsg {
    std::string escaped;
    escaped.reserve(errMsg.size());
    for (char c : errMsg) {
        switch (c) {
            case '&':  escaped += "&amp;";  break;
            case '<':  escaped += "&lt;";   break;
            case '>':  escaped += "&gt;";   break;
            case '"':  escaped += "&quot;"; break;
            case '\'': escaped += "&#39;";  break;
            default:   escaped += c;        break;
        }
    }
    NSString* msg = [NSString stringWithUTF8String:escaped.c_str()] ?: @"Failed to start local Phollama server.";
    NSString* html = [NSString stringWithFormat:
        @"<!doctype html><html><body style='margin:0;height:100vh;display:flex;align-items:center;"
         "justify-content:center;background:#121214;color:#f5f5f7;font-family:-apple-system,system-ui,sans-serif'>"
         "<div style='max-width:480px;padding:28px;border-radius:14px;background:#1c1c1f;border:1px solid rgba(255,255,255,0.12)'>"
         "<h2 style='margin:0 0 10px;font-size:18px'>Phollama failed to start</h2>"
         "<p style='margin:0;color:#8e8e93;font-size:13px;line-height:1.5'>%@</p>"
         "</div></body></html>", msg];
    [self.webView loadHTMLString:html baseURL:nil];
}

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    (void)notification;
    [self buildMenuBar];

    NSRect frame = NSMakeRect(0, 0, 1280, 820);
    NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                              NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
    self.window = [[NSWindow alloc] initWithContentRect:frame
                                              styleMask:style
                                                backing:NSBackingStoreBuffered
                                                  defer:NO];
    self.window.title = @"Phollama";
    self.window.minSize = NSMakeSize(880, 600);
    self.window.backgroundColor = [NSColor colorWithCalibratedRed:0.07 green:0.07 blue:0.08 alpha:1.0];
    [self.window center];

    WKWebViewConfiguration* cfg = [[WKWebViewConfiguration alloc] init];
    WKUserContentController* ucc = [[WKUserContentController alloc] init];
    [ucc addScriptMessageHandler:self name:kBridgeName];
    WKUserScript* bridgeScript = [[WKUserScript alloc] initWithSource:bridge_js_source()
                                                        injectionTime:WKUserScriptInjectionTimeAtDocumentStart
                                                     forMainFrameOnly:YES];
    [ucc addUserScript:bridgeScript];
    cfg.userContentController = ucc;

    self.webView = [[WKWebView alloc] initWithFrame:frame configuration:cfg];
    self.webView.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    self.webView.navigationDelegate = self;
    self.webView.UIDelegate = self;
    [self.window.contentView addSubview:self.webView];

    NSString* loadingHtml =
        @"<!doctype html><html><body style='margin:0;height:100vh;display:flex;align-items:center;"
         "justify-content:center;background:#121214;color:#f5f5f7;font-family:-apple-system,system-ui,sans-serif'>"
         "<div style='text-align:center'>"
         "<div style='font-size:20px;font-weight:600;margin-bottom:8px'>Phollama</div>"
         "<div style='font-size:13px;color:#8e8e93'>Starting local inference engine...</div>"
         "</div></body></html>";
    [self.webView loadHTMLString:loadingHtml baseURL:nil];
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];

    dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
        std::string err;
        bool ok = self.launcher->start(err, 25000);
        dispatch_async(dispatch_get_main_queue(), ^{
            if (ok) {
                NSString* urlStr = [NSString stringWithUTF8String:self.launcher->base_url().c_str()];
                [self.webView loadRequest:[NSURLRequest requestWithURL:[NSURL URLWithString:urlStr]]];
            } else {
                [self showErrorPage:err];
            }
        });
    });
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    (void)sender;
    return YES;
}

- (void)applicationWillTerminate:(NSNotification*)notification {
    (void)notification;
    if (self.launcher) {
        self.launcher->stop();
    }
}

@end

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--smoke-test") == 0) {
            return phollama_desktop::ServerLauncher::run_smoke_test();
        }
    }
    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        phollama_desktop::ServerLauncher launcher;
        PhollamaAppDelegate* del = [[PhollamaAppDelegate alloc] init];
        del.launcher = &launcher;
        app.delegate = del;
        [app run];
        launcher.stop();
    }
    return 0;
}
