#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>

#include "server_launcher.hpp"
#include "phollama/computer_use.hpp"
#include "phollama/storage_config.hpp"
#include "phollama/version.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>

static NSString* const kBridgeName = @"phollamaBridge";
static NSString* const kRepoURL = @"https://github.com/yuuichieguchi/Phollama";
static NSString* const kReleasesURL = @"https://github.com/yuuichieguchi/Phollama/releases";
static NSString* const kLatestReleaseAPI = @"https://api.github.com/repos/yuuichieguchi/Phollama/releases/latest";

struct DesktopSemVer {
    unsigned long long major = 0;
    unsigned long long minor = 0;
    unsigned long long patch = 0;
    std::string prerelease;
};

static bool parse_desktop_semver(NSString* input, DesktopSemVer& out) {
    if (!input || input.length == 0) return false;
    std::string s = input.UTF8String ? std::string(input.UTF8String) : "";
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (!s.empty() && (s[0] == 'v' || s[0] == 'V')) s.erase(s.begin());

    size_t plus_pos = s.find('+');
    if (plus_pos != std::string::npos) s = s.substr(0, plus_pos);

    size_t dash_pos = s.find('-');
    std::string core = (dash_pos == std::string::npos) ? s : s.substr(0, dash_pos);
    out.prerelease = (dash_pos == std::string::npos) ? "" : s.substr(dash_pos + 1);

    unsigned long long parts[3] = {0, 0, 0};
    size_t start = 0;
    int idx = 0;
    while (start <= core.size() && idx < 3) {
        size_t dot = core.find('.', start);
        std::string tok = (dot == std::string::npos) ? core.substr(start) : core.substr(start, dot - start);
        if (tok.empty()) return false;
        unsigned long long val = 0;
        for (char c : tok) {
            if (!std::isdigit(static_cast<unsigned char>(c))) return false;
            val = val * 10ULL + static_cast<unsigned long long>(c - '0');
        }
        parts[idx++] = val;
        if (dot == std::string::npos) break;
        start = dot + 1;
    }
    if (idx < 2) return false;
    out.major = parts[0];
    out.minor = parts[1];
    out.patch = parts[2];
    return true;
}

static int compare_semver_strings(NSString* aStr, NSString* bStr) {
    DesktopSemVer a, b;
    if (!parse_desktop_semver(aStr, a) || !parse_desktop_semver(bStr, b)) {
        return 0;
    }
    if (a.major != b.major) return (a.major < b.major) ? -1 : 1;
    if (a.minor != b.minor) return (a.minor < b.minor) ? -1 : 1;
    if (a.patch != b.patch) return (a.patch < b.patch) ? -1 : 1;
    if (a.prerelease == b.prerelease) return 0;
    if (a.prerelease.empty()) return 1;
    if (b.prerelease.empty()) return -1;
    return (a.prerelease < b.prerelease) ? -1 : 1;
}

static NSString* bridge_js_source() {
    return @"(function(){"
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
            "  revealPath:function(path){"
            "    window.webkit.messageHandlers.phollamaBridge.postMessage({action:'revealPath',path:path||''});"
            "  },"
            "  copyText:function(text){"
            "    window.webkit.messageHandlers.phollamaBridge.postMessage({action:'copyText',text:String(text||'')});"
            "    return true;"
            "  }"
            "};"
            "})();";
}

@interface PhollamaAboutWindow : NSWindow
@end

@implementation PhollamaAboutWindow
- (void)cancelOperation:(id)sender {
    (void)sender;
    [self close];
}
@end

@interface PhollamaAppDelegate : NSObject <NSApplicationDelegate, WKScriptMessageHandler, WKNavigationDelegate, WKUIDelegate>
@property (strong) NSWindow* window;
@property (strong) PhollamaAboutWindow* aboutWindow;
@property (strong) WKWebView* webView;
@property (assign) phollama_desktop::ServerLauncher* launcher;
@property (assign) BOOL isCheckingUpdates;
@property (strong) id localKeyMonitor;
@property (strong) id globalKeyMonitor;
@end

@implementation PhollamaAppDelegate

- (NSString*)currentVersionString {
    NSString* v = NSBundle.mainBundle.infoDictionary[@"CFBundleShortVersionString"];
    if ([v isKindOfClass:[NSString class]] && v.length > 0) {
        return v;
    }
    const std::string_view ver = phollama::version_string();
    return [[NSString alloc] initWithBytes:ver.data() length:ver.size() encoding:NSUTF8StringEncoding];
}

- (NSString*)currentBuildSHA {
    const std::string_view sha_sv = phollama::git_sha_string();
    NSString* sha = [[NSString alloc] initWithBytes:sha_sv.data() length:sha_sv.size() encoding:NSUTF8StringEncoding];
    if (sha.length > 0 && ![sha isEqualToString:@"unknown"]) {
        return sha;
    }
    NSString* v = NSBundle.mainBundle.infoDictionary[@"CFBundleVersion"];
    if ([v isKindOfClass:[NSString class]] && v.length > 0) {
        return v;
    }
    return @"unknown";
}

- (void)openURLString:(NSString*)urlStr {
    if (![urlStr isKindOfClass:[NSString class]] || urlStr.length == 0) return;
    NSURL* u = [NSURL URLWithString:urlStr];
    if (u && ([u.scheme isEqualToString:@"https"] || [u.scheme isEqualToString:@"http"])) {
        [[NSWorkspace sharedWorkspace] openURL:u];
    }
}

- (void)buildMenuBar {
    NSMenu* mainMenu = [[NSMenu alloc] initWithTitle:@""];

    // App menu
    NSMenuItem* appItem = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    NSMenu* appMenu = [[NSMenu alloc] initWithTitle:@"Phollama"];

    NSMenuItem* aboutItem = [appMenu addItemWithTitle:@"About Phollama" action:@selector(handleAbout:) keyEquivalent:@""];
    aboutItem.target = self;

    NSMenuItem* updateItem = [appMenu addItemWithTitle:@"Check for Updates..." action:@selector(handleCheckForUpdates:) keyEquivalent:@""];
    updateItem.target = self;

    [appMenu addItem:[NSMenuItem separatorItem]];

    NSMenuItem* wizardItem = [appMenu addItemWithTitle:@"Setup Wizard..." action:@selector(handleOpenWizard:) keyEquivalent:@","];
    wizardItem.target = self;

    NSMenuItem* stopCuItem = [appMenu addItemWithTitle:@"Emergency Stop Computer Use"
                                                action:@selector(handleEmergencyStopComputerUse:)
                                         keyEquivalent:@"\x1b"];
    stopCuItem.keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagShift;
    stopCuItem.target = self;

    [appMenu addItem:[NSMenuItem separatorItem]];

    NSMenuItem* servicesItem = [[NSMenuItem alloc] initWithTitle:@"Services" action:nil keyEquivalent:@""];
    NSMenu* servicesMenu = [[NSMenu alloc] initWithTitle:@"Services"];
    servicesItem.submenu = servicesMenu;
    [appMenu addItem:servicesItem];
    [NSApp setServicesMenu:servicesMenu];

    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Hide Phollama" action:@selector(hide:) keyEquivalent:@"h"];
    NSMenuItem* hideOthersItem = [appMenu addItemWithTitle:@"Hide Others" action:@selector(hideOtherApplications:) keyEquivalent:@"h"];
    hideOthersItem.keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagOption;
    [appMenu addItemWithTitle:@"Show All" action:@selector(unhideAllApplications:) keyEquivalent:@""];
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

    NSMenuItem* reloadItem = [viewMenu addItemWithTitle:@"Reload" action:@selector(handleReload:) keyEquivalent:@"r"];
    reloadItem.target = self;

    [viewMenu addItem:[NSMenuItem separatorItem]];

    NSMenuItem* zoomResetItem = [viewMenu addItemWithTitle:@"Actual Size" action:@selector(handleZoomReset:) keyEquivalent:@"0"];
    zoomResetItem.target = self;
    NSMenuItem* zoomInItem = [viewMenu addItemWithTitle:@"Zoom In" action:@selector(handleZoomIn:) keyEquivalent:@"+"];
    zoomInItem.target = self;
    NSMenuItem* zoomOutItem = [viewMenu addItemWithTitle:@"Zoom Out" action:@selector(handleZoomOut:) keyEquivalent:@"-"];
    zoomOutItem.target = self;

    [viewMenu addItem:[NSMenuItem separatorItem]];

    NSMenuItem* browserItem = [viewMenu addItemWithTitle:@"Open in Browser" action:@selector(handleOpenBrowser:) keyEquivalent:@"b"];
    browserItem.target = self;
    NSMenuItem* revealItem = [viewMenu addItemWithTitle:@"Reveal Models Folder" action:@selector(handleRevealModels:) keyEquivalent:@""];
    revealItem.target = self;

    [viewMenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem* fullScreenItem = [viewMenu addItemWithTitle:@"Enter Full Screen" action:@selector(toggleFullScreen:) keyEquivalent:@"f"];
    fullScreenItem.keyEquivalentModifierMask = NSEventModifierFlagControl | NSEventModifierFlagCommand;

    [viewItem setSubmenu:viewMenu];
    [mainMenu addItem:viewItem];

    // Window menu
    NSMenuItem* windowItem = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    NSMenu* windowMenu = [[NSMenu alloc] initWithTitle:@"Window"];
    [windowMenu addItemWithTitle:@"Close Window" action:@selector(performClose:) keyEquivalent:@"w"];
    [windowMenu addItem:[NSMenuItem separatorItem]];
    [windowMenu addItemWithTitle:@"Minimize" action:@selector(performMiniaturize:) keyEquivalent:@"m"];
    [windowMenu addItemWithTitle:@"Zoom" action:@selector(performZoom:) keyEquivalent:@""];
    [windowMenu addItem:[NSMenuItem separatorItem]];
    [windowMenu addItemWithTitle:@"Bring All to Front" action:@selector(arrangeInFront:) keyEquivalent:@""];
    [windowItem setSubmenu:windowMenu];
    [mainMenu addItem:windowItem];
    [NSApp setWindowsMenu:windowMenu];

    // Help menu
    NSMenuItem* helpItem = [[NSMenuItem alloc] initWithTitle:@"" action:nil keyEquivalent:@""];
    NSMenu* helpMenu = [[NSMenu alloc] initWithTitle:@"Help"];

    NSMenuItem* ghItem = [helpMenu addItemWithTitle:@"Phollama on GitHub" action:@selector(handleOpenGitHub:) keyEquivalent:@""];
    ghItem.target = self;

    [helpItem setSubmenu:helpMenu];
    [mainMenu addItem:helpItem];
    [NSApp setHelpMenu:helpMenu];

    [NSApp setMainMenu:mainMenu];
}

- (NSView*)makeAboutPropertyRow:(NSString*)label value:(NSString*)value {
    NSStackView* row = [[NSStackView alloc] init];
    row.orientation = NSUserInterfaceLayoutOrientationHorizontal;
    row.alignment = NSLayoutAttributeFirstBaseline;
    row.spacing = 4.0;
    row.translatesAutoresizingMaskIntoConstraints = NO;

    NSTextField* labelField = [NSTextField labelWithString:label];
    labelField.font = [NSFont systemFontOfSize:12.0];
    labelField.alignment = NSTextAlignmentRight;
    labelField.selectable = YES;
    labelField.translatesAutoresizingMaskIntoConstraints = NO;
    [labelField.widthAnchor constraintEqualToConstant:126.0].active = YES;

    NSTextField* valueField = [NSTextField labelWithString:value];
    valueField.font = [NSFont monospacedSystemFontOfSize:12.0 weight:NSFontWeightRegular];
    valueField.textColor = [[NSColor labelColor] colorWithAlphaComponent:0.8];
    valueField.alignment = NSTextAlignmentLeft;
    valueField.selectable = YES;
    valueField.translatesAutoresizingMaskIntoConstraints = NO;
    [valueField.widthAnchor constraintEqualToConstant:125.0].active = YES;

    [row addArrangedSubview:labelField];
    [row addArrangedSubview:valueField];
    return row;
}

- (void)buildAboutWindowIfNeeded {
    if (self.aboutWindow) return;

    NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                              NSWindowStyleMaskFullSizeContentView;
    PhollamaAboutWindow* win = [[PhollamaAboutWindow alloc] initWithContentRect:NSMakeRect(0, 0, 300, 296)
                                                                      styleMask:style
                                                                        backing:NSBackingStoreBuffered
                                                                          defer:NO];
    win.titlebarAppearsTransparent = YES;
    win.titleVisibility = NSWindowTitleHidden;
    win.title = @"About Phollama";
    win.movableByWindowBackground = YES;
    win.releasedWhenClosed = NO;

    NSVisualEffectView* bg = [[NSVisualEffectView alloc] initWithFrame:NSMakeRect(0, 0, 300, 296)];
    bg.material = NSVisualEffectMaterialUnderWindowBackground;
    bg.blendingMode = NSVisualEffectBlendingModeBehindWindow;
    bg.state = NSVisualEffectStateFollowsWindowActiveState;
    bg.translatesAutoresizingMaskIntoConstraints = YES;
    bg.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;

    NSStackView* stack = [[NSStackView alloc] init];
    stack.orientation = NSUserInterfaceLayoutOrientationVertical;
    stack.alignment = NSLayoutAttributeCenterX;
    stack.spacing = 0.0;
    stack.translatesAutoresizingMaskIntoConstraints = NO;

    NSImageView* iconView = [[NSImageView alloc] init];
    iconView.image = [NSApp applicationIconImage];
    iconView.imageScaling = NSImageScaleProportionallyUpOrDown;
    iconView.translatesAutoresizingMaskIntoConstraints = NO;
    [iconView.widthAnchor constraintEqualToConstant:96.0].active = YES;
    [iconView.heightAnchor constraintEqualToConstant:96.0].active = YES;

    NSTextField* titleField = [NSTextField labelWithString:@"Phollama"];
    titleField.font = [NSFont systemFontOfSize:22.0 weight:NSFontWeightBold];
    titleField.alignment = NSTextAlignmentCenter;
    titleField.selectable = YES;
    titleField.translatesAutoresizingMaskIntoConstraints = NO;

    NSStackView* rows = [[NSStackView alloc] init];
    rows.orientation = NSUserInterfaceLayoutOrientationVertical;
    rows.alignment = NSLayoutAttributeCenterX;
    rows.spacing = 3.0;
    rows.translatesAutoresizingMaskIntoConstraints = NO;

    NSString* version = [self currentVersionString];
    if (version.length > 0) {
        [rows addArrangedSubview:[self makeAboutPropertyRow:@"Version" value:version]];
    }
    NSString* sha = [self currentBuildSHA];
    if (sha.length > 0 && ![sha isEqualToString:@"unknown"]) {
        [rows addArrangedSubview:[self makeAboutPropertyRow:@"Commit" value:sha]];
    }

    NSButton* ghButton = [NSButton buttonWithTitle:@"GitHub" target:self action:@selector(handleOpenGitHub:)];
    ghButton.bezelStyle = NSBezelStyleRounded;
    ghButton.translatesAutoresizingMaskIntoConstraints = NO;

    [stack addArrangedSubview:iconView];
    [stack addArrangedSubview:titleField];
    [stack addArrangedSubview:rows];
    [stack addArrangedSubview:ghButton];

    [stack setCustomSpacing:8.0 afterView:iconView];
    [stack setCustomSpacing:24.0 afterView:titleField];
    [stack setCustomSpacing:24.0 afterView:rows];

    [bg addSubview:stack];
    [NSLayoutConstraint activateConstraints:@[
        [stack.topAnchor constraintEqualToAnchor:bg.topAnchor constant:40.0],
        [stack.bottomAnchor constraintEqualToAnchor:bg.bottomAnchor constant:-32.0],
        [stack.leadingAnchor constraintEqualToAnchor:bg.leadingAnchor constant:24.0],
        [stack.trailingAnchor constraintEqualToAnchor:bg.trailingAnchor constant:-24.0],
        [bg.widthAnchor constraintGreaterThanOrEqualToConstant:300.0],
    ]];

    win.contentView = bg;
    [win layoutIfNeeded];
    self.aboutWindow = win;
}

- (void)handleAbout:(id)sender {
    (void)sender;
    [self buildAboutWindowIfNeeded];
    if (!self.aboutWindow.visible) {
        [self.aboutWindow center];
    }
    [self.aboutWindow makeKeyAndOrderFront:nil];
}

- (void)presentAlert:(NSAlert*)alert completion:(void (^)(NSModalResponse resp))handler {
    if (self.window && self.window.visible) {
        [alert beginSheetModalForWindow:self.window completionHandler:handler];
    } else {
        NSModalResponse resp = [alert runModal];
        if (handler) handler(resp);
    }
}

- (void)handleCheckForUpdates:(id)sender {
    (void)sender;
    if (self.isCheckingUpdates) return;
    self.isCheckingUpdates = YES;

    NSString* currentVer = [self currentVersionString];
    NSURL* apiURL = [NSURL URLWithString:kLatestReleaseAPI];
    NSMutableURLRequest* req = [NSMutableURLRequest requestWithURL:apiURL
                                                       cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                   timeoutInterval:10.0];
    [req setValue:[NSString stringWithFormat:@"PhollamaDesktop/%@", currentVer] forHTTPHeaderField:@"User-Agent"];
    [req setValue:@"application/vnd.github+json" forHTTPHeaderField:@"Accept"];

    __weak PhollamaAppDelegate* weakSelf = self;
    NSURLSessionDataTask* task = [[NSURLSession sharedSession] dataTaskWithRequest:req
                                                                 completionHandler:^(NSData* data, NSURLResponse* response, NSError* error) {
        dispatch_async(dispatch_get_main_queue(), ^{
            PhollamaAppDelegate* strongSelf = weakSelf;
            if (!strongSelf) return;
            strongSelf.isCheckingUpdates = NO;

            NSAlert* alert = [[NSAlert alloc] init];
            alert.alertStyle = NSAlertStyleInformational;

            NSInteger statusCode = 0;
            if ([response isKindOfClass:[NSHTTPURLResponse class]]) {
                statusCode = ((NSHTTPURLResponse*)response).statusCode;
            }

            if (error || !data || statusCode != 200) {
                alert.messageText = @"Unable to Check for Updates";
                if (error) {
                    alert.informativeText = [NSString stringWithFormat:@"Could not reach GitHub Releases: %@", error.localizedDescription];
                } else {
                    alert.informativeText = [NSString stringWithFormat:@"GitHub Releases returned HTTP %ld.", (long)statusCode];
                }
                [alert addButtonWithTitle:@"OK"];
                [alert addButtonWithTitle:@"Open GitHub Releases"];
                [strongSelf presentAlert:alert completion:^(NSModalResponse resp) {
                    if (resp == NSAlertSecondButtonReturn) {
                        [strongSelf openURLString:kReleasesURL];
                    }
                }];
                return;
            }

            NSError* jsonErr = nil;
            id json = [NSJSONSerialization JSONObjectWithData:data options:0 error:&jsonErr];
            if (jsonErr || ![json isKindOfClass:[NSDictionary class]]) {
                alert.messageText = @"Unable to Check for Updates";
                alert.informativeText = @"Received an unexpected response from GitHub Releases.";
                [alert addButtonWithTitle:@"OK"];
                [alert addButtonWithTitle:@"Open GitHub Releases"];
                [strongSelf presentAlert:alert completion:^(NSModalResponse resp) {
                    if (resp == NSAlertSecondButtonReturn) {
                        [strongSelf openURLString:kReleasesURL];
                    }
                }];
                return;
            }

            NSDictionary* dict = (NSDictionary*)json;
            NSString* latestTag = [dict[@"tag_name"] isKindOfClass:[NSString class]] ? dict[@"tag_name"] : @"";
            NSString* htmlURL = [dict[@"html_url"] isKindOfClass:[NSString class]] ? dict[@"html_url"] : kReleasesURL;
            if (latestTag.length == 0) {
                alert.messageText = @"Unable to Check for Updates";
                alert.informativeText = @"GitHub Releases response did not include a release version.";
                [alert addButtonWithTitle:@"OK"];
                [alert addButtonWithTitle:@"Open GitHub Releases"];
                [strongSelf presentAlert:alert completion:^(NSModalResponse resp) {
                    if (resp == NSAlertSecondButtonReturn) {
                        [strongSelf openURLString:htmlURL];
                    }
                }];
                return;
            }

            NSString* dmgURL = nil;
            NSArray* assets = [dict[@"assets"] isKindOfClass:[NSArray class]] ? dict[@"assets"] : @[];
            for (id assetObj in assets) {
                if (![assetObj isKindOfClass:[NSDictionary class]]) continue;
                NSDictionary* asset = (NSDictionary*)assetObj;
                NSString* name = [asset[@"name"] isKindOfClass:[NSString class]] ? asset[@"name"] : @"";
                NSString* dl = [asset[@"browser_download_url"] isKindOfClass:[NSString class]] ? asset[@"browser_download_url"] : @"";
                if (dl.length == 0) continue;
                if ([name hasSuffix:@"-macos-arm64.dmg"]) {
                    dmgURL = dl;
                    break;
                }
                if (!dmgURL && [name hasSuffix:@".dmg"]) {
                    dmgURL = dl;
                }
            }

            int cmp = compare_semver_strings(latestTag, currentVer);
            if (cmp > 0) {
                alert.messageText = [NSString stringWithFormat:@"Phollama %@ is available", latestTag];
                alert.informativeText = [NSString stringWithFormat:
                    @"You are currently running Phollama v%@.\n\nDownload the signed and notarized macOS installer from GitHub Releases.",
                    currentVer];
                [alert addButtonWithTitle:@"Download Update"];
                [alert addButtonWithTitle:@"View Release Notes"];
                [alert addButtonWithTitle:@"Later"];
                NSString* downloadTarget = dmgURL ?: htmlURL;
                [strongSelf presentAlert:alert completion:^(NSModalResponse resp) {
                    if (resp == NSAlertFirstButtonReturn) {
                        [strongSelf openURLString:downloadTarget];
                    } else if (resp == NSAlertSecondButtonReturn) {
                        [strongSelf openURLString:htmlURL];
                    }
                }];
            } else {
                alert.messageText = @"You're Up to Date";
                if (cmp < 0) {
                    alert.informativeText = [NSString stringWithFormat:
                        @"Phollama v%@ is newer than the latest published release (%@).",
                        currentVer, latestTag];
                } else {
                    alert.informativeText = [NSString stringWithFormat:
                        @"Phollama v%@ is currently the newest version available.",
                        currentVer];
                }
                [alert addButtonWithTitle:@"OK"];
                [alert addButtonWithTitle:@"View Releases on GitHub"];
                [strongSelf presentAlert:alert completion:^(NSModalResponse resp) {
                    if (resp == NSAlertSecondButtonReturn) {
                        [strongSelf openURLString:htmlURL];
                    }
                }];
            }
        });
    }];
    [task resume];
}

- (void)handleReload:(id)sender {
    (void)sender;
    [self.webView reload];
}

- (void)handleZoomReset:(id)sender {
    (void)sender;
    self.webView.pageZoom = 1.0;
}

- (void)handleZoomIn:(id)sender {
    (void)sender;
    CGFloat next = std::min<CGFloat>(2.0, self.webView.pageZoom + 0.1);
    self.webView.pageZoom = next;
}

- (void)handleZoomOut:(id)sender {
    (void)sender;
    CGFloat next = std::max<CGFloat>(0.6, self.webView.pageZoom - 0.1);
    self.webView.pageZoom = next;
}

- (void)handleOpenGitHub:(id)sender {
    (void)sender;
    [self openURLString:kRepoURL];
}

- (void)handleOpenWizard:(id)sender {
    (void)sender;
    [self.webView evaluateJavaScript:@"if(window.phollamaOpenWizard)window.phollamaOpenWizard();" completionHandler:nil];
}

- (void)handleEmergencyStopComputerUse:(id)sender {
    (void)sender;
    phollama::computer_use::shared_computer_use_driver().trigger_emergency_stop("Emergency stop triggered via Cmd+Shift+Esc");
    [self.webView evaluateJavaScript:@"if(window.phollamaOnComputerUseHalted)window.phollamaOnComputerUseHalted('Cmd+Shift+Esc');" completionHandler:nil];
}

- (void)handleOpenBrowser:(id)sender {
    (void)sender;
    if (self.launcher && self.launcher->port() > 0) {
        [self openURLString:[NSString stringWithUTF8String:self.launcher->base_url().c_str()]];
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

- (void)replyBridgeRawJson:(NSString*)callId rawJson:(NSString*)rawJson {
    NSString* payload = (rawJson && rawJson.length > 0) ? rawJson : @"null";
    NSString* js = [NSString stringWithFormat:@"window.__phollamaBridgeReply(%@, %@);", [self jsonQuote:callId], payload];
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
    } else if ([action isEqualToString:@"computerUse"]) {
        NSString* callId = [dict[@"id"] isKindOfClass:[NSString class]] ? dict[@"id"] : @"0";
        NSString* toolName = [dict[@"name"] isKindOfClass:[NSString class]] ? dict[@"name"] : @"";
        NSString* argsJson = [dict[@"argsJson"] isKindOfClass:[NSString class]] ? dict[@"argsJson"] : @"{}";
        std::string tname_s = toolName.UTF8String ? std::string(toolName.UTF8String) : "";
        std::string args_s = argsJson.UTF8String ? std::string(argsJson.UTF8String) : "{}";
        __weak PhollamaAppDelegate* weakSelf = self;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            phollama::JsonValue parsed_args;
            try {
                parsed_args = phollama::JsonValue::parse(args_s);
            } catch (...) {
                parsed_args = phollama::JsonValue(phollama::JsonObject{});
            }
            auto res = phollama::computer_use::shared_computer_use_driver().execute_tool(tname_s, parsed_args);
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
            std::string raw = phollama::JsonValue(std::move(ro)).dump();
            NSString* nsRaw = [NSString stringWithUTF8String:raw.c_str()] ?: @"{\"ok\":false,\"error\":\"UTF-8 encode failed\"}";
            dispatch_async(dispatch_get_main_queue(), ^{
                [weakSelf replyBridgeRawJson:callId rawJson:nsRaw];
            });
        });
    } else if ([action isEqualToString:@"emergencyStopComputerUse"]) {
        [self handleEmergencyStopComputerUse:nil];
    } else if ([action isEqualToString:@"openExternal"]) {
        [self openURLString:dict[@"url"]];
    } else if ([action isEqualToString:@"revealPath"]) {
        NSString* path = dict[@"path"];
        if ([path isKindOfClass:[NSString class]] && path.length > 0) {
            [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:path isDirectory:YES]];
        }
    } else if ([action isEqualToString:@"copyText"]) {
        NSString* text = [dict[@"text"] isKindOfClass:[NSString class]] ? dict[@"text"] : @"";
        NSPasteboard* pb = [NSPasteboard generalPasteboard];
        [pb clearContents];
        [pb setString:text forType:NSPasteboardTypeString];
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

    __weak PhollamaAppDelegate* weakSelf = self;
    self.localKeyMonitor = [NSEvent addLocalMonitorForEventsMatchingMask:NSEventMaskKeyDown handler:^NSEvent*(NSEvent* ev) {
        NSEventModifierFlags mods = ev.modifierFlags & NSEventModifierFlagDeviceIndependentFlagsMask;
        if (ev.keyCode == 53 && (mods & NSEventModifierFlagCommand) && (mods & NSEventModifierFlagShift)) {
            [weakSelf handleEmergencyStopComputerUse:nil];
            return nil;
        }
        return ev;
    }];
    self.globalKeyMonitor = [NSEvent addGlobalMonitorForEventsMatchingMask:NSEventMaskKeyDown handler:^(NSEvent* ev) {
        NSEventModifierFlags mods = ev.modifierFlags & NSEventModifierFlagDeviceIndependentFlagsMask;
        if (ev.keyCode == 53 && (mods & NSEventModifierFlagCommand) && (mods & NSEventModifierFlagShift)) {
            dispatch_async(dispatch_get_main_queue(), ^{
                [weakSelf handleEmergencyStopComputerUse:nil];
            });
        }
    }];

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
    if (self.localKeyMonitor) {
        [NSEvent removeMonitor:self.localKeyMonitor];
        self.localKeyMonitor = nil;
    }
    if (self.globalKeyMonitor) {
        [NSEvent removeMonitor:self.globalKeyMonitor];
        self.globalKeyMonitor = nil;
    }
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
        if (std::strcmp(argv[i], "--mcp-computer-use") == 0) {
            return phollama::computer_use::run_computer_use_mcp_stdio(argc, argv);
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
