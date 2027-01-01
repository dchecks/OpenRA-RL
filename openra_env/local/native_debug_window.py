import logging

import AppKit
import Foundation
import Quartz
import WebKit
from PyObjCTools import AppHelper

logger = logging.getLogger(__name__)

WINDOW_STYLE = (
    AppKit.NSWindowStyleMaskTitled
    | AppKit.NSWindowStyleMaskClosable
    | AppKit.NSWindowStyleMaskResizable
    | AppKit.NSWindowStyleMaskMiniaturizable
)


class HostDebugWindowDelegate(AppKit.NSObject):

    def windowWillClose_(self, notification: Foundation.NSNotification):
        logger.info("Debug window closed")
        AppHelper.stopEventLoop()


class NativeDebugWindow:

    def __init__(self, title: str, url: str, game_pid: int):
        self.title = title
        self.url = url
        self.game_pid = game_pid
        self.window = None
        self.target = None
        self.delegate = HostDebugWindowDelegate.alloc().init()

    def game_window_center(self) -> tuple[float, float] | None:
        windows = Quartz.CGWindowListCopyWindowInfo(Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID)
        game_windows = [info["kCGWindowBounds"] for info in windows if info["kCGWindowOwnerPID"] == self.game_pid and info["kCGWindowLayer"] == 0]
        if not game_windows:
            return None
        bounds = max(game_windows, key=lambda window: window["Width"] * window["Height"])
        return bounds["X"] + bounds["Width"] / 2, bounds["Y"] + bounds["Height"] / 2

    def target_screen(self) -> AppKit.NSScreen:
        screens = list(AppKit.NSScreen.screens())
        center = self.game_window_center()
        if center is None:
            logger.info(f"Game window not found for pid={self.game_pid}, using primary screen of {len(screens)}")
            return screens[0]

        primary_height = screens[0].frame().size.height
        point = Foundation.NSMakePoint(center[0], primary_height - center[1])
        others = [screen for screen in screens if not Foundation.NSPointInRect(point, screen.frame())]
        logger.info(f"Game window centre={center} screens={len(screens)} other_screens={len(others)}")
        if not others:
            return screens[0]
        return max(others, key=lambda screen: screen.frame().origin.x)

    def open(self):
        app = AppKit.NSApplication.sharedApplication()
        app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)

        self.target = self.target_screen()
        screen = self.target.frame()
        visible = self.target.visibleFrame()
        left_half = Foundation.NSMakeRect(visible.origin.x - screen.origin.x, visible.origin.y - screen.origin.y, visible.size.width / 2, visible.size.height)
        rect = AppKit.NSWindow.contentRectForFrameRect_styleMask_(left_half, WINDOW_STYLE)
        self.window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_screen_(rect, WINDOW_STYLE, AppKit.NSBackingStoreBuffered, False, self.target)
        self.window.setTitle_(self.title)
        self.window.setReleasedWhenClosed_(False)
        self.window.setDelegate_(self.delegate)

        web_view = WebKit.WKWebView.alloc().initWithFrame_configuration_(Foundation.NSMakeRect(0, 0, rect.size.width, rect.size.height), WebKit.WKWebViewConfiguration.alloc().init())
        web_view.loadRequest_(Foundation.NSURLRequest.requestWithURL_(Foundation.NSURL.URLWithString_(self.url)))
        self.window.setContentView_(web_view)
        self.window.setCollectionBehavior_(AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces)
        self.window.orderFrontRegardless()
        logger.info(f"Debug window shown without taking focus on screen x={screen.origin.x:.0f} y={screen.origin.y:.0f}")
        AppHelper.callLater(1.0, self.report_placement)

    def report_placement(self):
        frame = self.window.frame()
        centre = Foundation.NSMakePoint(frame.origin.x + frame.size.width / 2, frame.origin.y + frame.size.height / 2)
        on_target = Foundation.NSPointInRect(centre, self.target.frame())
        logger.info(f"Debug window placement on_target_screen={on_target} x={frame.origin.x:.0f} y={frame.origin.y:.0f}")

    def close(self):
        AppHelper.callAfter(self.window.close)

    def run(self):
        AppHelper.runEventLoop()
