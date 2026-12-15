// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import AppKit
import QuartzCore
import SwiftUI

/// AppKit host view backed by a flipped `CAMetalLayer` for Metal rendering, keyboard forwarding,
/// mouse-activity HUD wakeups, and 3DS touchscreen input.
@MainActor
final class FujiMetalNSView: NSView {
    var onReadyForLayer: ((FujiMetalNSView, CAMetalLayer, UInt32, UInt32, Float) -> Void)?
    var onMouseActivity: (() -> Void)?

    private var trackingShiftDown = false
    private var trackingArea: NSTrackingArea?

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer = makeBackingLayer()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) is not supported")
    }

    override func makeBackingLayer() -> CALayer {
        let metalLayer = CAMetalLayer()
        metalLayer.pixelFormat = .bgra8Unorm
        metalLayer.framebufferOnly = true
        metalLayer.backgroundColor = NSColor.black.cgColor
        metalLayer.contentsScale = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2.0
        return metalLayer
    }

    var metalLayer: CAMetalLayer? {
        layer as? CAMetalLayer
    }

    func currentPixelMetrics() -> (width: UInt32, height: UInt32, scale: Float) {
        let backingScale = max(
            window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2.0,
            1.0
        )
        let pixelW = max(UInt32((bounds.width * backingScale).rounded()), 1)
        let pixelH = max(UInt32((bounds.height * backingScale).rounded()), 1)
        return (pixelW, pixelH, Float(backingScale))
    }

    private func syncLayerGeometry() {
        let metrics = currentPixelMetrics()
        if let metalLayer {
            metalLayer.contentsScale = CGFloat(metrics.scale)
            metalLayer.drawableSize = CGSize(width: CGFloat(metrics.width), height: CGFloat(metrics.height))
        }
        FujiCoreController.shared().updateDrawableSize(
            withPixelWidth: metrics.width,
            pixelHeight: metrics.height,
            backingScale: metrics.scale
        )
    }

    private func notifyReadyIfPossible() {
        guard window != nil, let metalLayer, bounds.width >= 2, bounds.height >= 2 else {
            return
        }
        let metrics = currentPixelMetrics()
        onReadyForLayer?(self, metalLayer, metrics.width, metrics.height, metrics.scale)
    }

    override func viewWillMove(toWindow newWindow: NSWindow?) {
        if newWindow == nil && window != nil {
            FujiCoreController.shared().detachSurface()
        }
        super.viewWillMove(toWindow: newWindow)
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        guard window != nil else { return }
        syncLayerGeometry()
        notifyReadyIfPossible()
        DispatchQueue.main.async { [weak self] in
            guard let self, let currentWindow = self.window, currentWindow.attachedSheet == nil else {
                return
            }
            currentWindow.makeFirstResponder(self)
        }
    }

    override func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        syncLayerGeometry()
        notifyReadyIfPossible()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        syncLayerGeometry()
        notifyReadyIfPossible()
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let existing = trackingArea {
            removeTrackingArea(existing)
        }
        let area = NSTrackingArea(
            rect: .zero,
            options: [.activeInKeyWindow, .mouseMoved, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        trackingArea = area
    }

    override func mouseMoved(with event: NSEvent) {
        onMouseActivity?()
    }

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        // Allow menu bar Command shortcuts (`Cmd+O`, `Cmd+P`, `Cmd+.`, `Cmd+Q`, `Cmd+,`) to dispatch normally.
        if event.modifierFlags.contains(.command) {
            return super.performKeyEquivalent(with: event)
        }
        return false
    }

    override func keyDown(with event: NSEvent) {
        if event.modifierFlags.contains(.command) {
            super.keyDown(with: event)
            return
        }
        if !event.isARepeat {
            FujiCoreController.shared().keyDown(withKeyCode: event.keyCode)
        }
    }

    override func keyUp(with event: NSEvent) {
        FujiCoreController.shared().keyUp(withKeyCode: event.keyCode)
    }

    override func flagsChanged(with event: NSEvent) {
        let shiftNow = event.modifierFlags.contains(.shift)
        if shiftNow != trackingShiftDown {
            trackingShiftDown = shiftNow
            let shiftKeyCode: UInt16 = 0x38
            if shiftNow {
                FujiCoreController.shared().keyDown(withKeyCode: shiftKeyCode)
            } else {
                FujiCoreController.shared().keyUp(withKeyCode: shiftKeyCode)
            }
        }
    }

    private func framebufferPixelPoint(for event: NSEvent) -> (x: UInt32, y: UInt32) {
        let localPoint = convert(event.locationInWindow, from: nil)
        let metrics = currentPixelMetrics()
        let clampedX = min(max(localPoint.x, 0), bounds.width)
        let clampedY = min(max(localPoint.y, 0), bounds.height)
        let px = UInt32((clampedX * CGFloat(metrics.scale)).rounded(.down))
        let py = UInt32((clampedY * CGFloat(metrics.scale)).rounded(.down))
        return (min(px, max(metrics.width, 1) - 1), min(py, max(metrics.height, 1) - 1))
    }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let pt = framebufferPixelPoint(for: event)
        FujiCoreController.shared().touchBegan(atPixelX: pt.x, pixelY: pt.y)
    }

    override func mouseDragged(with event: NSEvent) {
        let pt = framebufferPixelPoint(for: event)
        FujiCoreController.shared().touchMoved(atPixelX: pt.x, pixelY: pt.y)
    }

    override func mouseUp(with event: NSEvent) {
        FujiCoreController.shared().touchEnded()
    }
}

struct MetalGameRepresentable: NSViewRepresentable {
    let game: FujiGameMetadata
    @ObservedObject var gameSession: GameSessionStore

    func makeNSView(context: Context) -> FujiMetalNSView {
        let view = FujiMetalNSView(frame: .zero)
        gameSession.registerMetalHostView(view)
        bindCallbacks(on: view)
        return view
    }

    func updateNSView(_ nsView: FujiMetalNSView, context: Context) {
        gameSession.registerMetalHostView(nsView)
        bindCallbacks(on: nsView)
    }

    private func bindCallbacks(on view: FujiMetalNSView) {
        view.onReadyForLayer = { hostView, metalLayer, width, height, scale in
            gameSession.startEngineIfNeeded(
                for: game,
                metalLayer: metalLayer,
                pixelWidth: width,
                pixelHeight: height,
                backingScale: scale,
                hostView: hostView
            )
        }
        view.onMouseActivity = {
            gameSession.notifyMouseActivity()
        }
    }
}
