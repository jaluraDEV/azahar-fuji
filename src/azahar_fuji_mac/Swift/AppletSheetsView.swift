// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

import AppKit
import SwiftUI

private final class InitialSheetFocusNSView: NSView {
    private var didAttemptFocus = false

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        guard window != nil, !didAttemptFocus else { return }
        didAttemptFocus = true
        DispatchQueue.main.async { [weak self] in
            guard let self, let window = self.window, let contentView = window.contentView else {
                return
            }
            if let target = Self.findFirstEditableTextView(in: contentView) {
                window.makeFirstResponder(target)
            }
        }
    }

    private static func findFirstEditableTextView(in root: NSView) -> NSView? {
        if let textField = root as? NSTextField, textField.isEditable, textField.isEnabled {
            return textField
        }
        if let textView = root as? NSTextView, textView.isEditable {
            return textView
        }
        for subview in root.subviews {
            if let found = findFirstEditableTextView(in: subview) {
                return found
            }
        }
        return nil
    }
}

private struct SheetInitialFocusAccessor: NSViewRepresentable {
    func makeNSView(context: Context) -> InitialSheetFocusNSView {
        InitialSheetFocusNSView(frame: .zero)
    }

    func updateNSView(_ nsView: InitialSheetFocusNSView, context: Context) {}
}

struct SoftwareKeyboardSheet: View {
    let request: FujiKeyboardRequest
    let validateInputCode: (String) -> FujiKeyboardValidationError
    let onSubmit: (String, UInt8) -> Void

    @ObservedObject private var l10n = LocalizationStore.shared
    @ViewState private var text: String = ""
    @ViewState private var validationError: FujiKeyboardValidationError = .none

    private var okButtonCode: UInt8 {
        switch request.buttonConfig {
        case .single:
            return 0
        case .dual:
            return 1
        case .triple:
            return 2
        case .none:
            return 0
        @unknown default:
            return 0
        }
    }

    private var showsCancelButton: Bool {
        request.buttonConfig == .dual || request.buttonConfig == .triple
    }

    private var showsForgotButton: Bool {
        request.buttonConfig == .triple
    }

    private var utf16Count: Int {
        text.utf16.count
    }

    private var exceedsLength: Bool {
        request.maxTextLength > 0 && utf16Count > Int(request.maxTextLength)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Image(systemName: "keyboard.fill")
                    .font(.system(size: 18, weight: .semibold))
                    .foregroundStyle(Color.accentColor)

                VStack(alignment: .leading, spacing: 2) {
                    Text(request.title.isEmpty ? l10n.strings.appletKeyboardDefaultTitle : request.title)
                        .font(.headline)

                    if request.keyboardType == .numPad {
                        Text(l10n.strings.appletKeyboardNumPadOnly)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else if request.preventDigit {
                        Text(l10n.maxDigitsAllowed(request.maxDigits))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                Spacer()

                if request.maxTextLength > 0 {
                    Text("\(utf16Count) / \(request.maxTextLength)")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(exceedsLength ? Color.red : .secondary)
                }
            }

            if !request.hintText.isEmpty {
                Text(request.hintText)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Group {
                if request.multiline {
                    TextEditor(text: $text)
                        .font(.body)
                        .padding(6)
                        .frame(height: 112)
                        .background(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .fill(Color(nsColor: .textBackgroundColor))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .strokeBorder(
                                    validationError != .none ? Color.red.opacity(0.75) : Color.primary.opacity(0.18),
                                    lineWidth: 1
                                )
                        )
                } else {
                    TextField(
                        request.hintText.isEmpty ? l10n.strings.appletKeyboardPromptFallback : request.hintText,
                        text: $text
                    )
                    .textFieldStyle(.roundedBorder)
                    .onSubmit {
                        attemptConfirm()
                    }
                }
            }
            .background(SheetInitialFocusAccessor().frame(width: 0, height: 0))
            .onChange(of: text) { _, newValue in
                validationError = validateInputCode(newValue)
            }

            if let errorMessage = l10n.keyboardValidationMessage(
                for: validationError,
                maxTextLength: request.maxTextLength,
                maxDigits: request.maxDigits
            ) {
                HStack(alignment: .top, spacing: 6) {
                    Image(systemName: "exclamationmark.circle.fill")
                        .font(.caption)
                        .foregroundStyle(.red)
                        .padding(.top, 1)

                    Text(errorMessage)
                        .font(.caption)
                        .foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            HStack(spacing: 8) {
                if showsCancelButton {
                    Button(request.cancelLabel.isEmpty ? l10n.strings.cancel : request.cancelLabel, role: .cancel) {
                        onSubmit(text, 0)
                    }
                    .keyboardShortcut(.cancelAction)
                }

                if showsForgotButton {
                    Button(request.forgotLabel.isEmpty ? l10n.strings.appletKeyboardForgotFallback : request.forgotLabel) {
                        onSubmit(text, 1)
                    }
                }

                Spacer()

                Button(request.okLabel.isEmpty ? l10n.strings.ok : request.okLabel) {
                    attemptConfirm()
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
            }
            .padding(.top, 2)
        }
        .padding(20)
        .frame(width: 420)
        .interactiveDismissDisabled(true)
    }

    private func attemptConfirm() {
        let errorCode = validateInputCode(text)
        if errorCode != .none {
            validationError = errorCode
            return
        }
        onSubmit(text, okButtonCode)
    }
}

struct SoftwareKeyboardErrorSheet: View {
    let request: FujiKeyboardErrorRequest
    let onDismiss: () -> Void
    @ObservedObject private var l10n = LocalizationStore.shared

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .top, spacing: 12) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 24, weight: .semibold))
                    .foregroundStyle(.orange)

                VStack(alignment: .leading, spacing: 4) {
                    Text(l10n.strings.appletKeyboardErrorTitle)
                        .font(.headline)

                    Text(request.message.isEmpty ? l10n.strings.appletKeyboardErrorFallback : request.message)
                        .font(.body)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            HStack {
                Spacer()
                Button(l10n.strings.ok) {
                    onDismiss()
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(20)
        .frame(width: 380)
        .interactiveDismissDisabled(true)
    }
}

struct MiiSelectorSheet: View {
    let request: FujiMiiSelectorRequest
    let onSubmit: (Bool, Int) -> Void

    @ObservedObject private var l10n = LocalizationStore.shared
    @ViewState private var selectedIndex: Int = 0

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Image(systemName: "person.2.fill")
                    .font(.system(size: 18, weight: .semibold))
                    .foregroundStyle(Color.accentColor)

                Text(request.title.isEmpty ? l10n.strings.appletMiiDefaultTitle : request.title)
                    .font(.headline)

                Spacer()

                Text(l10n.miiAvailableCount(request.miis.count))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            ScrollView {
                LazyVStack(spacing: 4) {
                    ForEach(request.miis, id: \.index) { entry in
                        let isSelected = selectedIndex == entry.index
                        HStack(spacing: 10) {
                            ZStack {
                                Circle()
                                    .fill(
                                        isSelected
                                            ? Color.accentColor.opacity(0.22)
                                            : Color.secondary.opacity(0.14)
                                    )
                                    .frame(width: 32, height: 32)
                                Image(systemName: entry.isStandard ? "person.crop.circle.fill" : "person.fill")
                                    .font(.system(size: 15, weight: .semibold))
                                    .foregroundStyle(isSelected ? Color.accentColor : .secondary)
                            }

                            VStack(alignment: .leading, spacing: 2) {
                                Text(
                                    entry.isStandard
                                        ? l10n.strings.appletMiiStandardName
                                        : (entry.name.isEmpty ? l10n.miiFallbackName(index: entry.index) : entry.name)
                                )
                                .font(.body.weight(isSelected ? .semibold : .regular))
                                .foregroundStyle(.primary)
                                .lineLimit(1)

                                if entry.isStandard {
                                    Text(l10n.strings.appletMiiSystemDefault)
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                } else if !entry.author.isEmpty {
                                    Text(l10n.miiAuthorLine(entry.author))
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                }
                            }

                            Spacer(minLength: 8)

                            if entry.isStandard {
                                Text(l10n.strings.appletMiiStandardBadge)
                                    .font(.caption2.weight(.medium))
                                    .foregroundStyle(.secondary)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 2)
                                    .background(Capsule().fill(Color.secondary.opacity(0.14)))
                            }

                            if isSelected {
                                Image(systemName: "checkmark.circle.fill")
                                    .foregroundStyle(Color.accentColor)
                            }
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .fill(
                                    isSelected
                                        ? Color.accentColor.opacity(0.15)
                                        : Color.primary.opacity(0.025)
                                )
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .strokeBorder(
                                    isSelected ? Color.accentColor.opacity(0.45) : Color.clear,
                                    lineWidth: 1
                                )
                        )
                        .contentShape(Rectangle())
                        .onTapGesture(count: 2) {
                            selectedIndex = entry.index
                            onSubmit(false, entry.index)
                        }
                        .onTapGesture(count: 1) {
                            selectedIndex = entry.index
                        }
                    }
                }
                .padding(6)
            }
            .frame(height: 240)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(Color(nsColor: .controlBackgroundColor).opacity(0.6))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.10), lineWidth: 1)
            )

            HStack(spacing: 8) {
                if request.enableCancelButton {
                    Button(l10n.strings.cancel, role: .cancel) {
                        onSubmit(true, selectedIndex)
                    }
                    .keyboardShortcut(.cancelAction)
                }

                Spacer()

                Button(l10n.strings.ok) {
                    onSubmit(false, selectedIndex)
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
                .disabled(request.miis.isEmpty)
            }
        }
        .padding(20)
        .frame(width: 420)
        .interactiveDismissDisabled(true)
        .onAppear {
            if request.initialIndex >= 0 && request.initialIndex < request.miis.count {
                selectedIndex = request.initialIndex
            } else {
                selectedIndex = 0
            }
        }
    }
}
