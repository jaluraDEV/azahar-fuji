// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#import <Foundation/Foundation.h>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include "azahar_fuji_mac/FujiBridge.h"
#include "core/frontend/applets/mii_selector.h"
#include "core/frontend/applets/swkbd.h"

namespace FujiInternal {

/// Thread-safe synchronization coordinator between Core HLE applets (running on `EmuThread`)
/// and SwiftUI sheet handlers (running on the main queue).
class FujiAppletCoordinator {
public:
    enum class ActiveKind {
        None,
        SoftwareKeyboard,
        SoftwareKeyboardError,
        MiiSelector,
    };

    void ResetForNewSession();
    void CancelAll();
    void ClearHandlers();

    void SetSoftwareKeyboardHandler(void (^_Nullable handler)(FujiKeyboardRequest* request));
    void (^_Nullable SoftwareKeyboardHandler())(FujiKeyboardRequest* request);

    void SetSoftwareKeyboardErrorHandler(
        void (^_Nullable handler)(FujiKeyboardErrorRequest* request));
    void (^_Nullable SoftwareKeyboardErrorHandler())(FujiKeyboardErrorRequest* request);

    void SetMiiSelectorHandler(void (^_Nullable handler)(FujiMiiSelectorRequest* request));
    void (^_Nullable MiiSelectorHandler())(FujiMiiSelectorRequest* request);

    bool RunSoftwareKeyboard(Frontend::SoftwareKeyboard& keyboard,
                             const Frontend::KeyboardConfig& config,
                             std::string& out_text,
                             uint8_t& out_button);

    void RunSoftwareKeyboardError(const std::string& error);

    bool RunMiiSelector(const Frontend::MiiSelectorConfig& config,
                        NSArray<FujiMiiEntry*>* entries,
                        NSInteger initial_index,
                        NSString* title,
                        uint32_t& out_return_code,
                        int32_t& out_selected_index);

    std::optional<std::string> ValidateSoftwareKeyboardInput(std::string_view text,
                                                             uint64_t request_id);

    void SubmitSoftwareKeyboard(uint64_t request_id, std::string text, uint8_t button);
    void DismissSoftwareKeyboardError(uint64_t request_id);
    void SubmitMiiSelector(uint64_t request_id, bool cancelled, int32_t selected_index);

private:
    std::mutex mutex_;
    std::condition_variable cv_;

    bool cancelled_ = false;
    uint64_t next_request_id_ = 1;
    uint64_t active_request_id_ = 0;
    ActiveKind active_kind_ = ActiveKind::None;

    Frontend::SoftwareKeyboard* active_keyboard_ = nullptr;
    uint16_t active_max_text_length_ = 0;
    uint16_t active_max_digits_ = 0;

    bool swkbd_completed_ = false;
    std::string swkbd_text_;
    uint8_t swkbd_button_ = 0;

    bool swkbd_error_completed_ = false;

    bool mii_completed_ = false;
    uint32_t mii_return_code_ = 1;
    int32_t mii_selected_index_ = 0;

    void (^swkbd_handler_)(FujiKeyboardRequest* request) = nil;
    void (^swkbd_error_handler_)(FujiKeyboardErrorRequest* request) = nil;
    void (^mii_handler_)(FujiMiiSelectorRequest* request) = nil;
};

/// Native macOS `Frontend::SoftwareKeyboard` backed by `FujiAppletCoordinator`.
class FujiSoftwareKeyboard final : public Frontend::SoftwareKeyboard {
public:
    explicit FujiSoftwareKeyboard(std::shared_ptr<FujiAppletCoordinator> coordinator);

    void Execute(const Frontend::KeyboardConfig& config) override;
    void ShowError(const std::string& error) override;

private:
    std::shared_ptr<FujiAppletCoordinator> coordinator_;
};

/// Native macOS `Frontend::MiiSelector` backed by `FujiAppletCoordinator`.
class FujiMiiSelector final : public Frontend::MiiSelector {
public:
    explicit FujiMiiSelector(std::shared_ptr<FujiAppletCoordinator> coordinator);

    void Setup(const Frontend::MiiSelectorConfig& config) override;

private:
    std::shared_ptr<FujiAppletCoordinator> coordinator_;
};

} // namespace FujiInternal
