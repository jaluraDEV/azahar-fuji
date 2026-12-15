// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <utility>
#include <vector>
#include <fmt/format.h>
#include "azahar_fuji_mac/FujiApplets.h"
#include "common/logging/log.h"
#include "common/string_util.h"

@interface FujiKeyboardRequest ()

- (instancetype)initWithRequestId:(uint64_t)requestId
                            title:(NSString*)title
                         hintText:(NSString*)hintText
                    maxTextLength:(uint16_t)maxTextLength
                        maxDigits:(uint16_t)maxDigits
                        multiline:(BOOL)multiline
                     preventDigit:(BOOL)preventDigit
                     keyboardType:(FujiKeyboardType)keyboardType
                     buttonConfig:(FujiKeyboardButtonConfig)buttonConfig
                      cancelLabel:(NSString*)cancelLabel
                      forgotLabel:(NSString*)forgotLabel
                          okLabel:(NSString*)okLabel;

@end

@implementation FujiKeyboardRequest

- (instancetype)initWithRequestId:(uint64_t)requestId
                            title:(NSString*)title
                         hintText:(NSString*)hintText
                    maxTextLength:(uint16_t)maxTextLength
                        maxDigits:(uint16_t)maxDigits
                        multiline:(BOOL)multiline
                     preventDigit:(BOOL)preventDigit
                     keyboardType:(FujiKeyboardType)keyboardType
                     buttonConfig:(FujiKeyboardButtonConfig)buttonConfig
                      cancelLabel:(NSString*)cancelLabel
                      forgotLabel:(NSString*)forgotLabel
                          okLabel:(NSString*)okLabel {
    self = [super init];
    if (self) {
        _requestId = requestId;
        _title = [title copy];
        _hintText = [hintText copy];
        _maxTextLength = maxTextLength;
        _maxDigits = maxDigits;
        _multiline = multiline;
        _preventDigit = preventDigit;
        _keyboardType = keyboardType;
        _buttonConfig = buttonConfig;
        _cancelLabel = [cancelLabel copy];
        _forgotLabel = [forgotLabel copy];
        _okLabel = [okLabel copy];
    }
    return self;
}

@end

@interface FujiKeyboardErrorRequest ()

- (instancetype)initWithRequestId:(uint64_t)requestId message:(NSString*)message;

@end

@implementation FujiKeyboardErrorRequest

- (instancetype)initWithRequestId:(uint64_t)requestId message:(NSString*)message {
    self = [super init];
    if (self) {
        _requestId = requestId;
        _message = [message copy];
    }
    return self;
}

@end

@interface FujiMiiEntry ()

- (instancetype)initWithIndex:(NSInteger)index
                         name:(NSString*)name
                       author:(NSString*)author
                   isStandard:(BOOL)isStandard;

@end

@implementation FujiMiiEntry

- (instancetype)initWithIndex:(NSInteger)index
                         name:(NSString*)name
                       author:(NSString*)author
                   isStandard:(BOOL)isStandard {
    self = [super init];
    if (self) {
        _index = index;
        _name = [name copy];
        _author = [author copy];
        _isStandard = isStandard;
    }
    return self;
}

@end

@interface FujiMiiSelectorRequest ()

- (instancetype)initWithRequestId:(uint64_t)requestId
                            title:(NSString*)title
               enableCancelButton:(BOOL)enableCancelButton
                     initialIndex:(NSInteger)initialIndex
                             miis:(NSArray<FujiMiiEntry*>*)miis;

@end

@implementation FujiMiiSelectorRequest

- (instancetype)initWithRequestId:(uint64_t)requestId
                            title:(NSString*)title
               enableCancelButton:(BOOL)enableCancelButton
                     initialIndex:(NSInteger)initialIndex
                             miis:(NSArray<FujiMiiEntry*>*)miis {
    self = [super init];
    if (self) {
        _requestId = requestId;
        _title = [title copy];
        _enableCancelButton = enableCancelButton;
        _initialIndex = initialIndex;
        _miis = [miis copy];
    }
    return self;
}

@end

namespace {

NSString* ToNSString(const std::string& utf8, NSString* fallback = @"") {
    if (utf8.empty()) {
        return fallback;
    }
    NSString* ns = [NSString stringWithUTF8String:utf8.c_str()];
    return ns ? ns : fallback;
}

NSString* SanitizedButtonLabel(const Frontend::KeyboardConfig& config,
                               std::size_t index,
                               NSString* fallback) {
    if (index < config.button_text.size() && !config.button_text[index].empty() &&
        config.button_text[index][0] != '\0') {
        return ToNSString(config.button_text[index], fallback);
    }
    return fallback;
}

FujiKeyboardType ToFujiKeyboardType(Frontend::KeyboardType type) {
    switch (type) {
    case Frontend::KeyboardType::QWERTY:
        return FujiKeyboardTypeQWERTY;
    case Frontend::KeyboardType::NumPad:
        return FujiKeyboardTypeNumPad;
    case Frontend::KeyboardType::Western:
        return FujiKeyboardTypeWestern;
    case Frontend::KeyboardType::Normal:
    default:
        return FujiKeyboardTypeNormal;
    }
}

FujiKeyboardButtonConfig ToFujiButtonConfig(Frontend::ButtonConfig button_config) {
    switch (button_config) {
    case Frontend::ButtonConfig::Single:
        return FujiKeyboardButtonConfigSingle;
    case Frontend::ButtonConfig::Dual:
        return FujiKeyboardButtonConfigDual;
    case Frontend::ButtonConfig::Triple:
        return FujiKeyboardButtonConfigTriple;
    case Frontend::ButtonConfig::None:
    default:
        return FujiKeyboardButtonConfigNone;
    }
}

std::string FormatValidationErrorGerman(Frontend::ValidationError error,
                                        uint16_t max_text_length,
                                        uint16_t max_digits) {
    using Frontend::ValidationError;
    switch (error) {
    case ValidationError::None:
        return {};
    case ValidationError::MaxDigitsExceeded:
        return fmt::format("Maximal {} Ziffern erlaubt.", max_digits);
    case ValidationError::AtSignNotAllowed:
        return "Das Zeichen '@' ist nicht erlaubt.";
    case ValidationError::PercentNotAllowed:
        return "Das Zeichen '%' ist nicht erlaubt.";
    case ValidationError::BackslashNotAllowed:
        return "Das Zeichen '\\' ist nicht erlaubt.";
    case ValidationError::ProfanityNotAllowed:
        return "Diese Eingabe ist nicht zulässig.";
    case ValidationError::CallbackFailed:
        return "Die Eingabe wurde von der Anwendung abgelehnt.";
    case ValidationError::FixedLengthRequired:
        return fmt::format("Es sind genau {} Zeichen erforderlich.", max_text_length);
    case ValidationError::MaxLengthExceeded:
        return fmt::format("Maximal {} Zeichen erlaubt.", max_text_length);
    case ValidationError::BlankInputNotAllowed:
        return "Bitte einen nicht-leeren Text eingeben (nicht nur Leerzeichen).";
    case ValidationError::EmptyInputNotAllowed:
        return "Die Eingabe darf nicht leer sein.";
    case ValidationError::ButtonOutOfRange:
    default:
        return "Ungültige Eingabe.";
    }
}

std::string CleanNullTerminatedString(std::string value) {
    const auto nul = value.find('\0');
    if (nul != std::string::npos) {
        value.resize(nul);
    }
    return value;
}

} // namespace

namespace FujiInternal {

void FujiAppletCoordinator::ResetForNewSession() {
    std::lock_guard lock{mutex_};
    cancelled_ = false;
    ++next_request_id_;
    active_request_id_ = 0;
    active_kind_ = ActiveKind::None;
    active_keyboard_ = nullptr;
    active_max_text_length_ = 0;
    active_max_digits_ = 0;
    swkbd_completed_ = false;
    swkbd_text_.clear();
    swkbd_button_ = 0;
    swkbd_error_completed_ = false;
    mii_completed_ = false;
    mii_return_code_ = 1;
    mii_selected_index_ = 0;
}

void FujiAppletCoordinator::CancelAll() {
    {
        std::lock_guard lock{mutex_};
        cancelled_ = true;
        active_request_id_ = 0;
        active_kind_ = ActiveKind::None;
        active_keyboard_ = nullptr;
    }
    cv_.notify_all();
}

void FujiAppletCoordinator::ClearHandlers() {
    std::lock_guard lock{mutex_};
    swkbd_handler_ = nil;
    swkbd_error_handler_ = nil;
    mii_handler_ = nil;
}

void FujiAppletCoordinator::SetSoftwareKeyboardHandler(
    void (^_Nullable handler)(FujiKeyboardRequest* request)) {
    std::lock_guard lock{mutex_};
    swkbd_handler_ = [handler copy];
}

void (^_Nullable FujiAppletCoordinator::SoftwareKeyboardHandler())(FujiKeyboardRequest* request) {
    std::lock_guard lock{mutex_};
    return swkbd_handler_;
}

void FujiAppletCoordinator::SetSoftwareKeyboardErrorHandler(
    void (^_Nullable handler)(FujiKeyboardErrorRequest* request)) {
    std::lock_guard lock{mutex_};
    swkbd_error_handler_ = [handler copy];
}

void (^_Nullable FujiAppletCoordinator::SoftwareKeyboardErrorHandler())(
    FujiKeyboardErrorRequest* request) {
    std::lock_guard lock{mutex_};
    return swkbd_error_handler_;
}

void FujiAppletCoordinator::SetMiiSelectorHandler(
    void (^_Nullable handler)(FujiMiiSelectorRequest* request)) {
    std::lock_guard lock{mutex_};
    mii_handler_ = [handler copy];
}

void (^_Nullable FujiAppletCoordinator::MiiSelectorHandler())(FujiMiiSelectorRequest* request) {
    std::lock_guard lock{mutex_};
    return mii_handler_;
}

bool FujiAppletCoordinator::RunSoftwareKeyboard(Frontend::SoftwareKeyboard& keyboard,
                                                const Frontend::KeyboardConfig& config,
                                                std::string& out_text,
                                                uint8_t& out_button) {
    void (^handler)(FujiKeyboardRequest*) = nil;
    uint64_t request_id = 0;

    {
        std::lock_guard lock{mutex_};
        if (cancelled_ || !swkbd_handler_) {
            out_text.clear();
            out_button = 0;
            return false;
        }
        handler = swkbd_handler_;
        request_id = next_request_id_++;
        active_request_id_ = request_id;
        active_kind_ = ActiveKind::SoftwareKeyboard;
        active_keyboard_ = &keyboard;
        active_max_text_length_ = config.max_text_length;
        active_max_digits_ = config.max_digits;
        swkbd_completed_ = false;
        swkbd_text_.clear();
        swkbd_button_ = 0;
    }

    NSString* hint_ns = ToNSString(CleanNullTerminatedString(config.hint_text));
    NSString* cancel_ns = SanitizedButtonLabel(config, 0, @"Abbrechen");
    NSString* forgot_ns = SanitizedButtonLabel(config, 1, @"Vergessen");
    NSString* ok_ns = SanitizedButtonLabel(config, 2, @"OK");

    FujiKeyboardRequest* request =
        [[FujiKeyboardRequest alloc] initWithRequestId:request_id
                                                 title:@"Texteingabe"
                                              hintText:hint_ns
                                         maxTextLength:config.max_text_length
                                             maxDigits:config.max_digits
                                             multiline:config.multiline_mode ? YES : NO
                                          preventDigit:config.filters.prevent_digit ? YES : NO
                                          keyboardType:ToFujiKeyboardType(config.type)
                                          buttonConfig:ToFujiButtonConfig(config.button_config)
                                           cancelLabel:cancel_ns
                                           forgotLabel:forgot_ns
                                               okLabel:ok_ns];

    dispatch_async(dispatch_get_main_queue(), ^{
        handler(request);
    });

    std::unique_lock lock{mutex_};
    cv_.wait(lock, [this, request_id]() {
        return cancelled_ || (swkbd_completed_ && active_request_id_ == request_id);
    });

    const bool accepted = !cancelled_ && swkbd_completed_ && active_request_id_ == request_id;
    if (accepted) {
        out_text = swkbd_text_;
        out_button = swkbd_button_;
    } else {
        out_text.clear();
        out_button = 0;
    }

    if (active_request_id_ == request_id) {
        active_request_id_ = 0;
        active_kind_ = ActiveKind::None;
        active_keyboard_ = nullptr;
    }
    swkbd_completed_ = false;
    swkbd_text_.clear();
    swkbd_button_ = 0;

    return accepted;
}

void FujiAppletCoordinator::RunSoftwareKeyboardError(const std::string& error) {
    void (^handler)(FujiKeyboardErrorRequest*) = nil;
    uint64_t request_id = 0;

    {
        std::lock_guard lock{mutex_};
        if (cancelled_ || !swkbd_error_handler_) {
            LOG_ERROR(Applet_SWKBD, "SoftwareKeyboard error: {}", error);
            return;
        }
        handler = swkbd_error_handler_;
        request_id = next_request_id_++;
        active_request_id_ = request_id;
        active_kind_ = ActiveKind::SoftwareKeyboardError;
        active_keyboard_ = nullptr;
        swkbd_error_completed_ = false;
    }

    NSString* msg = ToNSString(CleanNullTerminatedString(error), @"Unbekannter Eingabefehler.");
    FujiKeyboardErrorRequest* request =
        [[FujiKeyboardErrorRequest alloc] initWithRequestId:request_id message:msg];

    dispatch_async(dispatch_get_main_queue(), ^{
        handler(request);
    });

    std::unique_lock lock{mutex_};
    cv_.wait(lock, [this, request_id]() {
        return cancelled_ || (swkbd_error_completed_ && active_request_id_ == request_id);
    });

    if (active_request_id_ == request_id) {
        active_request_id_ = 0;
        active_kind_ = ActiveKind::None;
    }
    swkbd_error_completed_ = false;
}

bool FujiAppletCoordinator::RunMiiSelector(const Frontend::MiiSelectorConfig& config,
                                           NSArray<FujiMiiEntry*>* entries,
                                           NSInteger initial_index,
                                           NSString* title,
                                           uint32_t& out_return_code,
                                           int32_t& out_selected_index) {
    void (^handler)(FujiMiiSelectorRequest*) = nil;
    uint64_t request_id = 0;

    {
        std::lock_guard lock{mutex_};
        if (cancelled_ || !mii_handler_) {
            out_return_code = 1;
            out_selected_index = 0;
            return false;
        }
        handler = mii_handler_;
        request_id = next_request_id_++;
        active_request_id_ = request_id;
        active_kind_ = ActiveKind::MiiSelector;
        active_keyboard_ = nullptr;
        mii_completed_ = false;
        mii_return_code_ = 1;
        mii_selected_index_ = 0;
    }

    FujiMiiSelectorRequest* request = [[FujiMiiSelectorRequest alloc]
         initWithRequestId:request_id
                     title:title
        enableCancelButton:config.enable_cancel_button ? YES : NO
              initialIndex:initial_index
                      miis:entries];

    dispatch_async(dispatch_get_main_queue(), ^{
        handler(request);
    });

    std::unique_lock lock{mutex_};
    cv_.wait(lock, [this, request_id]() {
        return cancelled_ || (mii_completed_ && active_request_id_ == request_id);
    });

    const bool completed = !cancelled_ && mii_completed_ && active_request_id_ == request_id;
    if (completed) {
        out_return_code = mii_return_code_;
        out_selected_index = mii_selected_index_;
    } else {
        out_return_code = 1;
        out_selected_index = 0;
    }

    if (active_request_id_ == request_id) {
        active_request_id_ = 0;
        active_kind_ = ActiveKind::None;
    }
    mii_completed_ = false;

    return completed;
}

std::optional<std::string> FujiAppletCoordinator::ValidateSoftwareKeyboardInput(
    std::string_view text, uint64_t request_id) {
    std::lock_guard lock{mutex_};
    if (cancelled_ || active_kind_ != ActiveKind::SoftwareKeyboard ||
        active_request_id_ != request_id || active_keyboard_ == nullptr) {
        return std::nullopt;
    }

    const Frontend::ValidationError err = active_keyboard_->ValidateInput(std::string(text));
    if (err == Frontend::ValidationError::None) {
        return std::nullopt;
    }
    return FormatValidationErrorGerman(err, active_max_text_length_, active_max_digits_);
}

void FujiAppletCoordinator::SubmitSoftwareKeyboard(uint64_t request_id,
                                                   std::string text,
                                                   uint8_t button) {
    {
        std::lock_guard lock{mutex_};
        if (cancelled_ || active_kind_ != ActiveKind::SoftwareKeyboard ||
            active_request_id_ != request_id) {
            return;
        }
        swkbd_text_ = std::move(text);
        swkbd_button_ = button;
        swkbd_completed_ = true;
    }
    cv_.notify_all();
}

void FujiAppletCoordinator::DismissSoftwareKeyboardError(uint64_t request_id) {
    {
        std::lock_guard lock{mutex_};
        if (cancelled_ || active_kind_ != ActiveKind::SoftwareKeyboardError ||
            active_request_id_ != request_id) {
            return;
        }
        swkbd_error_completed_ = true;
    }
    cv_.notify_all();
}

void FujiAppletCoordinator::SubmitMiiSelector(uint64_t request_id,
                                              bool cancelled,
                                              int32_t selected_index) {
    {
        std::lock_guard lock{mutex_};
        if (cancelled_ || active_kind_ != ActiveKind::MiiSelector ||
            active_request_id_ != request_id) {
            return;
        }
        mii_return_code_ = cancelled ? 1u : 0u;
        mii_selected_index_ = selected_index;
        mii_completed_ = true;
    }
    cv_.notify_all();
}

FujiSoftwareKeyboard::FujiSoftwareKeyboard(std::shared_ptr<FujiAppletCoordinator> coordinator)
    : coordinator_(std::move(coordinator)) {}

void FujiSoftwareKeyboard::Execute(const Frontend::KeyboardConfig& config_) {
    Frontend::SoftwareKeyboard::Execute(config_);
    if (!coordinator_) {
        Finalize("", 0);
        return;
    }

    std::string text;
    uint8_t button = 0;
    if (coordinator_->RunSoftwareKeyboard(*this, this->config, text, button)) {
        Finalize(text, button);
    } else {
        Finalize("", 0);
    }
}

void FujiSoftwareKeyboard::ShowError(const std::string& error) {
    if (!coordinator_) {
        LOG_ERROR(Applet_SWKBD, "SoftwareKeyboard error: {}", error);
        return;
    }
    coordinator_->RunSoftwareKeyboardError(error);
}

FujiMiiSelector::FujiMiiSelector(std::shared_ptr<FujiAppletCoordinator> coordinator)
    : coordinator_(std::move(coordinator)) {}

void FujiMiiSelector::Setup(const Frontend::MiiSelectorConfig& config_) {
    Frontend::MiiSelector::Setup(config_);

    std::vector<Mii::MiiData> miis;
    NSMutableArray<FujiMiiEntry*>* entries = [[NSMutableArray alloc] init];

    const Mii::MiiData standard_mii =
        static_cast<Mii::MiiData>(HLE::Applets::MiiSelector::GetStandardMiiResult().selected_mii_data);
    miis.push_back(standard_mii);
    [entries addObject:[[FujiMiiEntry alloc] initWithIndex:0
                                                      name:@"Standard-Mii"
                                                    author:@""
                                                isStandard:YES]];

    const std::vector<Mii::MiiData> loaded = Frontend::LoadMiis();
    for (std::size_t i = 0; i < loaded.size(); ++i) {
        const Mii::MiiData& mii = loaded[i];
        std::string name = CleanNullTerminatedString(Common::UTF16BufferToUTF8(mii.mii_name));
        if (name.empty()) {
            name = fmt::format("Mii #{}", i + 1);
        }
        const std::string author =
            CleanNullTerminatedString(Common::UTF16BufferToUTF8(mii.author_name));

        const NSInteger list_index = static_cast<NSInteger>(miis.size());
        miis.push_back(mii);
        [entries addObject:[[FujiMiiEntry alloc] initWithIndex:list_index
                                                          name:ToNSString(name, @"Mii")
                                                        author:ToNSString(author)
                                                    isStandard:NO]];
    }

    const NSInteger initial_index =
        this->config.initially_selected_mii_index < miis.size()
            ? static_cast<NSInteger>(this->config.initially_selected_mii_index)
            : 0;

    const std::string cleaned_title = CleanNullTerminatedString(this->config.title);
    NSString* title_ns =
        cleaned_title.empty() ? @"Mii auswählen" : ToNSString(cleaned_title, @"Mii auswählen");

    if (!coordinator_) {
        Finalize(0, miis[0]);
        return;
    }

    uint32_t return_code = 1;
    int32_t selected_index = 0;
    const bool completed = coordinator_->RunMiiSelector(
        this->config, entries, initial_index, title_ns, return_code, selected_index);

    if (completed && return_code == 0 && selected_index >= 0 &&
        static_cast<std::size_t>(selected_index) < miis.size()) {
        Finalize(0, miis[static_cast<std::size_t>(selected_index)]);
    } else {
        Finalize(1, Mii::MiiData{});
    }
}

} // namespace FujiInternal
