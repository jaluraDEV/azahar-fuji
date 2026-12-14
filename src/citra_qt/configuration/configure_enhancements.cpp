// Copyright 2019-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <QColorDialog>
#include <QListView>
#include "citra_qt/configuration/configuration_shared.h"
#include "citra_qt/configuration/configure_enhancements.h"
#include "common/settings.h"
#include "ui_configure_enhancements.h"
#ifdef ENABLE_OPENGL
#include "video_core/renderer_opengl/post_processing_opengl.h"
#endif
#ifdef ENABLE_METAL
#include "video_core/renderer_metal/mtl_post_processing.h"
#endif

ConfigureEnhancements::ConfigureEnhancements(QWidget* parent)
    : QWidget(parent), ui(std::make_unique<Ui::ConfigureEnhancements>()),
      current_graphics_api(Settings::GetWorkingGraphicsAPI()) {
    ui->setupUi(this);

    SetupPerGameUI();
    SetConfiguration();

#ifndef ENABLE_METAL
    ui->toggle_metalfx_upscaling->setVisible(false);
    ui->widget_anisotropic_filtering->setVisible(false);
#endif
    OnGraphicsAPIChanged(current_graphics_api);
    ui->antialiasing_combobox->setEnabled(current_graphics_api != Settings::GraphicsAPI::Software);

    // TODO(wunk): MSAA requires GPU capabilities to be understood at config-time before the backend
    // has actually been created. Disable all UI MSAA options until this feature is available.
    // Hide all AntiAliasing options that involve MSAA.
    QListView* combobox_view = qobject_cast<QListView*>(ui->antialiasing_combobox->view());
    for (int item_index = 0; item_index < ui->antialiasing_combobox->count(); ++item_index) {
        if (Settings::GetAntiAliasingSampleCount(
                static_cast<Settings::AntiAliasingMethod>(item_index)) > 1) {
            combobox_view->setRowHidden(item_index, true);
            ui->antialiasing_combobox->setItemData(item_index, 0, Qt::UserRole - 1);
        }
    }

    connect(ui->render_3d_combobox, qOverload<int>(&QComboBox::currentIndexChanged), this,
            [this](int currentIndex) {
                updateShaders(static_cast<Settings::StereoRenderOption>(currentIndex));
            });

    ui->toggle_preload_textures->setEnabled(ui->toggle_custom_textures->isChecked());
    ui->toggle_async_custom_loading->setEnabled(ui->toggle_custom_textures->isChecked());
    connect(ui->toggle_custom_textures, &QCheckBox::toggled, this, [this] {
        ui->toggle_preload_textures->setEnabled(ui->toggle_custom_textures->isChecked());
        ui->toggle_async_custom_loading->setEnabled(ui->toggle_custom_textures->isChecked());
        if (!ui->toggle_preload_textures->isEnabled())
            ui->toggle_preload_textures->setChecked(false);
    });
}

ConfigureEnhancements::~ConfigureEnhancements() = default;

void ConfigureEnhancements::SetConfiguration() {

    if (!Settings::IsConfiguringGlobal()) {
        ConfigurationShared::SetPerGameSetting(ui->resolution_factor_combobox,
                                               &Settings::values.resolution_factor);
        ConfigurationShared::SetPerGameSetting(ui->antialiasing_combobox,
                                               &Settings::values.antialiasing);
        ConfigurationShared::SetPerGameSetting(ui->texture_filter_combobox,
                                               &Settings::values.texture_filter);
        ConfigurationShared::SetHighlight(ui->widget_texture_filter,
                                          !Settings::values.texture_filter.UsingGlobal());
        ConfigurationShared::SetPerGameSetting(ui->anisotropic_filtering_combobox,
                                               &Settings::values.metal_anisotropic_filtering);
        ConfigurationShared::SetHighlight(
            ui->widget_anisotropic_filtering,
            !Settings::values.metal_anisotropic_filtering.UsingGlobal());
    } else {
        ui->resolution_factor_combobox->setCurrentIndex(
            Settings::values.resolution_factor.GetValue());
        ui->antialiasing_combobox->setCurrentIndex(
            static_cast<int>(Settings::values.antialiasing.GetValue()));
        ui->texture_filter_combobox->setCurrentIndex(
            static_cast<int>(Settings::values.texture_filter.GetValue()));
        ui->anisotropic_filtering_combobox->setCurrentIndex(
            static_cast<int>(Settings::values.metal_anisotropic_filtering.GetValue()));
    }

    ui->render_3d_combobox->setCurrentIndex(
        static_cast<int>(Settings::values.render_3d.GetValue()));
    ui->swap_eyes_3d->setChecked(Settings::values.swap_eyes_3d.GetValue());
    ui->factor_3d->setValue(Settings::values.factor_3d.GetValue());
    ui->mono_rendering_eye->setCurrentIndex(
        static_cast<int>(Settings::values.mono_render_option.GetValue()));
    updateShaders(Settings::values.render_3d.GetValue());
    ui->toggle_linear_filter->setChecked(Settings::values.filter_mode.GetValue());
    ui->use_integer_scaling->setChecked(Settings::values.use_integer_scaling.GetValue());
    ui->toggle_metalfx_upscaling->setChecked(Settings::values.enable_metalfx_upscaling.GetValue());
    UpdateMetalControlsState();
    ui->toggle_dump_textures->setChecked(Settings::values.dump_textures.GetValue());
    ui->toggle_custom_textures->setChecked(Settings::values.custom_textures.GetValue());
    ui->toggle_preload_textures->setChecked(Settings::values.preload_textures.GetValue());
    ui->toggle_async_custom_loading->setChecked(Settings::values.async_custom_loading.GetValue());
    ui->disable_right_eye_render->setChecked(Settings::values.disable_right_eye_render.GetValue());
}

void ConfigureEnhancements::updateShaders(Settings::StereoRenderOption stereo_option) {
    ui->shader_combobox->clear();
    ui->shader_combobox->setEnabled(true);

    if (stereo_option == Settings::StereoRenderOption::Interlaced ||
        stereo_option == Settings::StereoRenderOption::ReverseInterlaced) {
        ui->shader_combobox->addItem(QStringLiteral("Horizontal (builtin)"));
        ui->shader_combobox->setCurrentIndex(0);
        ui->shader_combobox->setEnabled(false);
        return;
    }

    std::string current_shader;
    if (stereo_option == Settings::StereoRenderOption::Anaglyph) {
        ui->shader_combobox->addItem(QStringLiteral("Dubois (builtin)"));
        current_shader = Settings::values.anaglyph_shader_name.GetValue();
    } else {
        ui->shader_combobox->addItem(QStringLiteral("None (builtin)"));
        current_shader = Settings::values.pp_shader_name.GetValue();
    }

    ui->shader_combobox->setCurrentIndex(0);

#ifdef ENABLE_METAL
    if (current_graphics_api == Settings::GraphicsAPI::Metal &&
        stereo_option != Settings::StereoRenderOption::Anaglyph) {
        for (const auto& entry : Metal::GetPostProcessingShaders()) {
            if (entry.id == Metal::PostProcessingShader::None) {
                continue;
            }
            ui->shader_combobox->addItem(
                QString::fromUtf8(entry.display_name.data(),
                                  static_cast<qsizetype>(entry.display_name.size())));
            if (current_shader == entry.display_name) {
                ui->shader_combobox->setCurrentIndex(ui->shader_combobox->count() - 1);
            }
        }
    }
#endif
#ifdef ENABLE_OPENGL
    if (current_graphics_api == Settings::GraphicsAPI::OpenGL) {
        for (const auto& shader : OpenGL::GetPostProcessingShaderList(
                 stereo_option == Settings::StereoRenderOption::Anaglyph)) {
            ui->shader_combobox->addItem(QString::fromStdString(shader));
            if (current_shader == shader)
                ui->shader_combobox->setCurrentIndex(ui->shader_combobox->count() - 1);
        }
    }
#endif
}

void ConfigureEnhancements::RetranslateUI() {
    ui->retranslateUi(this);
}

void ConfigureEnhancements::ApplyConfiguration() {
    ConfigurationShared::ApplyPerGameSetting(&Settings::values.resolution_factor,
                                             ui->resolution_factor_combobox);
    ConfigurationShared::ApplyPerGameSetting(&Settings::values.antialiasing,
                                             ui->antialiasing_combobox);
    Settings::values.render_3d =
        static_cast<Settings::StereoRenderOption>(ui->render_3d_combobox->currentIndex());
    Settings::values.swap_eyes_3d = ui->swap_eyes_3d->isChecked();
    Settings::values.factor_3d = ui->factor_3d->value();
    Settings::values.mono_render_option =
        static_cast<Settings::MonoRenderOption>(ui->mono_rendering_eye->currentIndex());
    if (Settings::values.render_3d.GetValue() == Settings::StereoRenderOption::Anaglyph) {
        Settings::values.anaglyph_shader_name =
            ui->shader_combobox->itemText(ui->shader_combobox->currentIndex()).toStdString();
    } else if (Settings::IsConfiguringGlobal() &&
               Settings::values.render_3d.GetValue() != Settings::StereoRenderOption::Interlaced &&
               Settings::values.render_3d.GetValue() !=
                   Settings::StereoRenderOption::ReverseInterlaced) {
        Settings::values.pp_shader_name =
            ui->shader_combobox->itemText(ui->shader_combobox->currentIndex()).toStdString();
    }
    Settings::values.disable_right_eye_render = ui->disable_right_eye_render->isChecked();

    ConfigurationShared::ApplyPerGameSetting(&Settings::values.filter_mode,
                                             ui->toggle_linear_filter, linear_filter);
    ConfigurationShared::ApplyPerGameSetting(&Settings::values.use_integer_scaling,
                                             ui->use_integer_scaling, use_integer_scaling);
    ConfigurationShared::ApplyPerGameSetting(&Settings::values.enable_metalfx_upscaling,
                                             ui->toggle_metalfx_upscaling,
                                             enable_metalfx_upscaling);
    ConfigurationShared::ApplyPerGameSetting(&Settings::values.texture_filter,
                                             ui->texture_filter_combobox);
    ConfigurationShared::ApplyPerGameSetting(&Settings::values.metal_anisotropic_filtering,
                                             ui->anisotropic_filtering_combobox);
    ConfigurationShared::ApplyPerGameSetting(&Settings::values.dump_textures,
                                             ui->toggle_dump_textures, dump_textures);
    ConfigurationShared::ApplyPerGameSetting(&Settings::values.custom_textures,
                                             ui->toggle_custom_textures, custom_textures);
    ConfigurationShared::ApplyPerGameSetting(&Settings::values.preload_textures,
                                             ui->toggle_preload_textures, preload_textures);
    ConfigurationShared::ApplyPerGameSetting(&Settings::values.async_custom_loading,
                                             ui->toggle_async_custom_loading, async_custom_loading);
    ConfigurationShared::ApplyPerGameSetting(&Settings::values.disable_right_eye_render,
                                             ui->disable_right_eye_render,
                                             disable_right_eye_render);
}

void ConfigureEnhancements::SetupPerGameUI() {
    // Block the global settings if a game is currently running that overrides them
    if (Settings::IsConfiguringGlobal()) {
        ui->widget_resolution->setEnabled(Settings::values.resolution_factor.UsingGlobal());
        ui->widget_antialiasing->setEnabled(Settings::values.antialiasing.UsingGlobal());
        ui->widget_texture_filter->setEnabled(Settings::values.texture_filter.UsingGlobal());
        ui->toggle_linear_filter->setEnabled(Settings::values.filter_mode.UsingGlobal());
        ui->use_integer_scaling->setEnabled(Settings::values.use_integer_scaling.UsingGlobal());
        ui->widget_anisotropic_filtering->setEnabled(
            Settings::values.metal_anisotropic_filtering.UsingGlobal());
        UpdateMetalControlsState();
        ui->toggle_dump_textures->setEnabled(Settings::values.dump_textures.UsingGlobal());
        ui->toggle_custom_textures->setEnabled(Settings::values.custom_textures.UsingGlobal());
        ui->toggle_preload_textures->setEnabled(Settings::values.preload_textures.UsingGlobal());
        ui->toggle_async_custom_loading->setEnabled(
            Settings::values.async_custom_loading.UsingGlobal());
        ui->disable_right_eye_render->setEnabled(
            Settings::values.disable_right_eye_render.UsingGlobal());
        return;
    }

    ui->render_3d_combobox->setEnabled(false);
    ui->factor_3d->setEnabled(false);
    ui->mono_rendering_eye->setEnabled(false);

    ui->widget_shader->setVisible(false);

    ConfigurationShared::SetColoredTristate(ui->toggle_linear_filter, Settings::values.filter_mode,
                                            linear_filter);
    ConfigurationShared::SetColoredTristate(
        ui->use_integer_scaling, Settings::values.use_integer_scaling, use_integer_scaling);
    ConfigurationShared::SetColoredTristate(ui->toggle_metalfx_upscaling,
                                            Settings::values.enable_metalfx_upscaling,
                                            enable_metalfx_upscaling);
    ConfigurationShared::SetColoredTristate(ui->toggle_dump_textures,
                                            Settings::values.dump_textures, dump_textures);
    ConfigurationShared::SetColoredTristate(ui->toggle_custom_textures,
                                            Settings::values.custom_textures, custom_textures);
    ConfigurationShared::SetColoredTristate(ui->toggle_preload_textures,
                                            Settings::values.preload_textures, preload_textures);
    ConfigurationShared::SetColoredTristate(ui->toggle_async_custom_loading,
                                            Settings::values.async_custom_loading,
                                            async_custom_loading);
    ConfigurationShared::SetColoredTristate(ui->disable_right_eye_render,
                                            Settings::values.disable_right_eye_render,
                                            disable_right_eye_render);

    ConfigurationShared::SetColoredComboBox(
        ui->resolution_factor_combobox, ui->widget_resolution,
        static_cast<int>(Settings::values.resolution_factor.GetValue(true)));

    ConfigurationShared::SetColoredComboBox(
        ui->antialiasing_combobox, ui->widget_antialiasing,
        static_cast<int>(Settings::values.antialiasing.GetValue(true)));

    ConfigurationShared::SetColoredComboBox(
        ui->texture_filter_combobox, ui->widget_texture_filter,
        static_cast<int>(Settings::values.texture_filter.GetValue(true)));

    ConfigurationShared::SetColoredComboBox(
        ui->anisotropic_filtering_combobox, ui->widget_anisotropic_filtering,
        static_cast<int>(Settings::values.metal_anisotropic_filtering.GetValue(true)));
}

void ConfigureEnhancements::OnGraphicsAPIChanged(Settings::GraphicsAPI graphics_api) {
    const bool api_changed = current_graphics_api != graphics_api;
    current_graphics_api = graphics_api;
    const bool hardware_graphics = graphics_api != Settings::GraphicsAPI::Software;
    ui->resolution_factor_combobox->setEnabled(
        hardware_graphics &&
        (!Settings::IsConfiguringGlobal() || Settings::values.resolution_factor.UsingGlobal()));
    ui->antialiasing_combobox->setEnabled(
        hardware_graphics &&
        (!Settings::IsConfiguringGlobal() || Settings::values.antialiasing.UsingGlobal()));
    UpdateMetalControlsState();
    if (api_changed) {
        updateShaders(
            static_cast<Settings::StereoRenderOption>(ui->render_3d_combobox->currentIndex()));
    }
}

void ConfigureEnhancements::UpdateMetalControlsState() {
#ifdef ENABLE_METAL
    const bool is_metal = current_graphics_api == Settings::GraphicsAPI::Metal;
    const bool allow_metalfx_edit =
        !Settings::IsConfiguringGlobal() || Settings::values.enable_metalfx_upscaling.UsingGlobal();
    const bool allow_aniso_edit =
        !Settings::IsConfiguringGlobal() ||
        Settings::values.metal_anisotropic_filtering.UsingGlobal();
    ui->toggle_metalfx_upscaling->setEnabled(is_metal && allow_metalfx_edit);
    ui->anisotropic_filtering_combobox->setEnabled(is_metal && allow_aniso_edit);
#else
    ui->toggle_metalfx_upscaling->setEnabled(false);
    ui->anisotropic_filtering_combobox->setEnabled(false);
#endif
}
