"""Fusion add-in entry point. Installed folder and entry point must share this name."""
import os
import traceback
import adsk.core
from . import command

# Fusion UI identifiers only accept ASCII letters, digits and underscores.
COMMAND_ID = "LighteningLattice_Generate_v1"
PANEL_ID = "LighteningLattice_Panel_v1"
_handlers = []


def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        workspace = ui.workspaces.itemById("FusionSolidEnvironment")
        if not workspace:
            raise RuntimeError("找不到设计工作区。请先打开 Fusion 设计文档。")
        solid_tab = workspace.toolbarTabs.itemById("SolidTab")
        if not solid_tab:
            raise RuntimeError("找不到设计工作区的实体页，无法显示减重生成器入口。")
        definition = ui.commandDefinitions.itemById(COMMAND_ID)
        if not definition:
            resources = os.path.join(os.path.dirname(__file__), "resources")
            definition = ui.commandDefinitions.addButtonDefinition(
                COMMAND_ID, "减重孔生成器", "选择平面、避让区域与晶格，生成可拉伸切除的闭合草图。", resources)
        # Starting again in the same session must not open multiple dialogs.
        for existing in _handlers:
            definition.commandCreated.remove(existing)
        _handlers.clear()
        handler = command.CreatedHandler()
        definition.commandCreated.add(handler)
        _handlers.append(handler)
        # Workspace.toolbarPanels.add defaults to Tools, even for the Design
        # workspace. Create through SolidTab so the visible location is explicit.
        panel = solid_tab.toolbarPanels.itemById(PANEL_ID)
        if not panel:
            legacy = workspace.toolbarPanels.itemById(PANEL_ID)
            if legacy:
                legacy_control = legacy.controls.itemById(COMMAND_ID)
                if legacy_control:
                    legacy_control.deleteMe()
                if legacy.controls.count:
                    raise RuntimeError("旧减重面板中存在其他按钮，请重启 Fusion 后重新运行插件。")
                legacy.deleteMe()
            panel = solid_tab.toolbarPanels.add(PANEL_ID, "减重晶格")
        if not panel:
            raise RuntimeError("无法创建实体页中的减重晶格面板。")
        if not panel.controls.itemById(COMMAND_ID):
            control = panel.controls.addCommand(definition)
            if not control:
                raise RuntimeError("无法创建减重孔生成器按钮。")
            control.isPromoted = True
            control.isPromotedByDefault = True
    except Exception:
        if ui:
            ui.messageBox("减重生成器加载失败：\n" + traceback.format_exc())


def stop(context):
    try:
        command.close_sessions()
        ui = adsk.core.Application.get().userInterface
        workspace = ui.workspaces.itemById("FusionSolidEnvironment")
        panel = workspace.toolbarPanels.itemById(PANEL_ID) if workspace else None
        if panel:
            control = panel.controls.itemById(COMMAND_ID)
            if control:
                control.deleteMe()
            panel.deleteMe()
        definition = ui.commandDefinitions.itemById(COMMAND_ID)
        if definition:
            definition.deleteMe()
        _handlers.clear()
    except Exception:
        adsk.core.Application.get().log(traceback.format_exc())
