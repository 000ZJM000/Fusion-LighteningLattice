"""Native Fusion command dialog and event lifecycle."""
from dataclasses import asdict, fields
import html
import json
import math
from pathlib import Path
import time
import traceback
import adsk.core
import adsk.fusion
from . import fusion_geometry as fg
from . import settings
from .lib.engine import Config, Cancelled, generate, make_domain_full, parse_custom_avoids
from .lib.exporters import write_svg, write_dxf, write_report

PATTERN_CATEGORIES = [
    ("auto", "自动生成（仿生 / 有机 / 口袋）"),
    ("fixed", "固定图形（规则 / 艺术晶格）"),
    ("manual", "手动画线（自定义梁）"),
]
AUTO_PATTERNS = [
    ("branching", "仿生分枝（梁中生长 T 型）"),
    ("voronoi", "Voronoi 有机晶格"),
    ("pocket", "骨架大口袋（单大孔）"),
]
FIXED_PATTERNS = [
    ("hex", "六边形蜂窝"),
    ("isogrid", "航天等网格（六角+三角）"),
    ("triangle", "等边三角形"),
    ("square", "正方格"),
    ("diamond", "菱形格"),
    ("circle", "交错圆孔"),
    ("slot", "圆头长孔"),
    ("chevron", "流线人字纹（箭羽格）"),
    ("cairo", "开罗五边形（艺术晶格）"),
    ("wave", "波浪流形（仿生曲线）"),
    ("radial_web", "放射蛛网（涡轮风格）"),
]
MANUAL_PATTERNS = [
    ("custom", "自定义梁（按草图画线生成）"),
]
PATTERNS = AUTO_PATTERNS + FIXED_PATTERNS + MANUAL_PATTERNS
PATTERN_TO_CATEGORY = (
    {k: "auto" for k, _ in AUTO_PATTERNS}
    | {k: "fixed" for k, _ in FIXED_PATTERNS}
    | {k: "manual" for k, _ in MANUAL_PATTERNS}
)
CORNER_STYLES = [("fillet", "真实圆角（圆弧）"), ("chamfer", "直线倒角（斜角）"),
                 ("none", "无倒角（尖角）")]
GRADIENTS = [("none", "均匀"), ("x", "沿 X：小孔 → 大孔"), ("y", "沿 Y：小孔 → 大孔"),
             ("radial", "中心小孔 → 边缘大孔"), ("attractor", "吸引点附近小孔")]
OUTPUTS = [("sketch", "仅生成闭合草图"), ("through", "草图 + 贯穿切除（双向/单向）"),
           ("blind", "草图 + 指定深度切除")]
CUSTOM_AVOID_SHAPES = [("circle", "圆形避让区"), ("rect", "矩形避让区")]
LENGTHS = {"pitch", "web", "border", "hole_margin", "avoid_margin", "avoid_curve_margin",
           "point_radius", "rib_width", "override_width", "divider_width", "truss_width",
           "offset_x", "offset_y", "fillet", "min_width", "tolerance",
           "attractor_radius", "reinforcement", "reinforcement_distance"}
SELECTION_KEYS = ("dividers", "avoid", "avoid_curves", "avoid_points",
                  "ribs", "overrides", "seeds", "attractors")
_DOMAIN_KEYS = ("border", "hole_margin", "avoid_margin", "avoid_curve_margin", "point_radius",
                "rib_width", "override_width", "divider_width", "tolerance",
                "optimal_truss", "truss_width",
                "ignore_construction", "protect_holes", "fill_closed_avoid_curves",
                "custom_avoids")
_sessions = []


def log(message):
    try:
        adsk.core.Application.get().log(str(message))
    except Exception:
        pass


def _fmt_num(value):
    text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return text if text and text != "-0" else "0"


class CommandHandler(adsk.core.CommandEventHandler):
    def __init__(self, callback):
        super().__init__()
        self.callback = callback

    def notify(self, args):
        self.callback(args)


class InputHandler(adsk.core.InputChangedEventHandler):
    def __init__(self, callback):
        super().__init__()
        self.callback = callback

    def notify(self, args):
        self.callback(args)


class ValidateHandler(adsk.core.ValidateInputsEventHandler):
    def __init__(self, callback):
        super().__init__()
        self.callback = callback

    def notify(self, args):
        self.callback(args)


class Session:
    def __init__(self, command):
        self.app = adsk.core.Application.get()
        self.ui = self.app.userInterface
        self.design = adsk.fusion.Design.cast(self.app.activeProduct)
        if not self.design:
            raise ValueError("请先打开 Fusion 的设计文档。")
        if adsk.fusion.Sketch.cast(getattr(self.app, "activeEditObject", None)):
            raise ValueError("请先点击“完成草图”，退出草图编辑后，再选择要开孔的实体平面。")
        self.command = command
        self.inputs = {}
        self.handlers = []
        self.preview_group = None
        self.selection_revision = 0
        self.scene_cache_key = None
        self.scene_cache = None
        self.domain_cache_key = None
        self.domain_cache = None
        self.cache_key = None
        self.cache = None
        self.busy = False
        self.loading = False
        self.snapshot = None
        self.snapshot_face = None
        self.snapshot_sketch = None
        self.loaded_source_tokens = {}
        self.custom_avoids_data = []
        self.create_dialog(settings.load_settings())
        self.listen(command.inputChanged, InputHandler(self.changed))
        self.listen(command.validateInputs, ValidateHandler(self.validate))
        self.listen(command.executePreview, CommandHandler(self.preview))
        self.listen(command.execute, CommandHandler(self.execute))
        self.listen(command.destroy, CommandHandler(self.destroy))
        command.setDialogInitialSize(490, 760)
        command.setDialogMinimumSize(430, 560)
        command.okButtonText = "生成"
        _sessions.append(self)

    def listen(self, event, handler):
        event.add(handler)
        self.handlers.append(handler)

    def register(self, item, tooltip=""):
        self.inputs[item.id] = item
        if tooltip:
            item.tooltip = tooltip
        return item

    def text(self, parent, key, text, rows=2):
        return self.register(parent.addTextBoxCommandInput(key, "", text, rows, True))

    def select(self, parent, key, label, filters, required=False, maximum=0, tooltip=""):
        item = self.register(parent.addSelectionInput(key, label, tooltip or label), tooltip)
        for selection_filter in filters:
            item.addSelectionFilter(selection_filter)
        item.setSelectionLimits(1 if required else 0, maximum)
        return item

    def boolean(self, parent, key, label, value, tooltip=""):
        return self.register(parent.addBoolValueInput(key, label, True, "", value), tooltip)

    def button(self, parent, key, label):
        resources = str(Path(__file__).resolve().parent / "resources")
        item = self.register(parent.addBoolValueInput(key, label, False, resources, False))
        item.text = label
        return item

    def value(self, parent, key, label, units, value, tooltip=""):
        expression = f"{_fmt_num(value)} {units}" if units else _fmt_num(value)
        return self.register(parent.addValueInput(key, label, units,
                                                  adsk.core.ValueInput.createByString(expression)), tooltip)

    def dropdown(self, parent, key, label, options, selected):
        item = self.register(parent.addDropDownCommandInput(key, label,
                            adsk.core.DropDownStyles.TextListDropDownStyle))
        for value, name in options:
            item.listItems.add(name, value == selected, "")
        return item

    def refresh_custom_avoids_ui(self):
        box = self.inputs.get("custom_avoids_list")
        if not box:
            return
        if not self.custom_avoids_data:
            box.formattedText = "<i>未添加自定义避让区（可在上方按参数添加）。</i>"
            return
        lines = []
        for idx, item in enumerate(self.custom_avoids_data, 1):
            if item["shape"] == "circle":
                lines.append(f"{idx}. 圆 中心({_fmt_num(item['x'])}, {_fmt_num(item['y'])}) "
                             f"R={_fmt_num(item['w'])} mm  延展={_fmt_num(item['margin'])} mm")
            else:
                lines.append(f"{idx}. 矩形 中心({_fmt_num(item['x'])}, {_fmt_num(item['y'])}) "
                             f"{_fmt_num(item['w'])}×{_fmt_num(item['h'])} mm  延展={_fmt_num(item['margin'])} mm")
        box.formattedText = "<br>".join(lines)

    def create_dialog(self, c):
        root = self.command.commandInputs
        basic = root.addTabCommandInput("basic_tab", "晶格").children
        protect = root.addTabCommandInput("protect_tab", "避让 / 加强").children
        advanced = root.addTabCommandInput("advanced_tab", "渐变 / 质量").children
        output = root.addTabCommandInput("output_tab", "输出 / 复用").children

        self.text(basic, "intro", "<b>减重孔生成器</b>　选择平面 → 选择生成模式与晶格 → 调整避让与参数 → 生成", 2)
        self.select(basic, "face", "目标平面", ["PlanarFaces"], True, 1,
                    "仅支持平面；现有内孔自动保护。装配体中的平面也可选择。")
        init_cat = PATTERN_TO_CATEGORY.get(c.pattern, "auto")
        init_auto = c.pattern if init_cat == "auto" else "branching"
        init_fixed = c.pattern if init_cat == "fixed" else "hex"
        self.dropdown(basic, "pattern_category", "生成模式", PATTERN_CATEGORIES, init_cat)
        self.dropdown(basic, "pattern_auto", "自动晶格类型", AUTO_PATTERNS, init_auto)
        self.dropdown(basic, "pattern_fixed", "固定图形类型", FIXED_PATTERNS, init_fixed)
        self.select(basic, "dividers", "自定义梁（草图线/边线）", ["SketchCurves", "Edges"],
                    tooltip="选择自己在面上绘制的草图线或边线，直接按所画梁线分格并自动倒角。")
        self.value(basic, "divider_width", "自定义梁宽度", "mm", c.divider_width,
                   "沿用户绘制的自定义梁中心线保留的实体筋宽。")
        self.value(basic, "pitch", "单元间距", "mm", c.pitch)
        self.value(basic, "density", "密度倍率", "", c.density,
                   "1 为原间距；2 表示单位面积约两倍单元数。实际间距 = 单元间距 / √倍率。")
        self.value(basic, "web", "最小枝条厚度", "mm", c.web,
                   "相邻孔间的最小保留材料宽度。渐变与目标开孔率只会增加此宽度。")
        self.register(basic.addIntegerSpinnerCommandInput("seed", "随机种子", 0, 2147483647, 1, c.seed))
        self.value(basic, "border", "外框保留宽度", "mm", c.border)
        self.value(basic, "hole_margin", "现有内孔保护宽度", "mm", c.hole_margin)
        self.dropdown(basic, "corner_style", "转角倒角方式", CORNER_STYLES, c.corner_style)
        self.value(basic, "fillet", "圆角半径 / 倒角尺寸", "mm", c.fillet,
                   "真实圆角直接生成原生圆弧（SketchArc）；直线倒角生成斜角。CNC 可填刀具半径。")
        self.value(basic, "angle", "晶格旋转", "deg", c.angle)
        self.value(basic, "offset_x", "X 平移", "mm", c.offset_x)
        self.value(basic, "offset_y", "Y 平移", "mm", c.offset_y)
        self.boolean(basic, "partial", "裁切边界处的部分单元", c.partial,
                     "关闭时，只保留完整落在可用区域内的孔。")

        self.text(protect, "protect_help", "所有输入应与目标面共面。闭合区域可选草图轮廓或闭合曲线；也可在下方按坐标尺寸自定义避让区。", 3)
        self.boolean(protect, "protect_holes", "自动保护现有内孔", c.protect_holes,
                     "关闭后不再为目标面上已有的安装孔保留额外保护环。")
        self.select(protect, "avoid", "避让区域", ["PlanarFaces", "Profiles"], tooltip="可多选共面面、草图闭合区域。")
        self.select(protect, "avoid_curves", "曲线避让", ["Edges", "SketchCurves"],
                    tooltip="支持直线、圆和样条；闭合曲线可按填充区域保护。")
        self.boolean(protect, "fill_closed_avoid_curves", "闭合避让曲线按填充区域保护",
                     c.fill_closed_avoid_curves,
                     "开启时，闭合圆/矩形等曲线内部整个填充并按延展外扩；关闭时仅沿曲线两侧保留带宽。")
        self.value(protect, "avoid_margin", "面/闭合区/点避让延展", "mm", c.avoid_margin)
        self.value(protect, "avoid_curve_margin", "曲线避让单侧宽度", "mm", c.avoid_curve_margin,
                   "开放曲线（或关闭闭合填充时）两侧各保留的保护带宽度。")
        self.select(protect, "avoid_points", "点避让", ["Vertices", "SketchPoints"])
        self.value(protect, "point_radius", "点保护基础半径", "mm", c.point_radius,
                   "最终点保护半径 = 基础半径 + 避让区域延展。")
        self.select(protect, "ribs", "加强筋路径", ["Edges", "SketchCurves"],
                    tooltip="沿选择的路径保留加强筋，支持圆形筋、样条及多条交叉筋。")
        self.value(protect, "rib_width", "加强筋厚度", "mm", c.rib_width)
        self.select(protect, "overrides", "局部加厚路径", ["Edges", "SketchCurves"])
        self.value(protect, "override_width", "局部路径保留总宽", "mm", c.override_width,
                   "曲线两侧各保留总宽的一半。可选择边框边线作局部边框加厚。")
        self.boolean(protect, "ignore_construction", "忽略加强筋/分割线中的构造线", c.ignore_construction)
        self.boolean(protect, "bridge_islands", "保护岛自动连接外框", c.bridge_islands,
                     "将孔保护环和避让区域用最短连接筋接到外边框，减少切除后悬空岛。")
        self.boolean(protect, "optimal_truss", "力学节点吸引（孔洞/避让区融入晶格节点）", c.optimal_truss,
                     "将小孔/避让区吸引为晶格拓扑交汇节点，大避让区分散为多向周边节点，使筋条自然汇聚受力，而非生硬叠加连线。")
        self.value(protect, "truss_width", "节点主承力筋宽", "mm", c.truss_width,
                   "与孔洞/避让区直接相连的主承力筋条宽度；会自动与孔位保护环及圆角平滑融合。")

        self.dropdown(protect, "custom_avoid_shape", "自定义避让区形状", CUSTOM_AVOID_SHAPES, "circle")
        self.value(protect, "custom_avoid_x", "自定义中心 X（相对面中心）", "mm", 0.0)
        self.value(protect, "custom_avoid_y", "自定义中心 Y（相对面中心）", "mm", 0.0)
        self.value(protect, "custom_avoid_w", "半径 / 矩形宽度", "mm", 10.0)
        self.value(protect, "custom_avoid_h", "矩形高度", "mm", 10.0)
        self.value(protect, "custom_avoid_margin", "该避让区延展", "mm", 2.0)
        self.button(protect, "add_custom_avoid", "添加自定义避让区")
        self.button(protect, "undo_custom_avoid", "删除最后一个避让区")
        self.button(protect, "clear_custom_avoids", "清空自定义避让区")
        self.text(protect, "custom_avoids_list", "", 3)

        self.dropdown(advanced, "gradient", "孔尺度渐变", GRADIENTS, c.gradient)
        self.value(advanced, "gradient_strength", "渐变强度（0–0.95）", "", c.gradient_strength)
        self.select(advanced, "attractors", "渐变吸引点", ["Vertices", "SketchPoints"])
        self.value(advanced, "attractor_radius", "吸引点影响半径", "mm", c.attractor_radius)
        self.value(advanced, "reinforcement", "避让附近额外枝条厚度", "mm", c.reinforcement,
                   "在保护区附近增加枝条厚度，并按距离平滑衰减；0 为关闭。")
        self.value(advanced, "reinforcement_distance", "加厚衰减距离", "mm", c.reinforcement_distance)
        self.value(advanced, "target_open", "目标开孔率 %（0 关闭）", "", c.target_open,
                   "在固定单元间距与最小枝条限制内调整孔尺度；不可达时显示实际可达上限。")
        self.value(advanced, "min_width", "最小孔宽过滤", "mm", c.min_width)
        self.value(advanced, "min_area", "最小孔面积（mm²）", "", c.min_area)
        self.value(advanced, "tolerance", "曲线公差", "mm", c.tolerance,
                   "边界离散精度；内核额外保留 3 倍公差安全余量。过小会增加草图复杂度。")
        self.value(advanced, "aspect", "长孔长宽比", "", c.aspect)
        self.register(advanced.addIntegerSpinnerCommandInput("relaxation", "Voronoi 松弛次数", 0, 4, 1, c.relaxation))
        self.select(advanced, "seeds", "自定义 Voronoi 站点", ["Vertices", "SketchPoints"],
                    tooltip="不选时按随机种子自动生成；选择时至少两个不同点，站点坐标保持不动。")
        self.register(advanced.addIntegerSpinnerCommandInput("max_cells", "单元数量上限", 100, 10000, 100, c.max_cells))

        self.dropdown(output, "output", "生成方式", OUTPUTS, "sketch")
        self.value(output, "depth", "切除深度", "mm", 3)
        self.boolean(output, "flip", "反转指定深度切除方向", False)
        self.boolean(output, "smooth", "生成真实圆弧 / 整圆", True,
                     "使用真实圆弧与圆实体写入草图。关闭后全部输出直线段。")
        self.boolean(output, "lock_sketch", "锁定草图曲线（大量孔建议关闭以提速）", c.lock_sketch,
                     "关闭可显著加快 Fusion 草图求解速度；需要防止意外拖动时再开启。")
        self.register(output.addStringValueInput("name", "草图名称", "减重晶格"))
        self.boolean(output, "export_dxf", "生成后导出 DXF", False)
        self.boolean(output, "export_svg", "生成后导出 SVG", False)
        self.boolean(output, "export_report", "生成后导出参数 / 统计 JSON", False)
        self.select(output, "recipe", "读取已有减重草图", ["Sketches"], maximum=1,
                    tooltip="选择本插件草图后点击读取；调整参数后生成一个新版本。旧草图与下游特征保留。")
        self.button(output, "load_recipe", "读取草图参数与源选择")
        self.button(output, "detach_snapshot", "清除已读取的几何快照")
        self.button(output, "import_preset", "导入 JSON 参数预设")
        self.button(output, "export_preset", "保存 JSON 参数预设")
        self.text(output, "reuse_help", "草图内保存参数及几何快照。读取后生成新版本；修改源模型后请重新选择目标面与避让，重新采样。", 3)

        self.boolean(root, "auto_preview", "自动线框预览", True,
                     "复杂晶格建议关闭，完成参数设置后按“刷新预览”。预览不写入草图。")
        self.button(root, "refresh", "刷新预览 / 计算开孔率")
        self.text(root, "stats", "选择一个平面开始。", 5)

        self.custom_avoids_data = parse_custom_avoids(c.custom_avoids)
        self.refresh_custom_avoids_ui()
        self.toggle_inputs()

    def choice(self, key, options):
        return options[self.inputs[key].selectedItem.index][0]

    def current_category(self):
        return self.choice("pattern_category", PATTERN_CATEGORIES)

    def current_pattern(self):
        category = self.current_category()
        if category == "auto":
            return self.choice("pattern_auto", AUTO_PATTERNS)
        if category == "fixed":
            return self.choice("pattern_fixed", FIXED_PATTERNS)
        return "custom"

    def select_pattern(self, pattern):
        category = PATTERN_TO_CATEGORY.get(pattern, "auto")
        cat_item = self.inputs["pattern_category"]
        cat_idx = next(i for i, p in enumerate(PATTERN_CATEGORIES) if p[0] == category)
        cat_item.listItems.item(cat_idx).isSelected = True
        if category == "auto":
            idx = next(i for i, p in enumerate(AUTO_PATTERNS) if p[0] == pattern)
            self.inputs["pattern_auto"].listItems.item(idx).isSelected = True
        elif category == "fixed":
            idx = next(i for i, p in enumerate(FIXED_PATTERNS) if p[0] == pattern)
            self.inputs["pattern_fixed"].listItems.item(idx).isSelected = True

    def read_config(self):
        values = {}
        for f in fields(Config):
            key = f.name
            if key == "custom_avoids":
                values[key] = (json.dumps(self.custom_avoids_data, ensure_ascii=False)
                               if self.custom_avoids_data else "")
                continue
            if key == "pattern":
                values[key] = self.current_pattern()
                continue
            item = self.inputs[key]
            if key == "corner_style":
                value = self.choice(key, CORNER_STYLES)
            elif key == "gradient":
                value = self.choice(key, GRADIENTS)
            else:
                value = item.value
                if key in LENGTHS:
                    value = round(value * 10.0, 6)
                elif key == "angle":
                    value = round(value * 180.0 / math.pi, 6)
                elif isinstance(value, float):
                    value = round(value, 6)
            values[key] = value
        config = Config(**values)
        config.validate()
        return config

    def apply_config(self, config):
        self.loading = True
        try:
            for key, value in asdict(config).items():
                if key == "custom_avoids":
                    self.custom_avoids_data = parse_custom_avoids(value)
                    self.refresh_custom_avoids_ui()
                    continue
                if key == "pattern":
                    self.select_pattern(value)
                    continue
                item = self.inputs[key]
                if key in ("corner_style", "gradient"):
                    options = CORNER_STYLES if key == "corner_style" else GRADIENTS
                    item.listItems.item(next(i for i, p in enumerate(options) if p[0] == value)).isSelected = True
                elif key in LENGTHS:
                    item.expression = f"{_fmt_num(value)} mm"
                elif key == "angle":
                    item.expression = f"{_fmt_num(value)} deg"
                elif isinstance(value, (bool, int)):
                    item.value = value
                else:
                    item.expression = _fmt_num(value)
        finally:
            self.loading = False
        self.invalidate()
        self.toggle_inputs()

    def selections(self):
        data = {key: [self.inputs[key].selection(i).entity
                      for i in range(self.inputs[key].selectionCount)] for key in SELECTION_KEYS}
        if self.current_pattern() != "custom":
            data["dividers"] = []
        return data

    def status(self, message):
        self.inputs["stats"].formattedText = message

    def clear_preview(self):
        if self.preview_group:
            try:
                if self.preview_group.isValid:
                    self.preview_group.deleteMe()
            except RuntimeError:
                pass
            self.preview_group = None

    def invalidate(self, selection_changed=False):
        self.cache_key = None
        self.cache = None
        if selection_changed:
            self.selection_revision += 1
            self.scene_cache_key = None
            self.scene_cache = None
            self.domain_cache_key = None
            self.domain_cache = None
        self.clear_preview()

    def toggle_inputs(self):
        cat = self.current_category()
        pattern = self.current_pattern()
        gradient = self.choice("gradient", GRADIENTS)
        corner_style = self.choice("corner_style", CORNER_STYLES)
        blind = self.choice("output", OUTPUTS) == "blind"

        def _show(key, active):
            item = self.inputs[key]
            item.isVisible = active
            item.isEnabled = active

        _show("pattern_auto", cat == "auto")
        _show("pattern_fixed", cat == "fixed")
        _show("dividers", cat == "manual")
        _show("divider_width", cat == "manual")
        _show("pitch", pattern not in ("pocket", "custom"))
        _show("density", pattern not in ("pocket", "custom"))
        _show("web", pattern != "custom")
        _show("seed", pattern in ("branching", "voronoi"))
        _show("angle", pattern not in ("pocket", "custom", "voronoi"))
        _show("offset_x", pattern not in ("pocket", "custom", "voronoi", "branching"))
        _show("offset_y", pattern not in ("pocket", "custom", "voronoi", "branching"))
        _show("partial", pattern not in ("pocket", "custom", "branching"))
        _show("fillet", corner_style != "none")
        _show("hole_margin", bool(self.inputs["protect_holes"].value))
        _show("truss_width", bool(self.inputs["optimal_truss"].value))
        _show("relaxation", pattern == "voronoi")
        _show("seeds", pattern == "voronoi")
        _show("aspect", pattern == "slot")
        _show("attractors", gradient == "attractor")
        _show("attractor_radius", gradient == "attractor")
        _show("gradient_strength", gradient != "none")
        _show("custom_avoid_h", self.choice("custom_avoid_shape", CUSTOM_AVOID_SHAPES) == "rect")
        _show("depth", blind)
        _show("flip", blind)

    def file_dialog(self, save, title, extension, filename=""):
        dialog = self.ui.createFileDialog()
        dialog.title = title
        dialog.filter = f"{extension.upper()} (*.{extension})"
        dialog.initialFilename = filename
        result = dialog.showSave() if save else dialog.showOpen()
        if result != adsk.core.DialogResults.DialogOK:
            return None
        path = Path(dialog.filename)
        if save and path.suffix.lower() != "." + extension:
            path = path.with_suffix("." + extension)
        return str(path)

    def load_recipe(self):
        if not self.inputs["recipe"].selectionCount:
            raise ValueError("先选择一个由减重生成器创建的草图。")
        sketch = self.inputs["recipe"].selection(0).entity
        data = settings.recipe_from_sketch(sketch)
        config = settings.config_from_dict(data["config"])
        faces = self.design.findEntityByToken(data["face_token"])
        face = next((adsk.fusion.BRepFace.cast(item) for item in faces
                     if adsk.fusion.BRepFace.cast(item)), None)
        if not face:
            raise ValueError("原目标面已经丢失。请清除快照并重新选择面和避让区域。")
        self.loading = True
        missing = []
        try:
            self.inputs["face"].clearSelection()
            self.inputs["face"].addSelection(face)
            for key in SELECTION_KEYS:
                self.inputs[key].clearSelection()
                for token in data.get("sources", {}).get(key, []):
                    entities = self.design.findEntityByToken(token) if token else []
                    if not entities or not self.inputs[key].addSelection(entities[0]):
                        missing.append(key)
            snap_data = data.get("scene_snapshot")
            self.snapshot = settings.scene_from_dict(snap_data) if snap_data else None
            self.snapshot_face = face if self.snapshot else None
            self.snapshot_sketch = sketch if self.snapshot else None
            self.loaded_source_tokens = data.get("sources", {})
        finally:
            self.loading = False
        self.invalidate(selection_changed=True)
        self.apply_config(config)
        self.status("已读取参数与<b>几何快照</b>，本次会生成新草图版本。"
                    "源几何若有修改，点击清除快照后重新选择。" +
                    (" 部分源选择已丢失，仍可用保存的快照生成。" if missing else ""))

    def _add_custom_avoid(self):
        shape = self.choice("custom_avoid_shape", CUSTOM_AVOID_SHAPES)
        x = round(self.inputs["custom_avoid_x"].value * 10.0, 4)
        y = round(self.inputs["custom_avoid_y"].value * 10.0, 4)
        w = round(self.inputs["custom_avoid_w"].value * 10.0, 4)
        h = round(self.inputs["custom_avoid_h"].value * 10.0, 4)
        margin = round(self.inputs["custom_avoid_margin"].value * 10.0, 4)
        if w <= 0 or (shape == "rect" and h <= 0):
            raise ValueError("自定义避让区的半径/宽度/高度必须大于 0。")
        if margin < 0:
            raise ValueError("自定义避让区延展不能为负数。")
        entry = {"shape": shape, "x": x, "y": y, "w": w, "h": h if shape == "rect" else w, "margin": margin}
        self.custom_avoids_data.append(entry)
        self.refresh_custom_avoids_ui()
        self.invalidate()

    def changed(self, args):
        if self.loading or self.busy:
            return
        key = args.input.id
        try:
            if key == "load_recipe":
                self.load_recipe()
                return
            if key == "detach_snapshot":
                self.snapshot = self.snapshot_face = self.snapshot_sketch = None
                self.invalidate(selection_changed=True)
                self.status("已清除几何快照，将按当前选择重新采样。")
                return
            if key == "add_custom_avoid":
                self._add_custom_avoid()
                return
            if key == "undo_custom_avoid":
                if self.custom_avoids_data:
                    self.custom_avoids_data.pop()
                    self.refresh_custom_avoids_ui()
                    self.invalidate()
                return
            if key == "clear_custom_avoids":
                if self.custom_avoids_data:
                    self.custom_avoids_data.clear()
                    self.refresh_custom_avoids_ui()
                    self.invalidate()
                return
            if key == "custom_avoid_shape":
                self.toggle_inputs()
                return
            if key == "import_preset":
                path = self.file_dialog(False, "导入晶格参数", "json")
                if path:
                    self.apply_config(settings.load_preset(path))
                return
            if key == "export_preset":
                config = self.read_config()
                path = self.file_dialog(True, "保存晶格参数", "json", "lattice-preset.json")
                if path:
                    settings.save_preset(path, config)
                    self.status("参数预设已保存。")
                return
            if key == "refresh":
                self.invalidate()
                self.compute_preview(force=True)
                return
            if key == "auto_preview":
                if not self.inputs[key].value:
                    self.clear_preview()
                    return
            elif key in ("face",) + SELECTION_KEYS:
                if self.snapshot:
                    self.snapshot = self.snapshot_face = self.snapshot_sketch = None
                    self.status("选择已更改，已退出快照模式并重新采样。")
                self.invalidate(selection_changed=True)
                self.toggle_inputs()
                return
            if key in ("pattern_category", "pattern_auto", "pattern_fixed") or key in {f.name for f in fields(Config)}:
                self.invalidate()
            self.toggle_inputs()
        except Exception as exc:
            self.status("<b>输入提示：</b>" + html.escape(str(exc)))
            log(traceback.format_exc())

    def validate(self, args):
        try:
            config = self.read_config()
            valid = self.inputs["face"].selectionCount == 1
            if config.pattern == "custom":
                has_snap_beams = bool(self.snapshot and (getattr(self.snapshot, "dividers", None)
                                                         or getattr(self.snapshot, "ribs", None)))
                has_sel_beams = self.inputs["dividers"].selectionCount > 0 or self.inputs["ribs"].selectionCount > 0
                valid = valid and (has_snap_beams or has_sel_beams)
            if self.choice("gradient", GRADIENTS) == "attractor":
                valid = valid and (bool(self.snapshot and self.snapshot.attractors) or
                                   self.inputs["attractors"].selectionCount > 0)
            if self.choice("output", OUTPUTS) == "blind":
                valid = valid and self.inputs["depth"].value > 0
            args.areInputsValid = valid
        except (ValueError, RuntimeError, AttributeError):
            args.areInputsValid = False

    def calculate(self, cancel=None):
        config = self.read_config()
        if not self.inputs["face"].selectionCount:
            raise ValueError("请选择目标平面。")
        face = self.inputs["face"].selection(0).entity
        cfg_dict = asdict(config)
        key = (self.selection_revision, bool(self.snapshot), json.dumps(cfg_dict, sort_keys=True))
        if self.cache_key == key and self.cache:
            return self.cache

        scene_key = (self.selection_revision, bool(self.snapshot), config.pattern == "custom",
                     config.tolerance, config.ignore_construction)
        if self.scene_cache_key == scene_key and self.scene_cache:
            frame, scene = self.scene_cache
        else:
            if self.snapshot:
                frame = fg.Frame.from_face(face)
                scene = self.snapshot
            else:
                frame, scene = fg.read_scene(face, self.selections(), config)
            self.scene_cache_key = scene_key
            self.scene_cache = (frame, scene)

        domain_key = (scene_key, config.pattern in ("pocket", "custom", "circle", "slot"),
                      tuple(cfg_dict[k] for k in _DOMAIN_KEYS))
        if self.domain_cache_key == domain_key and self.domain_cache:
            domain = self.domain_cache
        else:
            domain = make_domain_full(scene, config)
            self.domain_cache_key = domain_key
            self.domain_cache = domain

        result = generate(scene, config, cancel, cached_domain=domain)
        self.cache = config, face, frame, scene, result
        self.cache_key = key
        return self.cache

    def show_stats(self, result):
        message = (f"<b>{len(result.holes)} 个孔</b>　开孔率 <b>{result.open_percent:.1f}%</b><br>"
                   f"净面面积 {result.face_area:.1f} mm²　切除面积 {result.removed_area:.1f} mm²<br>"
                   f"{result.candidates} 个候选单元　计算 {result.elapsed:.2f} s"
                   + (f"　受力节点 / 传力筋 {len(result.truss_paths)} 组" if getattr(result, "truss_paths", None) else ""))
        if self.snapshot:
            message += "<br>使用已保存的几何快照；修改源模型后需重新采样。"
        for warning in result.warnings:
            message += "<br>" + html.escape(warning)
        self.status(message)

    def compute_preview(self, force=False):
        if self.busy or not self.inputs["face"].selectionCount:
            return
        if not force and not self.inputs["auto_preview"].value:
            return
        self.busy = True
        try:
            _, face, frame, _, result = self.calculate()
            self.clear_preview()
            owner = fg.target_component(self.design, face)
            self.preview_group = fg.show_preview(owner, frame, result)
            self.show_stats(result)
            self.app.activeViewport.refresh()
        except Exception as exc:
            self.clear_preview()
            self.status("<b>预览提示：</b>" + html.escape(str(exc)))
            log(traceback.format_exc())
        finally:
            self.busy = False

    def preview(self, args):
        self.compute_preview()
        # Preview graphics are not sketch output; execute must always run.
        args.isValidResult = False

    def execute(self, args):
        progress = None
        stage = "计算几何"
        try:
            self.clear_preview()
            progress = self.ui.createProgressDialog()
            progress.isCancelButtonShown = True
            progress.show("减重孔生成器", "正在计算并生成闭合轮廓… %p%", 0, 100, 0)
            last_ui = [time.monotonic()]

            def check_cancel(force_events=False):
                now = time.monotonic()
                if force_events or now - last_ui[0] >= 0.15:
                    last_ui[0] = now
                    adsk.doEvents()
                    if progress.wasCancelled:
                        raise Cancelled("用户取消了生成。")

            self.busy = True
            config, face, frame, scene, result = self.calculate(check_cancel)
            progress.progressValue = 20

            def update(index, count):
                now = time.monotonic()
                if now - last_ui[0] >= 0.15 or index + 1 == count:
                    progress.progressValue = 20 + int(70 * index / max(1, count))
                    check_cancel(force_events=True)

            stage = "生成草图"
            name = self.inputs["name"].value.strip() or "减重晶格"
            sketch = fg.write_sketch(self.design, face, frame, result, config, name,
                                     self.inputs["smooth"].value, update)
            settings.attach_recipe(sketch, face, config, scene, self.selections())
            mode = self.choice("output", OUTPUTS)
            if mode != "sketch":
                stage = "拉伸切除"
                fg.cut_sketch(self.design, sketch, face.body, frame, result, mode,
                              self.inputs["depth"].value * 10, self.inputs["flip"].value, face)
            progress.progressValue = 100
            progress.hide()
            progress = None
            try:
                settings.save_settings(config)
            except OSError as exc:
                log(f"Preference save failed: {exc}")
            exports = [("export_dxf", "dxf", write_dxf), ("export_svg", "svg", write_svg),
                       ("export_report", "json", write_report)]
            for key, extension, writer in exports:
                if self.inputs[key].value:
                    path = self.file_dialog(True, f"导出 {extension.upper()}", extension,
                                            "lightening-lattice." + extension)
                    if path:
                        try:
                            writer(path, result, config)
                        except OSError as exc:
                            self.ui.messageBox(f"草图已生成，但导出失败：{exc}", "减重孔生成器")
            if result.warnings:
                self.ui.messageBox("生成完成。\n\n" + "\n".join(result.warnings), "减重孔生成器")
        except Exception as exc:
            tb = traceback.format_exc()
            settings.write_error_log(f"[{stage}] {exc}\n\n{tb}")
            args.executeFailed = True
            args.executeFailedMessage = f"[{stage}] {exc}"
            log(tb)
        finally:
            self.busy = False
            if progress:
                progress.hide()

    def destroy(self, args):
        self.clear_preview()
        if self in _sessions:
            _sessions.remove(self)
        self.handlers.clear()


class CreatedHandler(adsk.core.CommandCreatedEventHandler):
    def notify(self, args):
        try:
            Session(args.command)
        except Exception as exc:
            tb = traceback.format_exc()
            settings.write_error_log(tb)
            log(tb)
            adsk.core.Application.get().userInterface.messageBox(str(exc), "减重孔生成器")


def close_sessions():
    for session in list(_sessions):
        session.clear_preview()
    _sessions.clear()
