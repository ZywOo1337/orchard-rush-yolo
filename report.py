"""Build the Chinese lab report from the recorded experiment files."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
CLASSES = {'apple': '苹果', 'orange': '橙子', 'lemon': '柠檬', 'kiwi': '猕猴桃',
           'watermelon': '西瓜', 'bomb': '炸弹'}
LEVELS = {'easy': '简单', 'normal': '普通', 'hard': '困难'}
COLORS = ('#ff777e', '#ffb262', '#fff17e', '#a7df76', '#fa82a6', '#f2a5b9')


def rgb(hex_color):
    return RGBColor.from_string(hex_color)


def style_font(style, size, color='172829', bold=False):
    style.font.name = 'Times New Roman'
    style.font.size = Pt(size)
    style.font.color.rgb = rgb(color)
    style.font.bold = bold
    fonts = style.element.get_or_add_rPr().rFonts
    fonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    for key in ('asciiTheme', 'hAnsiTheme', 'eastAsiaTheme'):
        fonts.attrib.pop(qn(f'w:{key}'), None)


def setup():
    document = Document()
    document.core_properties.title = '基于 YOLO11 的自动切水果实验'
    document.core_properties.subject = '计算机视觉课程期末实验'
    document.core_properties.author = ' '
    section = document.sections[0]
    section.page_width, section.page_height = Mm(210), Mm(297)
    section.left_margin = section.right_margin = Mm(20)
    section.top_margin, section.bottom_margin = Mm(19), Mm(18)

    normal = document.styles['Normal']
    style_font(normal, 11)
    normal.paragraph_format.line_spacing = Pt(16)
    normal.paragraph_format.space_after = Pt(7)
    title = document.styles['Title']
    style_font(title, 25, '142D2D', True)
    title.paragraph_format.line_spacing = Pt(34)
    title.paragraph_format.space_after = Pt(8)
    for border in title.element.xpath('./w:pPr/w:pBdr/w:bottom'):
        border.set(qn('w:val'), 'nil')
    for name, size in (('Heading 1', 16), ('Heading 2', 12)):
        style_font(document.styles[name], size, '234943', True)
        document.styles[name].paragraph_format.line_spacing = Pt(23)
        document.styles[name].paragraph_format.space_before = Pt(13)
        document.styles[name].paragraph_format.space_after = Pt(6)
    for name, size in (('Figure Note', 9), ('Table Text', 10), ('Report Subtitle', 11)):
        style = document.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style_font(style, size, '425657')
        style.paragraph_format.space_after = Pt(5 if name != 'Table Text' else 0)
        style.paragraph_format.line_spacing = Pt(14)

    footer = section.footer.paragraphs[0]
    footer.style = document.styles['Figure Note']
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run('Orchard Rush    /    ')
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    return document


def table(document, headers, rows, widths):
    grid = document.add_table(rows=1, cols=len(headers))
    grid.style = 'Table Grid'
    grid.alignment = WD_TABLE_ALIGNMENT.CENTER
    grid.autofit = False
    borders = OxmlElement('w:tblBorders')
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        rule = OxmlElement(f'w:{edge}')
        rule.set(qn('w:val'), 'single')
        rule.set(qn('w:sz'), '4')
        rule.set(qn('w:color'), 'C7D6D1')
        borders.append(rule)
    grid._tbl.tblPr.append(borders)
    for column, width in zip(grid.columns, widths):
        column.width = Mm(width)
    grid.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for index, values in enumerate([headers, *rows]):
        row = grid.rows[0] if index == 0 else grid.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for column_index, (cell, value, width) in enumerate(zip(row.cells, values, widths)):
            cell.width = Mm(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.style = document.styles['Table Text']
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            if column_index > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(value))
            run.bold = index == 0
            if index == 0 or index % 2 == 0:
                shading = OxmlElement('w:shd')
                shading.set(qn('w:fill'), 'E0EEE6' if index == 0 else 'F5F8F6')
                cell._tc.get_or_add_tcPr().append(shading)
    return grid


def figure(document, path, caption, width=6.65):
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    p = document.add_paragraph(caption, style='Figure Note')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def attachment_link(paragraph, title, url):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT

    rel_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement('w:hyperlink')
    link.set(qn('r:id'), rel_id)
    run = paragraph.add_run(title)
    run.font.color.rgb = rgb('236653')
    run.underline = True
    link.append(run._r)
    paragraph._p.append(link)


def data_examples(folder, output):
    with (folder / 'manifest.csv').open(encoding='utf-8', newline='') as source:
        rows = list(csv.DictReader(source))
    examples = []
    for theme in ('grove', 'dusk', 'lagoon'):
        rows_for_theme = (row for row in rows if row['theme'] == theme and row['split'] == 'train')
        examples.append(max(rows_for_theme, key=lambda row: int(row['objects'])))
    montage = Image.new('RGB', (1296, 275), '#ffffff')
    label_font = ImageFont.truetype('arial.ttf', 20)
    for index, row in enumerate(examples):
        path = folder / row['image']
        labels = folder / 'labels' / row['split'] / (path.stem + '.txt')
        with Image.open(path) as original:
            photo = original.resize((424, 270), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(photo)
        for line in labels.read_text(encoding='ascii').splitlines():
            kind, cx, cy, width, height = line.split()
            cx, cy, width, height = map(float, (cx, cy, width, height))
            points = [int((cx - width / 2) * 424), int((cy - height / 2) * 270),
                      int((cx + width / 2) * 424), int((cy + height / 2) * 270)]
            draw.rectangle(points, outline=COLORS[int(kind)], width=2)
        draw.rectangle((0, 248, 101, 269), fill='#172829')
        draw.text((6, 245), row['theme'].upper(), '#f0f4e5', font=label_font)
        montage.paste(photo, (index * 436, 0))
    montage.save(output)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return [{key.strip(): value for key, value in row.items()} for row in csv.DictReader(source)]


def training_figure(history, output, fallback):
    try:
        import matplotlib
    except ImportError:
        return fallback
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    colors = ('#2e7569', '#b86841', '#6960a7')
    epochs = [int(float(row['epoch'])) for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3), constrained_layout=True)
    for key, shade, line_name in zip(('box_loss', 'cls_loss', 'dfl_loss'), colors,
                                     ('Box', 'Class', 'DFL')):
        axes[0].plot(epochs, [float(row[f'train/{key}']) for row in history],
                     color=shade, label=line_name, linewidth=2)
    for key, shade, line_name in zip(('mAP50(B)', 'mAP50-95(B)'), colors, ('mAP@50', 'mAP@50:95')):
        axes[1].plot(epochs, [float(row[f'metrics/{key}']) for row in history],
                     color=shade, label=line_name, linewidth=2)
    for axis, heading in zip(axes, ('Training loss', 'Validation AP')):
        axis.set_title(heading, loc='left', weight='bold', color='#203e39')
        axis.set_xlabel('Epoch')
        axis.grid(axis='y', linewidth=0.5, alpha=0.28)
        axis.spines[['top', 'right']].set_visible(False)
        axis.legend(loc='best', frameon=False)
    fig.savefig(output, dpi=170)
    plt.close(fig)
    return output


def percent(number):
    return '—' if number is None else f'{number:.2%}'


def summarize_rounds(rounds):
    summaries = {}
    for level in LEVELS:
        for policy in ('direct', 'avoid'):
            matched = [row for row in rounds if row['difficulty'] == level and row['policy'] == policy]
            counts = {key: sum(int(row[key]) for row in matched)
                      for key in ('fruit_spawned', 'fruit_cut', 'fruit_missed', 'bomb_spawned', 'bomb_hit')}
            summaries[(level, policy)] = {
                **counts, 'rounds': len(matched), 'average_score': mean(int(row['score']) for row in matched),
                'median_ms': median(float(row['median_detection_ms']) for row in matched),
            }
    return summaries


def build(args, temp):
    collected = json.loads((args.dataset / 'collection.json').read_text(encoding='utf-8'))
    metrics = json.loads((args.run / 'metrics.json').read_text(encoding='utf-8'))
    history = read_csv(args.run / 'train' / 'results.csv')
    rounds = read_csv(args.benchmark)
    summaries = summarize_rounds(rounds)
    held_out = metrics['test']

    doc = setup()
    doc.add_paragraph('计算机视觉课程期末实验', style='Report Subtitle')
    doc.add_heading('基于 YOLO11 的自动切水果实验', 0)
    doc.add_paragraph('Orchard Rush 原创离线小游戏', style='Report Subtitle')

    doc.add_heading('一、应用场景与实验目标', level=1)
    doc.add_paragraph(
        '游戏随机抛出五种水果和炸弹，玩家按住鼠标左键划过水果得分，误切炸弹扣分。'
        '本实验使用 YOLO11n 从游戏画面检测六类目标，再依据检测框与短时运动估计生成切割轨迹。'
        '系统以水果切中率、漏切率、炸弹误触率和游戏得分衡量自动操作效果。')
    doc.add_paragraph(
        '实验使用 Python 和 Pygame 实现的 Orchard Rush。游戏包含三种背景和三档难度，'
        '支持单机运行和固定随机种子。Plix 网页版作为玩法参考。')

    doc.add_heading('二、数据采集与标注', level=1)
    csv_counts = collected['image_counts']
    human_reviewed = collected.get('manually_confirmed_images') == sum(csv_counts.values())
    status = ('数据已通过人工标注工具逐张确认。' if human_reviewed else
              '当前数据使用按视口裁剪的精灵包围框生成候选标注，尚未完成人工标注。随项目提供人工工具，'
              '可逐图检查、更改类别、补画或删除框，也可在空白模式下从头手工画框。')
    doc.add_paragraph(
        f'从 30 个独立随机种子的游戏回合抽取 {sum(csv_counts.values())} 张画面，每局 12 张，分辨率 848 × 540。'
        f'抽样相邻画面间隔约 1 至 2 秒，覆盖不同背景、位置、大小以及目标重叠和边缘截断。按完整回合分组，'
        f'训练、验证和测试分别为 {csv_counts["train"]}、{csv_counts["val"]}、{csv_counts["test"]} 张。{status}')
    class_counts = collected.get('class_counts') or {}
    rows = [(name, *(class_counts.get(split, {}).get(key, '—') for split in ('train', 'val', 'test')))
            for key, name in CLASSES.items()]
    table(doc, ('类别', '训练框数', '验证框数', '测试框数'), rows, (53, 39, 39, 39))
    sample_path = temp / 'samples.png'
    data_examples(args.dataset, sample_path)
    figure(doc, sample_path, '图 1　三种游戏背景下的训练样例及边界框')
    doc.add_paragraph('YOLO 标注按类别编号、归一化中心坐标、归一化宽度和高度保存，每张图对应一个文本文件。')

    doc.add_page_break()
    doc.add_heading('三、模型微调与检测性能', level=1)
    params = metrics['parameters']
    doc.add_paragraph(
        f'使用 {metrics["model"]} 预训练权重初始化检测模型。训练输入为 {params["imgsz"]} 像素，'
        f'批大小 {params["batch"]}，设定 {params["epochs"]} 轮，实际完成 {len(history)} 轮，'
        f'随机种子为 {params["seed"]}。训练环境使用 {args.hardware}、'
        f'PyTorch {metrics["torch"]} 和 Ultralytics {metrics["ultralytics"]}。')
    doc.add_paragraph(
        '训练时启用 HSV 抖动、水平翻转和 Mosaic 增强，最后若干轮关闭 Mosaic。'
        '以验证集表现选择最佳权重，在保留的测试集上计算 Precision、Recall、mAP@50 和 mAP@50:95。')
    rows = [(name, percent(metrics[split]['precision']), percent(metrics[split]['recall']),
             percent(metrics[split]['map50']), percent(metrics[split]['map50_95']))
            for split, name in (('val', '验证集'), ('test', '测试集'))]
    table(doc, ('数据', 'Precision', 'Recall', 'mAP@50', 'mAP@50:95'), rows, (30, 35, 35, 35, 35))
    curves = args.curves or training_figure(history, temp / 'history.png', args.run / 'train' / 'results.png')
    figure(doc, curves, '图 2　训练损失与验证集平均精度')
    rows = [(CLASSES[key], percent(values['precision']), percent(values['recall']),
             percent(values['map50']), percent(values['map50_95']))
            for key, values in held_out['per_class'].items()]
    table(doc, ('测试类别', 'Precision', 'Recall', 'mAP@50', 'mAP@50:95'), rows, (30, 35, 35, 35, 35))
    first, final = history[0], history[-1]
    doc.add_paragraph(
        f'训练分类损失从第 1 轮的 {float(first["train/cls_loss"]):.3f} 降至最后一轮的 '
        f'{float(final["train/cls_loss"]):.3f}。测试集 mAP@50 为 {percent(held_out["map50"])}。'
        '该结果反映模型在同一游戏的保留回合上的表现。')

    doc.add_page_break()
    doc.add_heading('四、自动切割系统', level=1)
    doc.add_paragraph(
        '游戏进程输出 BGR 画面，检测进程通过 YOLO 获得类别、检测置信度和边界框。'
        '同类目标按画面中的中心距离进行短时匹配，用前后两帧的位移估计水果即将到达的位置。'
        '系统优先处理置信度较高或正在下落的水果。')
    doc.add_paragraph(
        '对每个候选水果尝试横向和斜向短切。规划器根据炸弹检测框和短时位移构造扩张后的危险范围，'
        '用线段与矩形的相交结果过滤候选路径。只有选出可执行路径时才发送左键按下、移动与松开的鼠标事件。'
        '基准组使用相同模型和水果选择逻辑，省略路径避让检查。')
    figure(doc, args.demo_frame, '图 3　实际演示画面。标注框来自 YOLO，游戏内的切割轨迹来自鼠标事件。', width=6.10)
    doc.add_paragraph(
        '评估和录像使用游戏内虚拟鼠标，另有 Windows 入口可以截取窗口并驱动系统光标。自动策略只从画面取得目标信息。'
        '评估程序在一局结束后读取汇总计数，游戏对误切炸弹扣 30 分，得分最低为 0 分。')
    table(doc, ('指标', '定义'), [
        ('水果切中率', '成功切中的水果数量 ÷ 本局生成的水果数量'),
        ('水果漏切率', '未切中的水果数量 ÷ 本局生成的水果数量'),
        ('炸弹误触率', '被切中的炸弹数量 ÷ 本局生成的炸弹数量'),
        ('游戏得分', '每局结束时的游戏总分，多局比较取平均值'),
    ], (48, 122))

    doc.add_page_break()
    doc.add_heading('五、应用对比与结果分析', level=1)
    doc.add_paragraph(
        f'按简单、普通、困难三档测试，每档包含 {summaries[("easy", "avoid")]["rounds"]} 个独立随机种子，'
        f'每局 {rounds[0]["seconds"]} 秒。每个种子两种策略使用相同背景与出场序列。'
        '自动评测以固定步长运行，每 2 个游戏更新步读取一帧，便于重复对比。总比例按目标数合并计算。')
    table(doc, ('难度', '每波目标数', '出场间隔（秒）', '速度倍率'), [
        ('简单', '2–3', '1.34', '0.85'), ('普通', '3–4', '1.12', '1.05'), ('困难', '4–5', '0.88', '1.28'),
    ], (37, 39, 54, 40))
    spacer = doc.add_paragraph()
    spacer.paragraph_format.line_spacing = Pt(5)
    spacer.paragraph_format.space_after = Pt(0)
    rows = []
    for (level, policy), total in summaries.items():
        cut = total['fruit_cut'] / total['fruit_spawned']
        miss = total['fruit_missed'] / total['fruit_spawned']
        bomb = total['bomb_hit'] / total['bomb_spawned'] if total['bomb_spawned'] else None
        rows.append((LEVELS[level], '避障' if policy == 'avoid' else '直切', percent(cut), percent(miss),
                     percent(bomb), f'{total["average_score"]:.1f}'))
    table(doc, ('难度', '策略', '切中率', '漏切率', '误触率', '平均分'), rows, (25, 25, 30, 30, 30, 30))
    direct_hits = sum(value['bomb_hit'] for (_, policy), value in summaries.items() if policy == 'direct')
    avoid_hits = sum(value['bomb_hit'] for (_, policy), value in summaries.items() if policy == 'avoid')
    direct_fruit = sum(value['fruit_cut'] for (_, policy), value in summaries.items() if policy == 'direct')
    avoid_fruit = sum(value['fruit_cut'] for (_, policy), value in summaries.items() if policy == 'avoid')
    bomb_total = sum(value['bomb_spawned'] for (_, policy), value in summaries.items() if policy == 'avoid')
    fruit_total = sum(value['fruit_spawned'] for (_, policy), value in summaries.items() if policy == 'avoid')
    doc.add_paragraph(
        f'汇总三档后，直切组与避障组分别切中 {direct_fruit}/{fruit_total} 和 {avoid_fruit}/{fruit_total} 个水果，'
        f'误触 {direct_hits}/{bomb_total} 和 {avoid_hits}/{bomb_total} 个炸弹。'
        '水果贴近炸弹时，一条动作路径可能同时穿过两个目标，扩大危险范围可以减少这类切割，也可能让可切窗口变短。')
    doc.add_heading('六、限制与复现', level=1)
    doc.add_paragraph(
        '三档同时调整了水果数量和运动速度，结果用于比较整体难度。检测样本来自同一游戏的三种背景，'
        '真实素材、其他游戏和来自人工标注的框需要分别验证。固定步长的应用数据适合比较策略，'
        '可见窗口的表现还受系统负载和鼠标执行延迟影响。')
    if not human_reviewed:
        doc.add_paragraph(
            '本报告记录程序预标注数据上的实际训练和应用测量。课程要求的最终数据应完成逐图人工标注，'
            '然后用人工数据重新训练、评估并更新报告中的数字。')
    doc.add_paragraph(
        '项目附有训练曲线、每类检测指标、逐局 CSV、最佳权重和运行录像。'
        '实验入口、运行命令以及人工标注步骤见项目 README。')
    p = doc.add_paragraph(style='Figure Note')
    attachment_link(p, 'Ultralytics YOLO11 模型文档', 'https://docs.ultralytics.com/models/yolo11')
    p.add_run('    ')
    attachment_link(p, 'Plix 水果忍者玩法说明', 'https://plix.gg/zh-cn/games/fruit-ninja')

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--run', type=Path, default=ROOT / 'runs' / 'orchard')
    parser.add_argument('--benchmark', type=Path, default=ROOT / 'results' / 'application.csv')
    parser.add_argument('--demo-frame', type=Path, default=ROOT / 'results' / 'demo_frame.jpg')
    parser.add_argument('--curves', type=Path)
    parser.add_argument('--hardware', default='NVIDIA GeForce RTX 4060 Laptop GPU')
    parser.add_argument('--output', type=Path, default=ROOT / 'deliverables' / '实验报告.docx')
    with TemporaryDirectory(prefix='orchard-report-') as temp_dir:
        build(parser.parse_args(), Path(temp_dir))
