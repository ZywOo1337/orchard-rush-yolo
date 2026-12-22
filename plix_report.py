"""Build a Plix training report from the dataset and recorded metrics."""

import argparse
import json
from pathlib import Path

from report import figure, percent, read_csv, setup, table


ROOT = Path(__file__).resolve().parent
LABELS = {'banana': '香蕉', 'coconut': '椰子', 'greenapple': '青苹果', 'kiwi': '猕猴桃',
          'lemon': '柠檬', 'mango': '芒果', 'orange': '橙子', 'peach': '桃子',
          'pineapple': '菠萝', 'watermelon': '西瓜', 'bomb': '炸弹'}
SPLITS = ('train', 'val', 'test')


def build(args):
    collection = json.loads((args.dataset / 'collection.json').read_text(encoding='utf-8'))
    metrics = json.loads((args.run / 'metrics.json').read_text(encoding='utf-8'))
    history = read_csv(args.run / 'train' / 'results.csv')
    results = metrics['test']
    counts = collection['image_counts']
    doc = setup()
    doc.core_properties.title = 'Plix 水果忍者录屏训练记录'
    doc.core_properties.subject = '基于 Windows 屏幕截图的自动切水果'
    for run in doc.sections[0].footer.paragraphs[0].runs:
        if 'Orchard Rush' in run.text:
            run.text = run.text.replace('Orchard Rush', 'Plix')
    doc.add_paragraph('计算机视觉课程期末实验', style='Report Subtitle')
    doc.add_heading('Plix 水果忍者录屏训练记录', 0)

    doc.add_heading('一、画面采集与标注', level=1)
    doc.add_paragraph(
        '原始素材为两段 OBS 录屏，时长分别为 118.35 秒和 72.75 秒，分辨率 2560 × 1440，帧率 60 fps。'
        '裁出固定游戏面板，再缩放为 925 × 520。抽帧排除了菜单、结算、闪白和特殊关卡缩放片段，'
        '保留了目标重叠、边缘截断、切割效果和无待切目标的画面。')
    doc.add_paragraph(
        '录屏合计两个独立回合。第二段专用于测试，训练和验证从第一段按时间段分开，边界保留时间间隔。'
        f'最终保留 {sum(counts.values())} 张，训练、验证和测试分别为 {counts["train"]}、{counts["val"]}、{counts["test"]} 张。'
        '这一划分达到 7∶2∶1 的图像数比例，训练与验证仍来自同一局。')
    doc.add_paragraph(
        '基于截图生成候选框，再按可见画面核查类别，分开重叠目标并补画漏框。'
        '通过 LabelImg 1.8.6 写出 YOLO 标签。已切开的果块和果汁用于背景样本。'
        '本次标注有 AI 辅助，训练部分仍有待逐图人工复核。')
    rows = [(LABELS[name], *(collection['class_counts'][split].get(name, 0) for split in SPLITS))
            for name in LABELS]
    rows.append(('无目标图片数', *(collection['empty_image_counts'].get(split, 0) for split in SPLITS)))
    table(doc, ('类别', '训练', '验证', '测试'), rows, (54, 39, 39, 38))
    doc.add_paragraph('芒果等类别的训练框较少。类别分布和测试覆盖范围在分析单类指标时一并考虑。')

    doc.add_page_break()
    doc.add_heading('二、YOLO11n 微调与检测性能', level=1)
    p = metrics['parameters']
    doc.add_paragraph(
        f'使用 YOLO11n 预训练权重，输入尺寸 {p["imgsz"]}，批大小 {p["batch"]}，实际训练 {len(history)} 轮。'
        '以验证集表现选择最佳权重，在第二段独立录屏的保留样本上评估。'
        f'训练分类损失从 {float(history[0]["train/cls_loss"]):.3f} 降至 {float(history[-1]["train/cls_loss"]):.3f}。')
    metric_keys = ('precision', 'recall', 'map50', 'map50_95')
    rows = [(label, *(percent(metrics[key][metric]) for metric in metric_keys))
            for key, label in (('val', '验证集'), ('test', '测试集'))]
    table(doc, ('数据', 'Precision', 'Recall', 'mAP@50', 'mAP@50:95'), rows, (30, 35, 35, 35, 35))
    figure(doc, args.curves, '图 1　训练损失及验证集平均精度', width=6.4)
    rows = [(LABELS.get(name, name), *(percent(record[metric]) for metric in metric_keys))
            for name, record in results['per_class'].items()]
    table(doc, ('测试类别', 'Precision', 'Recall', 'mAP@50', 'mAP@50:95'), rows, (30, 35, 35, 35, 35))
    if 'bomb' in results['per_class']:
        bomb = results['per_class']['bomb']
        doc.add_paragraph(f'测试集内炸弹检测召回率为 {percent(bomb["recall"])}。实时避让还会受遮挡和执行延迟影响。')

    doc.add_page_break()
    doc.add_heading('三、Windows 屏幕部署与回放', level=1)
    doc.add_paragraph(
        '用户用 F6 和 F7 指定前台游戏区。程序获取该区域的 Windows 桌面像素，运行 YOLO 检测，'
        '用最近两次检测估计水果短时运动。规划器筛除经过炸弹扩张框或暂停按钮区域的路径，'
        '允许执行时通过 Windows 系统鼠标发送按下、拖动和松开。F8 启停，F9 退出。')
    figure(doc, args.preview, '图 2　用户录屏上的检测和路径规划。箭头表示候选动作。', width=6.28)
    doc.add_paragraph(
        '随附视频用于核查检测输出。录像中的得分、切割和原始光标来自录屏时的玩家操作。'
        '实时模式入口和鼠标事件路径已接入，当前记录的是离线检测结果。')
    if args.screen_metrics.is_file():
        runtime = json.loads(args.screen_metrics.read_text(encoding='utf-8'))
        thresholds = runtime['thresholds']
        fruit, bomb = (runtime['splits']['test'][key] for key in ('fruit', 'bomb'))
        doc.add_paragraph(
            f'按验证集选择的部署置信度为水果 {thresholds["fruit"]:.2f}、炸弹 {thresholds["bomb"]:.2f}。'
            f'在留出测试图上按 IoU ≥ 0.50 匹配，合并各水果类别后检测到 '
            f'{fruit["matched"]}/{fruit["ground_truth"]} 个水果和 {bomb["matched"]}/{bomb["ground_truth"]} 个炸弹。')
    doc.add_heading('复核入口', level=2)
    doc.add_paragraph(
        '数据及标签位于 plix_dataset，逐帧原始位置见 manifest.csv。LabelImg 工作区位于 '
        'labelimg_workspace_plix。模型与分项指标分别见 weights/plix.pt 和 runs/plix/metrics.json。')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'plix_dataset')
    parser.add_argument('--run', type=Path, default=ROOT / 'runs' / 'plix')
    parser.add_argument('--curves', type=Path, default=ROOT / 'results' / 'plix_curves.png')
    parser.add_argument('--preview', type=Path, default=ROOT / 'deliverables' / 'plix_detection_preview.png')
    parser.add_argument('--screen-metrics', type=Path, default=ROOT / 'results' / 'plix_screen_thresholds.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'deliverables' / 'Plix录屏训练记录.docx')
    build(parser.parse_args())
