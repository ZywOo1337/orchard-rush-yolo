"""固定尺寸截图的 YOLO 加速。仅在屏幕模式启用，检测框解析和筛选沿用原模型。"""

import torch


class ScreenGraph:
    """把一轮模型计算录成 CUDA Graph，后续只换输入。每个后台推理线程独占一个实例。"""

    @torch.inference_mode()
    def __init__(self, predictor, sample):
        self.predictor = predictor
        self.stream = torch.cuda.Stream(device=predictor.device)
        self.stream.wait_stream(torch.cuda.current_stream(predictor.device))
        with torch.cuda.stream(self.stream):
            self.inputs = predictor.preprocess([sample])
            # 预热使临时缓存、检测头网格和卷积算法在录制前就准备好。
            for _ in range(3):
                reference = predictor.inference(self.inputs)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.outputs = predictor.inference(self.inputs)
            self.graph.replay()
            # 比对筛框前的原始输出。空画面上的最终框可能都为空，无法验证计算是否一致。
            if not torch.allclose(reference[0], self.outputs[0], atol=1e-5, rtol=1e-5):
                raise ValueError('预热结果与普通推理不一致')

    @torch.inference_mode()
    def predict(self, frame):
        # 画板长宽可有少许变化，只要原预处理补边后的张量尺寸不变就能复用。
        with torch.cuda.stream(self.stream):
            image = self.predictor.preprocess([frame])
            if image.shape != self.inputs.shape or image.dtype != self.inputs.dtype:
                raise ValueError('选区预处理尺寸或精度已改变')
            self.inputs.copy_(image)
            self.graph.replay()
            # 每帧单独去重并映射回本帧的原始分辨率，保留全部水果和炸弹类别。
            result = self.predictor.postprocess(self.outputs, self.inputs, [frame])[0]
            # 在专用流里先取回结果再交给主程序，避免跨流读取未完成的检测框。
            return result.cpu()


def prepare_graph(predictor, sample):
    """在截图线程启动前准备。CPU、其他推理后端或不支持的显卡均可直接走原流程。"""
    pytorch = getattr(predictor.model, 'format', None) == 'pt' or getattr(predictor.model, 'pt', False)
    if getattr(predictor.device, 'type', None) != 'cuda' or not pytorch:
        return None
    try:
        with torch.cuda.device(predictor.device):
            graph = ScreenGraph(predictor, sample)
    except (RuntimeError, ValueError, TypeError, AttributeError, NotImplementedError) as error:
        print(f'使用普通 YOLO 推理，显卡加速预热未通过。{error}', flush=True)
        return None
    print('已启用 CUDA Graph 截图推理加速。', flush=True)
    return graph
