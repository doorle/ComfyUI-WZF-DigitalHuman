"""王知风 · H3 数字人口播（一键）

一张照片 + 一段录音 → 口型对上的说话视频。
长录音自动切成约 7 秒一段，一段接一段生成，每段检查有没有自己切镜头（有就换种子重跑），
最后把各段逐帧混合拼接成一条。显存档位只决定加载哪套模型，工作流只有一个。
"""
import gc
import logging
import math
import os

import torch
from typing_extensions import override

import comfy.model_management as mm
import comfy.utils
import folder_paths
import nodes
from comfy_api.latest import ComfyExtension, io
from comfy_extras.nodes_custom_sampler import BasicScheduler, CFGGuider, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
from comfy_extras.nodes_lt import LTXVSeparateAVLatent
from comfy_extras.nodes_minimax_h3 import (EmptyMiniMaxH3LatentAV, MiniMaxH3AddGuide, MiniMaxH3ReferenceToVideo,
                                           MiniMaxH3SigmaShift)
from comfy_extras.nodes_model_advanced import ModelAttentionBackend
from comfy_extras.nodes_textgen import TextGenerate

log = logging.getLogger("WZF-DigitalHuman")

FPS = 24
SEG = 175        # 每段帧数（7.3 秒，16G 实测不切镜头）
GUIDE = 22       # 接头帧数（17k+5，约 0.9 秒）
MAX_TRIES = 3
CUT_RATIO = 12.0  # 相邻两帧变化 > 全段中位数 × 12 且 > 15，判定为切镜头
DRIFT_MAX = 10.0  # 缩成 32×18 灰度图后，连续半秒跟本段开头的平均差 > 10，判定为慢慢叠化成了新镜头或画面冒出字幕/文字卡
                  # 实测（拉平亮度后）：正常说话 3~8.4；烧进字幕+文字卡 12；叠化/换构图 33~48

DMD = "minimax_h3_dmd_ref2va_8step_turbo_pruned.safetensors"
VLM = "qwen3-vl-4b-heretic_int8_dynamic_convrot.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"

# 显存档位：只决定加载哪套模型。DMD 加速 LoRA 是给剪枝版（pruned）训练的，完整版不加它、走官方 20 步。
TIERS = {
    "16-24G 标准（剪枝INT8 + DMD 8步）": {
        "unet": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "te": "qwen3vl_32b_minimax_h3_int4_convrot.safetensors",
        "lora": DMD, "steps": 8, "sampler": "euler"},
    "48G 高画质（剪枝BF16 + 编码器INT8 + DMD 8步）": {
        "unet": "minimax_h3_ref2va_pruned_bf16.safetensors",
        "te": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "lora": DMD, "steps": 8, "sampler": "euler"},
    "80G 顶配（完整版BF16 + 编码器BF16 + 20步不加速）": {
        "unet": "minimax_h3_ref2va_bf16.safetensors",
        "te": "qwen3vl_32b_minimax_h3_bf16.safetensors",
        "lora": None, "steps": 20, "sampler": "res_multistep"},
    # 云端专用：4090 48G 上 INT8 每步 14.7 秒，BF16 24.6 秒（10-25 实测）。本地整合包不显示
    "48G 极速（剪枝INT8 + 编码器INT8 + DMD 8步）": {
        "unet": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "te": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        "lora": DMD, "steps": 8, "sampler": "euler", "cloud_only": True},
}
# 云端镜像只开放已部署的档位：WZF_DH_TIERS=16-24G,48G（按档位名开头匹配）。不设则全部显示。
if os.environ.get("WZF_DH_TIERS"):
    _keep = [p.strip() for p in os.environ["WZF_DH_TIERS"].split(",") if p.strip()]
    TIERS = {k: v for k, v in TIERS.items() if any(k.startswith(p) for p in _keep)} or TIERS
else:
    TIERS = {k: v for k, v in TIERS.items() if not v.get("cloud_only")}

# 清晰度：按照片比例算宽高，取 32 的倍数。0.9MP 在 16:9 下正好是实测的 1280×704。
CLARITY = {
    "快速（约0.4MP）": 0.4,
    "标准（约0.9MP，推荐）": 0.9,
    "高清（约1MP，建议48G以上）": 0.98,
}

DESCRIBE = (
    "Describe the person and the setting in this photo in one English paragraph. Cover, using only what is clearly "
    "visible: the person's gender, approximate age, hairstyle and hair color, glasses or accessories; each clothing "
    "item with its exact color; whether the person is seated or standing and on what; the objects and surfaces in the "
    "background, and the lighting. Do not mention where the person is in the frame, the camera distance, the shot type "
    "or the framing. Write plain affirmative sentences. Do not describe emotions, actions or anything that is not "
    "visible. Output only the paragraph.")
PREFIX = (
    "This is one continuous, uncut shot that starts exactly from <Picture 1>. The person's position in the frame, the "
    "camera distance and the framing are exactly the same as <Picture 1> for the whole video.")
SUFFIX = (
    "The camera is completely static at the same distance and angle as <Picture 1>, no zoom, no cut, no change of "
    "outfit or background. The person from <Picture 1> looks at the camera and speaks naturally. The mouth, lips and "
    "jaw move in exact sync with the speech in the soundtrack, with natural blinking, small head nods and calm "
    "expressions. no subtitles, no on-screen text, no background music.")


def find_model(folder, name):
    """模型可以直接放在 folder 下，也可以放在 folder/minimax/ 下。找不到返回 None。
    子目录统一用正斜杠：ComfyUI 在 Windows 上会自己转成反斜杠，Linux 上反斜杠不是分隔符。"""
    for cand in (name, "minimax/" + name):
        if folder_paths.get_full_path(folder, cand) is not None:
            return cand
    return None


def check_models(tier):
    need = [("diffusion_models", tier["unet"]), ("text_encoders", tier["te"]), ("text_encoders", VLM),
            ("vae", VIDEO_VAE), ("vae", AUDIO_VAE)]
    if tier["lora"]:
        need.append(("loras", tier["lora"]))
    found, missing = {}, []
    for folder, name in need:
        hit = find_model(folder, name)
        if hit is None:
            missing.append(f"  ComfyUI/models/{folder}/{name}")
        found[name] = hit
    if missing:
        raise RuntimeError("这个显存档位缺少模型文件，请先下载放到对应文件夹：\n" + "\n".join(missing) +
                           "\n（48G / 80G 档的大模型在 huggingface.co/Comfy-Org/MiniMax-H3）")
    return found


# 模型常驻内存：WZF_DH_KEEP_MODELS=unet,vae,vlm（云上 90GB 内存开启；本地整合包默认不开，内存小）
KEEP = {k.strip() for k in os.environ.get("WZF_DH_KEEP_MODELS", "").split(",") if k.strip()}
_CACHE = {}


def cached(kind, key, load):
    """kind 在 KEEP 里就留着下次用，否则每次现读。卸显存仍由 ComfyUI 管，留下的只占内存。"""
    if kind not in KEEP:
        return load()
    if key not in _CACHE:
        _CACHE[key] = load()
    return _CACHE[key]


def free_all():
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()


def grid_up(n):
    """向上取到 H3 允许的帧数 17k+5。"""
    return 17 * max(0, math.ceil((n - 5) / 17)) + 5


def plan(total):
    """每段 (起始帧, 帧数, 是否接头)。后面每段往回退 2×GUIDE 帧：前 GUIDE 帧钉上一段的画面，后 GUIDE 帧用来混合。"""
    n = min(SEG, grid_up(total))
    segs, covered = [(0, n, False)], n
    while covered < total:
        n = min(SEG, grid_up(total - covered + 2 * GUIDE))
        segs.append((covered - 2 * GUIDE, n, True))
        covered = covered - 2 * GUIDE + n
    return segs


def canvas(image, megapixels):
    h, w = image.shape[1], image.shape[2]
    ar = w / h
    cw = max(32, round(math.sqrt(megapixels * 1e6 * ar) / 32) * 32)
    ch = max(32, round(math.sqrt(megapixels * 1e6 / ar) / 32) * 32)
    return cw, ch


def slice_audio(audio, start_frame, frames):
    wav, sr = audio["waveform"], audio["sample_rate"]
    a = int(round(start_frame / FPS * sr))
    b = int(round((start_frame + frames) / FPS * sr))
    return {"waveform": wav[:, :, a:b].contiguous(), "sample_rate": sr}


def find_cut(frames, skip_head, ref=None):
    """frames [N,H,W,3] 0~1。数值按 0~255 计。ref [H,W,3]：这一段"应该长什么样"
    （第 1 段=原照片，后面各段=接头帧）。
    三种坏法都要抓：一下子切镜头（相邻两帧突变）；慢慢叠化成新镜头（构图越走越远）；
    第 0 帧就已经叠着别的画面（10-25 云上种子 1143 实测：开头就两个人重影，跟自身首帧比看不出来）。
    返回 (是否坏, 说明, 分数)；分数越小越好，三次都坏时挑分数最小的那次。"""
    d = torch.stack([(frames[k + 1] - frames[k]).abs().mean() for k in range(frames.shape[0] - 1)]) * 255
    med = float(d.median())
    d[:skip_head] = 0
    i = int(d.argmax())
    jump = float(d[i])
    cut = jump > max(15.0, med * CUT_RATIO)

    def small_gray(x):  # [N,H,W,3] → [N,1,18,32]，0~255
        g = (x * torch.tensor([0.299, 0.587, 0.114])).sum(-1, keepdim=True).movedim(-1, 1)
        return torch.nn.functional.adaptive_avg_pool2d(g, (18, 32)) * 255

    small = small_gray(frames)
    base = small_gray(ref[None]) if ref is not None else small[:1]
    # 先把每帧整体亮度/对比度拉到和对照图一样再比：颜色慢慢漂移（另由 color_lock 处理）不算换镜头，只看构图
    dims = (1, 2, 3)
    bm, bs = base.mean(dim=dims, keepdim=True), base.std(dim=dims, keepdim=True) + 1e-3
    sm, ss = small.mean(dim=dims, keepdim=True), small.std(dim=dims, keepdim=True) + 1e-3
    drift = ((small - sm) / ss * bs + bm - base).abs().mean(dim=dims)
    win = min(12, drift.shape[0])
    drift = torch.nn.functional.avg_pool1d(drift.view(1, 1, -1), win, stride=1).view(-1)
    k = int(drift.argmax())
    dv = float(drift[k])
    drifted = dv > DRIFT_MAX

    note = f"突变 {jump:.1f}（第 {i} 帧，中位数 {med:.2f}），构图偏移 {dv:.1f}（第 {k} 帧起，对照{'原照片/接头' if ref is not None else '首帧'}）"
    score = max(jump / max(15.0, med * CUT_RATIO), dv / DRIFT_MAX)
    return cut or drifted, note, score


def color_lock(video, win=49):
    """分段续接会让颜色/亮度一点点累积漂移（云上 48G 档 15 秒墙面明显发红变暗）。
    把每帧的整体颜色统计拉回第 0 帧（=原照片），按时间平滑 win 帧，只纠缓慢漂移、不跟着眨眼张嘴抖。
    原地修改，不额外占一份视频内存。实测偏移从 22.7 降到 8~10，接缝不受影响。"""
    n = video.shape[0]
    if n < 3:
        return video
    small = video[:, ::8, ::8]
    mean = small.mean(dim=(1, 2))
    std = small.std(dim=(1, 2)) + 1e-4
    win = min(win, n if n % 2 else n - 1)
    pad = win // 2

    def smooth(a):  # [N,3] 沿时间做滑动平均，两端按边缘值延长
        a = torch.cat([a[:1].expand(pad, -1), a, a[-1:].expand(pad, -1)])
        return torch.nn.functional.avg_pool1d(a.T.unsqueeze(0), win, stride=1).squeeze(0).T

    m, s = smooth(mean), smooth(std)
    gain = (s[0] / s).clamp(0.85, 1.15)
    shift = m[0] - m * gain
    for i in range(n):
        video[i].mul_(gain[i]).add_(shift[i]).clamp_(0, 1)
    return video


def stitch(segments, total):
    out = segments[0]
    w = torch.linspace(0, 1, GUIDE + 2)[1:-1].view(-1, 1, 1, 1)
    for nxt in segments[1:]:
        blend = out[-GUIDE:] * (1 - w) + nxt[GUIDE:2 * GUIDE] * w
        out = torch.cat([out[:-GUIDE], blend, nxt[2 * GUIDE:]])
    return out[:total]


class WZFDigitalHumanH3(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="WZFDigitalHumanH3",
            display_name="H3 数字人口播（一键）",
            category="王知风/数字人",
            description="照片 + 录音 → 口型对上的说话视频。长录音自动分段生成再拼接，切镜头自动重跑。",
            inputs=[
                io.Image.Input("image", display_name="人物照片"),
                io.Audio.Input("audio", display_name="说话录音"),
                io.Combo.Input("tier", options=list(TIERS), default=list(TIERS)[0], display_name="显存档位",
                               tooltip="按你的显卡选。档位越高画质越好，但要下载对应的大模型。"),
                io.Combo.Input("clarity", options=list(CLARITY), default="标准（约0.9MP，推荐）", display_name="清晰度"),
                # 默认 1042：各段实际用 1043/1044/1045。10-23 实测种子 43、44 在两张照片上每次都换镜头，这三个每次都好
                io.Int.Input("seed", default=1042, min=0, max=2 ** 31 - 1, control_after_generate=True,
                             display_name="种子", tooltip="换个数字就是换一种演法"),
                io.String.Input("extra", multiline=True, default="", optional=True, display_name="补充描述（可不填，英文）",
                                tooltip="想补充的动作或神态，例如 smiles slightly。一般留空即可。"),
            ],
            outputs=[
                io.Image.Output(display_name="视频画面"),
                io.Audio.Output(display_name="原录音"),
                io.String.Output(display_name="自动提示词"),
            ],
        )

    @classmethod
    def execute(cls, image, audio, tier, clarity, seed, extra="") -> io.NodeOutput:
        cfg = TIERS[tier]
        names = check_models(cfg)
        photo = image[:1]
        width, height = canvas(photo, CLARITY[clarity])
        secs = audio["waveform"].shape[-1] / audio["sample_rate"]
        total = max(5, math.ceil(secs * FPS))
        segs = plan(total)
        log.info(f"[数字人] 录音 {secs:.2f} 秒 = {total} 帧，画面 {width}×{height}，分 {len(segs)} 段，档位：{tier}")
        bar = comfy.utils.ProgressBar(len(segs) + 2)

        # 1) 看图写提示词（小视觉模型，用完就卸）
        vlm = cached("vlm", ("vlm", names[VLM]), lambda: nodes.CLIPLoader().load_clip(names[VLM], "ltxv", "default")[0])
        desc = TextGenerate.execute(vlm, DESCRIBE, 512, {"sampling_mode": "off"}, image=photo, thinking=False)[0]
        del vlm
        prompt = " ".join(x for x in (PREFIX, desc.strip(), (extra or "").strip(), SUFFIX) if x)
        log.info(f"[数字人] 提示词：{prompt}")
        free_all()
        bar.update(1)

        # 2) 文本编码：提示词 + 照片身份，各段共用，只算一次
        vae = cached("vae", ("vae", names[VIDEO_VAE]), lambda: nodes.VAELoader().load_vae(names[VIDEO_VAE])[0])
        avae = cached("vae", ("vae", names[AUDIO_VAE]), lambda: nodes.VAELoader().load_vae(names[AUDIO_VAE])[0])
        te = cached("te", ("te", names[cfg["te"]]), lambda: nodes.CLIPLoader().load_clip(names[cfg["te"]], "minimax", "default")[0])
        cond = MiniMaxH3ReferenceToVideo.execute(te, prompt, width, height, SEG, "match", vae=vae, audio_vae=avae,
                                                 ref_images={"ref_image_0": photo})[0]
        del te
        free_all()
        bar.update(1)

        # 3) 主模型
        def load_model():
            m = nodes.UNETLoader().load_unet(names[cfg["unet"]], "default")[0]
            m = MiniMaxH3SigmaShift.execute(m, 12.0, 3.0)[0]
            m = ModelAttentionBackend.execute(m, "comfy kitchen attention")[0]
            if cfg["lora"]:
                m = nodes.LoraLoaderModelOnly().load_lora_model_only(m, names[cfg["lora"]], 1.0)[0]
            return m
        model = cached("unet", ("unet", names[cfg["unet"]], cfg["lora"]), load_model)
        sampler = KSamplerSelect.execute(cfg["sampler"])[0]
        sigmas = BasicScheduler.execute(model, "simple", cfg["steps"], 1.0)[0]

        # 第 1 段的对照图：原照片按画面大小居中裁切（和 AddGuide 钉第 0 帧的方式一致）
        photo_ref = comfy.utils.common_upscale(photo[..., :3].movedim(-1, 1), width, height, "lanczos",
                                               "center").movedim(1, -1)[0].float().cpu()
        results = []
        for i, (start, n, has_guide) in enumerate(segs, 1):
            seg_audio = slice_audio(audio, start, n)
            guide_img = photo if not has_guide else results[-1][-2 * GUIDE:-GUIDE]
            ref = photo_ref if not has_guide else guide_img[0]
            best = None
            for attempt in range(MAX_TRIES):
                mm.throw_exception_if_processing_interrupted()
                s = seed + i + 1000 * attempt
                latent = EmptyMiniMaxH3LatentAV.execute(width, height, n)[0]
                pos = MiniMaxH3AddGuide.execute(cond, latent, 0, vae=vae, audio_vae=avae, image=guide_img,
                                                audio=seg_audio)[0]
                g = CFGGuider.execute(model, pos, pos, 1.0)[0]
                noise = RandomNoise.execute(s)[0]
                out = SamplerCustomAdvanced.execute(noise, g, sampler, sigmas, latent)[0]
                video_latent = LTXVSeparateAVLatent.execute(out)[0]
                frames = nodes.VAEDecode().decode(vae, video_latent)[0].float().cpu()
                if frames.ndim == 5:
                    frames = frames.reshape(-1, *frames.shape[-3:])
                bad, note, score = find_cut(frames, GUIDE if has_guide else 0, ref)
                log.info(f"[数字人] 第 {i}/{len(segs)} 段 第 {attempt + 1} 次（种子 {s}）：{note}"
                         f" → {'换镜头了，换种子重跑' if bad else '没换镜头'}")
                if best is None or score < best[0]:
                    best = (score, frames)
                if not bad:
                    break
            else:
                log.warning(f"[数字人] 第 {i} 段试了 {MAX_TRIES} 次都换了镜头，先用最好的一次；建议换个种子再生成")
            results.append(best[1])
            bar.update(1)

        video = stitch(results, total)
        del results
        if len(segs) > 1:
            color_lock(video)
            log.info("[数字人] 颜色校正完成")
        log.info(f"[数字人] 完成：{video.shape[0]} 帧")
        return io.NodeOutput(video, audio, prompt)


class WZFDigitalHumanExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [WZFDigitalHumanH3]


async def comfy_entrypoint() -> WZFDigitalHumanExtension:
    return WZFDigitalHumanExtension()
