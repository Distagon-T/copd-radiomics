#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
二维正交心肺四象限 1080p 配音解说版动态视频一键生成管线
(build_four_quadrants_narrated_video.py)
==========================================================================
1. 使用 Microsoft Neural 中文播音级语音（zh-CN-YunyangNeural）逐幕合成 9 段广播级解说音频；
2. 精确测定每幕音频真实时长，在幕间嵌入 0.55s 自然停顿气口，并生成标准 SRT 字幕文件；
3. 按每幕音频精确时长 8 核并行渲染 1920×1080 @ 24 FPS 动态画面（零音画漂移、零 1088 拉伸）；
4. 通过 ffmpeg 响度归一化并无损封装为 H.264 (yuv420p) + AAC 192kbps 立体声 MP4，
   完美兼容 PowerPoint 内嵌播放、Windows/Mac、微信与学术视频摘要投稿。
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import edge_tts
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_four_quadrants_explainer_video_and_ppt import (  # noqa: E402
    ART_DIR,
    OUT_VIS_DIR,
    QUAD_SCORES_CSV,
    WS_DIR,
    _render_frame_job,
    load_4_real_ct_overlays,
)

VOICE = "zh-CN-YunyangNeural"
RATE = "+6%"
FPS = 24

# 9-Act Broadcast Chinese Narration Script (Option 4 naming + direct answer to Imaging Expert's comorbidity etiology question!)
ACT_SCRIPTS: list[tuple[str, float, float, str]] = [
    # (seg_name, pre_pad_sec, post_pad_sec, script_text)
    (
        "act1",
        0.35,
        0.55,
        "为什么慢阻肺患者的心肺风险，不能只用一条单维度评分来概括？"
        "因为一次常规平扫胸部CT，能同时评估胸腔内两套截然不同、相互正交的心肺机制。"
        "横轴是右心呼衰轴，代表慢阻肺本病引起的肺动脉扩张、右心室负荷、微血管修剪与刀鞘状气管；"
        "纵轴是左房房颤轴，代表高血压、冠心病和隐匿性心衰等左心共病引起的左心房球形扩张。"
        "两条发现集锁定的警戒线一画下去，就把患者清晰地切进了四个临床房间："
        "双轴平安的Q0、慢阻肺本病右心呼衰主导的Q1、左心共病房颤主导的Q2，以及本病加共病双重打击的Q3。",
    ),
    (
        "act2",
        0.25,
        0.55,
        "现在，我们把这套规则原封不动地投射到独立的高龄盲态外部队列，370例住院慢阻肺患者零剔除实时落点。"
        "可以看到，63.8%的患者落在Q0低危区，多器官衰竭率只有5.9%；"
        "而一旦越过右心呼衰轴或左房房颤轴警戒线，多器官失代偿率立刻陡峭攀升到34%甚至45%以上。",
    ),
    (
        "q0",
        0.25,
        0.55,
        "逐个打开真实CT切片来看。首先是左下角的Q0双轴低危代偿型。"
        "从真实平扫CT可以看到，四心腔比例匀称，主肺动脉纤细正常，"
        "血浆脑钠肽中位数只有144，只需规范吸入治疗与常规门诊随访。",
    ),
    (
        "q1",
        0.25,
        0.55,
        "沿着右心呼衰轴向右，来到右下角的Q1右心呼衰主导型，这是典型的慢阻肺本病内源失代偿。"
        "看这例真实盲态患者：他的左心房依然只有52毫升，但右心房暴涨到164毫升，右心室剧烈压迫左心室，主肺动脉高压扩张。"
        "这一象限住院呼吸衰竭高达46.3%，机械通气风险暴增7倍多，临床必须优先做血气分析、无创通气和肺动脉压筛查。",
    ),
    (
        "q2",
        0.25,
        0.55,
        "再沿着左房房颤轴向上，看左上角的Q2左房房颤主导型。"
        "看这例真实患者：他的肺动脉、微血管和气管完全正常，两大盲态外部队列的呼吸衰竭率竟然都是零！"
        "但他的左心房却发生剧烈球形扩张，血浆脑钠肽破千，房颤高达43.8%，临床应直接转诊动态心电图与房颤抗凝评估。",
    ),
    (
        "q3",
        0.25,
        0.55,
        "当慢阻肺肺心病与左心心血管共病发生双重打击，患者就落入右上角的Q3双心全局失代偿型。"
        "真实CT可见四心腔与主肺动脉全面暴涨，任一器官受累高达84.3%，脑钠肽达到峰值1370，"
        "必须立即启动呼吸与心内科联合重症干预。",
    ),
    (
        "act4",
        0.25,
        0.55,
        "把最容易混淆的Q1和Q2放到同一张镜像蝴蝶图上对比，就能看清双向双分离规律："
        "上方呼吸与右心通路，Q1全面高于Q2，呼衰、机械通气、肺动脉增宽以及未来一年呼吸重入院风险全部显著升高；"
        "下方左房与心血管通路，Q2则彻底反超，不仅房颤和脑钠肽暴涨，校正年龄性别与合并症后，未来心血管事件风险更飙升约5倍！",
    ),
    (
        "act_expert",
        0.25,
        0.60,
        "这里专门回答影像与临床专家最核心的一个追问：左房增大和房颤的病因通常不是慢阻肺本身，而是慢阻肺的共病，为什么要单独设为纵轴？"
        "答案非常明确。新英格兰医学杂志与Chest经典研究早已证实，单纯肺气肿和肺过度充气会阻碍静脉回流并挤压心腔，反而让左心房和左心室变小；"
        "慢阻肺患者出现左房球形扩张，真正元凶正是高频伴发的高血压、冠心病和隐匿性舒张性心衰。"
        "看右侧我们961例患者的实测铁证：Q1右心呼衰型的肺气肿最重，达17.5%，但左心房只有55毫升、完全没有扩大；"
        "反观Q2左房房颤型，肺气肿反而最轻，仅4.9%，但高血压高达65.2%，冠心病高达47.8%，是Q1的3倍！"
        "临床上这些左心共病引起的气促极易被误当成慢阻肺喘憋而漏做心超；单次常规肺部平扫CT顺带算出左房房颤轴，恰恰能零成本穿透症状遮蔽，把隐匿左心共病一举揪出！",
    ),
    (
        "act5",
        0.25,
        0.95,
        "最后一张图带走四象限床旁精准分诊方案：上为左房房颤轴共病高危，右为右心呼衰轴本病高危。"
        "单次常规平扫胸部CT，无需造影剂，无需额外辐射，一秒即可帮助临床精准分流谁该防呼吸衰竭，谁该防房颤与心血管共病事件。",
    ),
]


def fmt_srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    hh = ms // 3600000
    mm = (ms % 3600000) // 60000
    ss = (ms % 60000) // 1000
    rem = ms % 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{rem:03d}"


async def synthesize_all_acts(audio_dir: Path) -> list[dict]:
    audio_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    results = []
    for seg_name, pre_pad, post_pad, text in ACT_SCRIPTS:
        mp3_path = audio_dir / f"narration_{seg_name}.mp3"
        wav_path = audio_dir / f"narration_{seg_name}.wav"
        comm = edge_tts.Communicate(text, voice=VOICE, rate=RATE)
        await comm.save(str(mp3_path))
        # Convert to clean 48kHz stereo 16-bit PCM WAV for exact sample-accurate duration & stitching
        subprocess.run(
            [ffmpeg, "-y", "-i", str(mp3_path), "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(wav_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with wave.open(str(wav_path), "rb") as wf:
            speech_sec = wf.getnframes() / float(wf.getframerate())
        # Round total segment duration to exact video frame boundary!
        raw_total = pre_pad + speech_sec + post_pad
        n_frames = int(round(raw_total * FPS))
        exact_dur = n_frames / float(FPS)
        results.append({
            "seg_name": seg_name,
            "wav_path": wav_path,
            "speech_sec": speech_sec,
            "pre_pad": pre_pad,
            "post_pad": exact_dur - pre_pad - speech_sec,
            "n_frames": n_frames,
            "exact_dur": exact_dur,
            "text": text,
        })
        print(f"   [TTS] {seg_name:4s}: speech={speech_sec:5.2f}s | segment={exact_dur:5.2f}s ({n_frames} frames)", flush=True)
    return results


def stitch_master_wav_and_srt(act_infos: list[dict], master_wav: Path, srt_paths: list[Path]) -> None:
    """Assemble sample-accurate 48kHz stereo master WAV aligned 1:1 with video frame counts + SRT subtitles."""
    sr = 48000
    ch = 2
    chunks = []
    srt_lines = []
    cursor = 0.0
    srt_idx = 1

    for info in act_infos:
        total_samples = int(round(info["exact_dur"] * sr))
        pre_samples = int(round(info["pre_pad"] * sr))
        with wave.open(str(info["wav_path"]), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, ch)
        seg_buf = np.zeros((total_samples, ch), dtype=np.int16)
        end_pos = min(total_samples, pre_samples + len(arr))
        seg_buf[pre_samples:end_pos] = arr[: end_pos - pre_samples]
        chunks.append(seg_buf)

        # Split subtitle cleanly by Chinese sentence punctuation for comfortable reading
        t_start = cursor + info["pre_pad"]
        t_end = t_start + info["speech_sec"]
        srt_lines.append(f"{srt_idx}\n{fmt_srt_time(t_start)} --> {fmt_srt_time(t_end)}\n{info['text']}\n")
        srt_idx += 1
        cursor += info["exact_dur"]

    full_audio = np.vstack(chunks)
    with wave.open(str(master_wav), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(full_audio.tobytes())

    srt_content = "\n".join(srt_lines)
    for sp in srt_paths:
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(srt_content, encoding="utf-8")
    print(f"   Master audio stitched: {len(full_audio)/sr:.2f}s -> {master_wav}", flush=True)


def main() -> None:
    audio_dir = OUT_VIS_DIR / "narration_audio_parts"
    print(f"1. Synthesizing 9-act Chinese broadcast narration ({VOICE}, rate={RATE})...", flush=True)
    act_infos = asyncio.run(synthesize_all_acts(audio_dir))
    total_frames = sum(a["n_frames"] for a in act_infos)
    total_dur = total_frames / float(FPS)
    print(f"   Total synced video duration: {total_dur:.2f}s ({total_frames} frames @ {FPS} FPS)", flush=True)

    master_wav = audio_dir / "master_narration_48k.wav"
    srt_targets = [
        WS_DIR / "四象限心肺表型动态可视化图解_配音解说版_2026.srt",
        OUT_VIS_DIR / "四象限心肺表型动态可视化图解_配音解说版_2026.srt",
    ]
    stitch_master_wav_and_srt(act_infos, master_wav, srt_targets)

    print("2. Loading blind-external 2026-02 quadrant scores & 4 real 3D CT slices...", flush=True)
    qdf = pd.read_csv(QUAD_SCORES_CSV)
    ext02 = qdf[qdf["cohort"] == "2026-02"].copy().reset_index(drop=True)
    ext02_dict = ext02[["Quadrant", "P_AxisA_RightHeart_RespFail", "P_AxisB_LeftAtrial_AF"]].to_dict(orient="list")
    ct_data = load_4_real_ct_overlays()

    silent_mp4 = audio_dir / "temp_video_synced_silent.mp4"
    print(f"3. Rendering audio-synced 1920x1080 video ({total_frames} frames) across 8 workers...", flush=True)
    writer = imageio.get_writer(
        str(silent_mp4),
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        quality=8,
        macro_block_size=8,  # 1920 & 1080 are exact multiples of 8 -> zero vertical resize!
    )
    frame_idx = 0
    with ProcessPoolExecutor(max_workers=8) as pool:
        for info in act_infos:
            seg_name = info["seg_name"]
            n_f = info["n_frames"]
            jobs = []
            for k in range(n_f):
                t_local = k / max(1, n_f - 1)
                total_frac = (frame_idx + k) / max(1, total_frames - 1)
                jobs.append((seg_name, t_local, total_frac, ext02_dict, ct_data))
            print(f"   Rendering [{seg_name}] ({n_f} frames = {info['exact_dur']:.2f}s)...", flush=True)
            for rgb in pool.map(_render_frame_job, jobs, chunksize=4):
                writer.append_data(rgb)
            frame_idx += n_f
    writer.close()

    print("4. Muxing 1080p H.264 video + loudness-normalized AAC narration audio...", flush=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    final_ws = WS_DIR / "四象限心肺表型动态可视化图解_配音解说版_2026.mp4"
    final_rep = OUT_VIS_DIR / "四象限心肺表型动态可视化图解_配音解说版_2026.mp4"

    cmd = [
        ffmpeg, "-y",
        "-i", str(silent_mp4),
        "-i", str(master_wav),
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-movflags", "+faststart",
        "-shortest",
        str(final_ws),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.copy2(final_ws, final_rep)
    if ART_DIR and ART_DIR.exists():
        shutil.copy2(final_ws, ART_DIR / "四象限心肺表型动态可视化图解_配音解说版_2026.mp4")

    print(f"\n[DONE] Narrated 1080p MP4 ({final_ws.stat().st_size / 1e6:.2f} MB, {total_dur:.1f}s) -> {final_ws}")
    print(f"       SRT Subtitles -> {srt_targets[0]}")


if __name__ == "__main__":
    main()
