"""Generate 1080p MP4 presentation video with AI Voiceover for Sentora AI."""
import os
import subprocess
import asyncio
import shutil
import edge_tts
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
BASE_DIR = "/Users/erbiumtech/Downloads/sentora-sentiment-engine"
SLIDES_DIR = os.path.join(BASE_DIR, "temp_slides")
AUDIO_DIR = os.path.join(BASE_DIR, "temp_audio")
CLIPS_DIR = os.path.join(BASE_DIR, "temp_clips")
FINAL_VIDEO = os.path.join(BASE_DIR, "Sentora_Presentation.mp4")
WEB_VIDEO = os.path.join(BASE_DIR, "web", "public", "downloads", "Sentora_Presentation.mp4")

os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(CLIPS_DIR, exist_ok=True)

SCRIPTS = {
    1: "Hello everyone and respected Prof. Dr Munir Ahmad. I am Naveed Ahmed, Roll Number SU92-BSCSM-F23-600, Section BSCS-7A. Welcome to my Deep Learning Semester Project presentation on Sentora AI: 3-Class Sentiment Analysis using Stacked BiGRU and Hybrid CNN-BiLSTM.",
    2: "On Slide 2, we examine the NLP challenge. Market and financial text contains nuanced phrasing, directional shifts, and negations. Sentora AI benchmarks two recurrent neural network variants to classify Negative, Neutral, and Positive sentiment directly inside the browser.",
    3: "Slide 3 details our dataset. We curated 11,899 verified financial and market sentiment texts across three classes, partitioned into 9,516 training, 1,191 validation, and 1,192 independent test specimens with a 14,000-token vocabulary.",
    4: "Slide 4 covers preprocessing and regularization. We decode HTML, strip URLs, apply label smoothing of 0.05 with cosine annealing learning rate scheduling, and export vocab.json for exact browser tokenization parity.",
    5: "On Slide 5, we present Model 1: our 2-layer Stacked Bidirectional GRU. With 128-dimensional embeddings and batch normalization, Stacked BiGRU achieved 79.85% validation accuracy and 81.63% 3-class test accuracy.",
    6: "Slide 6 introduces Model 2: our Hybrid 1D-CNN plus Attention BiLSTM. By extracting local n-gram phrases with a 1D convolution before bidirectional LSTM recurrence and soft attention, it achieved 81.46% test accuracy and the highest Macro F1-score of 73.33%.",
    7: "Slide 7 compares our quantitative benchmarks. While Stacked BiGRU led overall 3-class test accuracy at 81.63%, Hybrid CNN-BiLSTM boosted minority negative recall by nearly 20 percentage points, proving the power of convolutional phrase extraction.",
    8: "On Slide 8, we showcase the Sentora AI web platform. Both ONNX models execute client-side via WebAssembly with zero backend servers, featuring a radial confidence gauge, salient token extraction, and multi-line batch analysis.",
    9: "Slide 9 reviews error analysis. Neutral statements make up 64.8% of the corpus, making macro F1 essential. Our hybrid CNN-BiLSTM achieved balanced precision and recall across all three sentiment classes.",
    10: "In conclusion on Slide 10, Sentora AI achieved over 81.6% 3-class test accuracy with sub-15 millisecond browser inference. Thank you very much, Prof. Dr Munir Ahmad, for your guidance and support."
}


async def gen_audio():
    voice = "en-US-BrianNeural"
    for i, text in SCRIPTS.items():
        out = os.path.join(AUDIO_DIR, f"audio_{i:02d}.mp3")
        if not os.path.exists(out) or os.path.getsize(out) < 500:
            await edge_tts.Communicate(text, voice=voice, rate="+4%").save(out)
            print(f"Audio slide {i} ready")


def build_video():
    clips = []
    for i in range(1, 11):
        img = os.path.join(SLIDES_DIR, f"slide_{i:02d}.png")
        aud = os.path.join(AUDIO_DIR, f"audio_{i:02d}.mp3")
        clip = os.path.join(CLIPS_DIR, f"clip_{i:02d}.mp4")
        subprocess.run([
            FFMPEG, "-y", "-loop", "1", "-i", img, "-i", aud,
            "-c:v", "libx264", "-tune", "stillimage", "-c:a", "aac",
            "-b:a", "192k", "-pix_fmt", "yuv420p", "-shortest", clip
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        clips.append(clip)

    txt = os.path.join(CLIPS_DIR, "concat.txt")
    with open(txt, "w") as f:
        for c in clips:
            f.write(f"file '{c}'\n")

    subprocess.run([FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", txt, "-c", "copy", FINAL_VIDEO],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shutil.copyfile(FINAL_VIDEO, WEB_VIDEO)
    print(f"Built video: {FINAL_VIDEO} ({os.path.getsize(FINAL_VIDEO)/(1024*1024):.2f} MB)")


if __name__ == "__main__":
    asyncio.run(gen_audio())
    build_video()
