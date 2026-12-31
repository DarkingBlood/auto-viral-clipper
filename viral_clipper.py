import argparse
import os
import cv2
import numpy as np
import whisper
from moviepy.editor import VideoFileClip, CompositeVideoClip, TextClip, concatenate_videoclips

def detect_face_center_x(clip):
    """Klipteki kareleri tarayarak yüzün ortalama yatay (X) konumunu bulur."""
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    w, h = clip.size
    face_centers = []

    sample_times = np.linspace(0, max(0, clip.duration - 0.1), num=5)
    for t in sample_times:
        frame = clip.get_frame(t)
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        
        if len(faces) > 0:
            largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
            x, y, fw, fh = largest_face
            face_centers.append(x + fw / 2)

    return np.mean(face_centers) if face_centers else w / 2

def add_auto_subtitles(video_clip, model_size="base"):
    """Whisper kullanarak videodaki sesi yazıya döker ve altyazı katmanı ekler."""
    temp_audio = "temp_clip_audio.mp3"
    video_clip.audio.write_audiofile(temp_audio, logger=None)
    
    model = whisper.load_model(model_size)
    result = model.transcribe(temp_audio)
    
    if os.path.exists(temp_audio):
        os.remove(temp_audio)

    subtitle_clips = [video_clip]
    w, h = video_clip.size

    for segment in result["segments"]:
        start = segment["start"]
        end = segment["end"]
        text = segment["text"].strip()
        
        if not text:
            continue

        txt_clip = (
            TextClip(
                text,
                fontsize=int(h * 0.035),
                color="white",
                stroke_color="black",
                stroke_width=2,
                font="DejaVu-Sans-Bold",
                method="caption",
                size=(int(w * 0.85), None),
            )
            .set_position(("center", h * 0.75))
            .set_start(start)
            .set_duration(end - start)
        )
        subtitle_clips.append(txt_clip)

    return CompositeVideoClip(subtitle_clips)

def extract_highlights(video_path, output_path, clip_duration=5, top_n=3, enable_subtitles=True):
    video = VideoFileClip(video_path)
    duration = int(video.duration)
    audio = video.audio
    scores = []

    for t in range(0, duration - clip_duration, clip_duration):
        sub_audio = audio.subclip(t, t + clip_duration)
        chunk = sub_audio.to_soundarray(fps=22000)
        energy = np.mean(chunk ** 2)
        scores.append((energy, t))

    scores.sort(reverse=True, key=lambda x: x[0])
    selected_times = sorted([t for _, t in scores[:top_n]])

    clips = []
    for start in selected_times:
        clip = video.subclip(start, start + clip_duration)
        w, h = clip.size
        target_w = int(h * 9 / 16)
        
        face_x = detect_face_center_x(clip)
        x1 = max(0, min(w - target_w, face_x - target_w / 2))
        x2 = x1 + target_w
        
        clip_cropped = clip.crop(x1=x1, x2=x2)
        clips.append(clip_cropped)

    final_video = concatenate_videoclips(clips)
    
    if enable_subtitles:
        final_video = add_auto_subtitles(final_video)

    final_video.write_videofile(output_path, codec="libx264", audio_codec="aac")
    video.close()
    final_video.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto Viral Video Clipper with Smart Face Framing & AI Subtitles")
    parser.add_argument("input", help="Input video file path")
    parser.add_argument("-o", "--output", default="shorts_output.mp4", help="Output file name")
    parser.add_argument("-d", "--duration", type=int, default=5, help="Clip duration in seconds")
    parser.add_argument("-n", "--number", type=int, default=3, help="Number of highlights")
    parser.add_argument("--no-subtitles", action="store_true", help="Disable AI auto-subtitles")
    
    args = parser.parse_args()
    extract_highlights(args.input, args.output, args.duration, args.number, enable_subtitles=not args.no_subtitles)
