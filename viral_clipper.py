import argparse
import numpy as np
from moviepy.editor import VideoFileClip, concatenate_videoclips

def extract_highlights(video_path, output_path, clip_duration=5, top_n=3):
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
        x_center = w / 2
        clip_cropped = clip.crop(x1=x_center - target_w/2, x2=x_center + target_w/2)
        clips.append(clip_cropped)

    final_video = concatenate_videoclips(clips)
    final_video.write_videofile(output_path, codec="libx264", audio_codec="aac")
    video.close()
    final_video.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto Viral Video Clipper")
    parser.add_argument("input", help="Input video file path")
    parser.add_argument("-o", "--output", default="shorts_output.mp4", help="Output file name")
    parser.add_argument("-d", "--duration", type=int, default=5, help="Clip duration in seconds")
    parser.add_argument("-n", "--number", type=int, default=3, help="Number of highlights")
    
    args = parser.parse_args()
    extract_highlights(args.input, args.output, args.duration, args.number)
