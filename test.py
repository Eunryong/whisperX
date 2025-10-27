import whisperx
import yt_dlp
import os
import torch
import warnings

# 경고 메시지 필터링
warnings.filterwarnings('ignore', category=UserWarning)

def download_youtube_audio(youtube_url, output_path="audio.mp3"):
    """YouTube 동영상에서 오디오만 다운로드"""
    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192',
        }],
        'outtmpl': output_path.replace('.mp3', ''),
        'quiet': True,
    }
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([youtube_url])
    
    return output_path

def transcribe_with_whisperx(audio_path, device="cpu", language="ko"):
    """WhisperX를 사용하여 음성을 텍스트로 변환"""
    
    # Mac의 경우 compute_type 설정
    compute_type = "int8" if device in ["cpu", "mps"] else "float16"
    
    print(f"Device: {device}, Compute type: {compute_type}")
    
    # 1. 오디오 로드 및 전사
    model = whisperx.load_model("large-v2", device, compute_type=compute_type)
    audio = whisperx.load_audio(audio_path)
    
    # language 명시적으로 지정
    result = model.transcribe(audio, batch_size=16, language=language)
    
    # 2. 정렬 (alignment)
    try:
        model_a, metadata = whisperx.load_align_model(
            language_code=language, 
            device=device
        )
        result = whisperx.align(
            result["segments"], 
            model_a, 
            metadata, 
            audio, 
            device
        )
        print("✓ 정렬 완료")
    except Exception as e:
        print(f"정렬 단계 건너뜀: {e}")
    
    return result

def youtube_to_text(youtube_url, output_txt="output.txt", language="ko"):
    """메인 함수: YouTube URL을 텍스트로 변환"""
    
    # 디바이스 선택
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"사용 디바이스: {device}")
    
    print("\n1. YouTube 오디오 다운로드 중...")
    audio_path = download_youtube_audio(youtube_url)
    
    print("2. WhisperX로 전사 중...")
    result = transcribe_with_whisperx(audio_path, device=device, language=language)
    
    # 결과를 텍스트 파일로 저장
    print(f"3. 결과 저장 중...")
    with open(output_txt, 'w', encoding='utf-8') as f:
        # 전체 텍스트
        f.write("=== 전체 텍스트 ===\n\n")
        full_text = " ".join([seg["text"].strip() for seg in result["segments"]])
        f.write(full_text + "\n\n")
        
        # 타임스탬프 포함
        f.write("=== 타임스탬프 포함 ===\n\n")
        for segment in result["segments"]:
            text = segment["text"].strip()
            start = segment["start"]
            end = segment["end"]
            f.write(f"[{start:.2f}s - {end:.2f}s] {text}\n")
    
    print(f"✅ 완료! 결과가 {output_txt}에 저장되었습니다.")
    
    # 임시 오디오 파일 삭제
    if os.path.exists(audio_path):
        os.remove(audio_path)
    
    return result

# 사용 예시
if __name__ == "__main__":
    # YouTube URL
    youtube_url = "https://www.youtube.com/shorts/oGIc2M7rBnk"
    
    # 실행
    try:
        result = youtube_to_text(
            youtube_url=youtube_url,
            output_txt="transcript.txt",
            language="ko"  # 한국어의 경우 "ko", 영어는 "en"
        )
        print(result)
        
        # 콘솔에도 미리보기 출력
        print("\n" + "="*50)
        print("=== 전사 결과 미리보기 (처음 5개) ===")
        print("="*50)
        for i, segment in enumerate(result["segments"][:5]):
            print(f"[{segment['start']:.2f}s] {segment['text']}")
        print(f"\n... 총 {len(result['segments'])}개 세그먼트")
        
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        import traceback
        traceback.print_exc()