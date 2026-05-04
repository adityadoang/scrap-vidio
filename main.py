import cv2
import os

# Konfigurasi Path
FOLDER_VIDEO = 'vid'
FOLDER_OUTPUT = 'dataset_frames' # Script akan otomatis membuat folder ini

# Konfigurasi Ekstraksi (Bisa kamu ubah sesuai kebutuhan)
DETIK_PER_FRAME = 2       # Ambil 1 frame setiap 2 detik
TARGET_SIZE = (1024, 512) # Resolusi (Lebar x Tinggi) untuk model DeepLabV3+

def main():
    # Buat folder output jika belum ada
    if not os.path.exists(FOLDER_OUTPUT):
        os.makedirs(FOLDER_OUTPUT)
        print(f"📁 Folder '{FOLDER_OUTPUT}' berhasil dibuat.")

    # Ambil daftar file .mp4 di dalam folder vid
    daftar_video = [f for f in os.listdir(FOLDER_VIDEO) if f.endswith('.mp4')]
    
    if not daftar_video:
        print(f"⚠️ Tidak ada file .mp4 ditemukan di folder '{FOLDER_VIDEO}'.")
        return

    print(f"🎥 Ditemukan {len(daftar_video)} video. Memulai ekstraksi...\n")

    for nama_file in daftar_video:
        path_video = os.path.join(FOLDER_VIDEO, nama_file)
        nama_video_tanpa_ext = os.path.splitext(nama_file)[0] # Menghilangkan .mp4 untuk nama file
        
        cap = cv2.VideoCapture(path_video)
        
        if not cap.isOpened():
            print(f"❌ Gagal membuka video: {nama_file}")
            continue
        
        # Mendapatkan nilai FPS asli dari video
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Menghitung jarak antar frame (misal 30 FPS * 2 detik = ambil setiap frame ke-60)
        frame_interval = int(round(fps * DETIK_PER_FRAME))
        
        print(f"⏳ Memproses '{nama_file}' (FPS: {fps:.2f}, Ambil tiap {frame_interval} frame)...")
        
        frame_count = 0
        saved_count = 0
        
        while True:
            ret, frame = cap.read()
            
            # Jika video habis, keluar dari loop
            if not ret:
                break
            
            # Cek apakah ini frame yang harus diekstrak
            if frame_count % frame_interval == 0:
                # 1. Resize gambar agar ringan saat di-training
                frame_resized = cv2.resize(frame, TARGET_SIZE)
                
                # 2. Buat nama file yang rapi menggunakan string formatting
                nama_output = f"{nama_video_tanpa_ext}_{saved_count:03d}.jpg"
                path_output = os.path.join(FOLDER_OUTPUT, nama_output)
                
                # 3. Simpan gambar ke folder dataset_frames
                cv2.imwrite(path_output, frame_resized)
                saved_count += 1
            
            frame_count += 1
            
        cap.release()
        print(f"✅ Selesai! {saved_count} gambar berhasil diekstrak dari '{nama_file}'.\n")

    print("🎉 Ekstraksi selesai! Silakan cek folder 'dataset_frames'.")

if __name__ == "__main__":
    main()