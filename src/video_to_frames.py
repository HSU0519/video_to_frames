import sys
import os
import glob
import shutil
import subprocess
import platform
from pathlib import Path
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import cv2
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                               QGridLayout, QLabel, QLineEdit, QPushButton,
                               QFileDialog, QDoubleSpinBox, QSpinBox, QTextEdit,
                               QProgressBar, QMessageBox, QCheckBox, QComboBox,
                               QGroupBox, QFormLayout, QRadioButton, QButtonGroup,
                               QScrollArea)
from PySide6.QtCore import QThread, Signal, QSettings, Qt, QByteArray, QSize
from PySide6.QtGui import (QDragEnterEvent, QDropEvent, QIcon, QPixmap, QPainter)
from PySide6.QtSvg import QSvgRenderer


# ======================================================================
# 支援的影片副檔名(給轉圖片用 glob,給收集用 set)
# ======================================================================
VIDEO_EXTENSIONS_GLOB = ('*.mp4', '*.avi', '*.mkv', '*.mov', '*.wmv',
                         '*.flv', '*.webm', '*.m4v', '*.ts', '*.mts',
                         '*.3gp', '*.rmvb')
VIDEO_EXTENSIONS_SET = {
    '.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.webm',
    '.m4v', '.ts', '.mts', '.3gp', '.rmvb'
}


# ======================================================================
# SVG 圖示 (用於按鈕)
# ======================================================================
class Icons:
    FOLDER = """<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/>
    </svg>"""

    PLAY = """<svg viewBox="0 0 24 24" fill="{color}" stroke="{color}" stroke-width="2" stroke-linejoin="round">
        <polygon points="5 3 19 12 5 21 5 3"/>
    </svg>"""

    STOP = """<svg viewBox="0 0 24 24" fill="{color}" stroke="{color}" stroke-width="2" stroke-linejoin="round">
        <rect x="6" y="6" width="12" height="12" rx="2"/>
    </svg>"""

    SEARCH = """<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <circle cx="11" cy="11" r="8"/>
        <path d="m21 21-4.35-4.35"/>
    </svg>"""

    COLLECT = """<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
        <polyline points="7 10 12 15 17 10"/>
        <line x1="12" y1="15" x2="12" y2="3"/>
    </svg>"""

    OPEN_FOLDER = """<svg viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2v1"/>
        <path d="M2 10h20l-2 9H4l-2-9z"/>
    </svg>"""

    @staticmethod
    def make_icon(svg_str: str, color: str = "#333333", size: int = 18) -> QIcon:
        svg_data = svg_str.format(color=color).encode('utf-8')
        renderer = QSvgRenderer(QByteArray(svg_data))
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()
        return QIcon(pixmap)


# ======================================================================
# 中文路徑相容
# ======================================================================
def cv_imread(filepath):
    data = np.fromfile(filepath, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def cv_imwrite(filepath, img, params=None):
    ext = os.path.splitext(filepath)[1]
    if params is None:
        params = []
    result, buf = cv2.imencode(ext, img, params)
    if result:
        buf.tofile(filepath)
        return True
    return False


def cv_open_video(filepath):
    cap = cv2.VideoCapture(filepath)
    if cap.isOpened():
        return cap
    cap = cv2.VideoCapture(filepath, cv2.CAP_FFMPEG)
    if cap.isOpened():
        return cap
    if platform.system() == "Windows":
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(500)
            ctypes.windll.kernel32.GetShortPathNameW(filepath, buf, 500)
            short_path = buf.value
            if short_path:
                cap = cv2.VideoCapture(short_path)
                if cap.isOpened():
                    return cap
        except Exception:
            pass
    return cap


def calc_sharpness(frame):
    """用 Laplacian 變異數估計清晰度。
    對 4K+ 影片做輕微降採樣以加速 (1080p 以下保持原樣,
    避免影響使用者既有的門檻設定)。"""
    h = frame.shape[0]
    if h > 1200:
        scale = 1080.0 / h
        frame = cv2.resize(frame, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def find_videos(input_dir):
    """僅在指定資料夾的當層搜尋影片(不遞迴)。"""
    video_paths = []
    for ext in VIDEO_EXTENSIONS_GLOB:
        video_paths.extend(glob.glob(os.path.join(input_dir, ext)))
        video_paths.extend(glob.glob(os.path.join(input_dir, ext.upper())))
    return sorted(set(video_paths))


def format_size(size_bytes: int) -> str:
    size = float(size_bytes)
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} PB"


# ======================================================================
# 影片收集執行緒
# ======================================================================
class VideoCollectorThread(QThread):
    log_signal = Signal(str)
    progress_signal = Signal(int)  # 0~100
    finished_signal = Signal(bool, str)  # (成功與否, 收集後的目標資料夾)

    def __init__(self, source_dir: str, target_dir: str, action: str,
                 extensions: set, preview_only: bool = False,
                 exclude_keywords: list = None):
        super().__init__()
        self.source_dir = Path(source_dir)
        self.target_dir = Path(target_dir)
        self.action = action  # 'copy' or 'move'
        self.extensions = extensions
        self.preview_only = preview_only
        # 檔案路徑(相對於 source_dir)中包含這些關鍵字的影片會被跳過。
        # 大小寫不敏感。預設用於跳過 depth/深度影像。
        self.exclude_keywords = [
            kw.strip().lower() for kw in (exclude_keywords or []) if kw.strip()
        ]
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        self.log_signal.emit("🔍 遞迴掃描來源資料夾...")
        if self.exclude_keywords:
            self.log_signal.emit(
                f"   排除關鍵字: {', '.join(self.exclude_keywords)} (大小寫不敏感)"
            )

        try:
            all_videos = [
                p for p in self.source_dir.rglob('*')
                if p.is_file() and p.suffix.lower() in self.extensions
            ]
            video_files = []
            excluded_count = 0
            for p in all_videos:
                # 用「相對於來源」的路徑做比對,這樣資料夾名也會被檢查到
                # (例如 4-24拍攝/depth/xxx.mp4 會因為路徑含 "depth" 而被跳過)
                try:
                    rel = str(p.relative_to(self.source_dir)).lower()
                except ValueError:
                    rel = p.name.lower()
                if any(kw in rel for kw in self.exclude_keywords):
                    excluded_count += 1
                    continue
                video_files.append(p)
            if excluded_count > 0:
                self.log_signal.emit(
                    f"   已跳過 {excluded_count} 個含排除關鍵字的影片"
                )
        except Exception as e:
            self.log_signal.emit(f"❌ 掃描失敗: {e}")
            self.finished_signal.emit(False, "")
            return

        total = len(video_files)
        if total == 0:
            self.log_signal.emit("⚠️ 找不到任何符合條件的影片檔案")
            self.finished_signal.emit(False, "")
            return

        self.log_signal.emit(f"📁 找到 {total} 個影片檔案")

        if self.preview_only:
            self.log_signal.emit("\n【預覽模式】以下檔案將被處理:")
            total_size = 0
            for i, fp in enumerate(video_files):
                if self._is_cancelled:
                    break
                size = fp.stat().st_size
                total_size += size
                self.log_signal.emit(f"  {i+1}. {fp.name} ({format_size(size)})")
                self.progress_signal.emit(int((i + 1) / total * 100))
            self.log_signal.emit(
                f"\n📊 總計: {total} 個檔案, {format_size(total_size)}\n"
            )
            self.finished_signal.emit(True, "")
            return

        self.target_dir.mkdir(parents=True, exist_ok=True)
        action_text = "複製" if self.action == 'copy' else "移動"

        processed = 0
        total_bytes = 0
        errors = 0

        for i, fp in enumerate(video_files):
            if self._is_cancelled:
                self.log_signal.emit(f"\n⛔ 已取消 (已處理 {processed} 個檔案)")
                break

            # 處理檔名衝突
            target_path = self.target_dir / fp.name
            counter = 1
            while target_path.exists():
                target_path = self.target_dir / f"{fp.stem}_{counter}{fp.suffix}"
                counter += 1

            try:
                file_size = fp.stat().st_size
                if self.action == 'copy':
                    shutil.copy2(fp, target_path)
                else:
                    shutil.move(str(fp), str(target_path))
                processed += 1
                total_bytes += file_size
                self.log_signal.emit(
                    f"✅ {action_text}: {fp.name} ({format_size(file_size)})"
                )
            except Exception as e:
                errors += 1
                self.log_signal.emit(f"❌ {fp.name}: {e}")

            self.progress_signal.emit(int((i + 1) / total * 100))

        self.log_signal.emit("─" * 40)
        self.log_signal.emit(
            f"✨ 收集完成: {processed}/{total} 個檔案, 共 {format_size(total_bytes)}"
            + (f", {errors} 個錯誤" if errors else "")
        )
        self.finished_signal.emit(
            not self._is_cancelled and processed > 0,
            str(self.target_dir)
        )


# ======================================================================
# 影片轉圖片執行緒
# ======================================================================
class VideoExtractorThread(QThread):
    log_signal = Signal(str)
    progress_signal = Signal(int)
    frame_progress_signal = Signal(int)
    finished_signal = Signal()

    def __init__(self, input_dir, output_dir, interval_seconds,
                 blur_filter_enabled, blur_threshold,
                 output_format, jpg_quality, scale_percent):
        super().__init__()
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.interval_seconds = interval_seconds
        self.blur_filter_enabled = blur_filter_enabled
        self.blur_threshold = blur_threshold
        self.output_format = output_format
        self.jpg_quality = jpg_quality
        self.scale_percent = scale_percent
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        video_paths = find_videos(self.input_dir)
        total_videos = len(video_paths)

        if total_videos == 0:
            supported = ', '.join(e.replace('*', '') for e in VIDEO_EXTENSIONS_GLOB)
            self.log_signal.emit(
                f"錯誤: 在 {self.input_dir} 中找不到支援的影片。\n"
                f"支援格式: {supported}"
            )
            self.finished_signal.emit()
            return

        self.log_signal.emit(f"找到 {total_videos} 支影片,開始處理...")
        if self.blur_filter_enabled:
            self.log_signal.emit(
                f"🔍 模糊過濾已啟用 (門檻 {self.blur_threshold:.1f}):"
                f"每段窗口中挑選最清晰的一幀"
            )
        if self.scale_percent != 100:
            self.log_signal.emit(f"📐 縮放比例: {self.scale_percent}%")
        self.log_signal.emit(f"💾 輸出格式: {self.output_format.upper()}")
        self.log_signal.emit("-" * 40)

        total_saved_all = 0
        total_skipped_all = 0

        for i, video_path in enumerate(video_paths):
            if self._is_cancelled:
                self.log_signal.emit("\n⛔ 使用者已取消處理。")
                break

            video_name = os.path.splitext(os.path.basename(video_path))[0]
            video_output_dir = os.path.join(self.output_dir, video_name)
            if not os.path.exists(video_output_dir):
                os.makedirs(video_output_dir)

            try:
                saved, skipped = self._process_single_video(
                    video_path, video_name, video_output_dir, i, total_videos
                )
                total_saved_all += saved
                total_skipped_all += skipped
            except Exception as e:
                self.log_signal.emit(f"❌ {video_name} 處理失敗: {e}\n")

            self.progress_signal.emit(int(((i + 1) / total_videos) * 100))

        if self._is_cancelled:
            self.log_signal.emit(f"\n處理已中止。共擷取 {total_saved_all} 張圖片。")
        else:
            self.log_signal.emit(
                f"🎉 所有影片處理完畢!\n"
                f"   共擷取 {total_saved_all} 張圖片"
                + (f",有 {total_skipped_all} 段整段過模糊而略過" if total_skipped_all > 0 else "")
            )
        self.finished_signal.emit()

    def _process_single_video(self, video_path, video_name, video_output_dir,
                              video_index, total_videos):
        cap = cv_open_video(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"無法開啟影片: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_interval = max(1, int(fps * self.interval_seconds))

        self.log_signal.emit(f"處理中: {os.path.basename(video_path)}")
        self.log_signal.emit(f"  ▶ 尺寸: {width}x{height}, FPS: {fps:.2f}, 總幀數: {total_frames}")
        self.log_signal.emit(
            f"  ▶ 每 {self.interval_seconds} 秒截圖 (約每 {frame_interval} 幀)"
        )
        if self.blur_filter_enabled:
            self.log_signal.emit(
                f"  ▶ 將從每 {frame_interval} 幀的窗口中選出最清晰的一張"
            )

        if self.scale_percent != 100:
            out_w = int(width * self.scale_percent / 100)
            out_h = int(height * self.scale_percent / 100)
            self.log_signal.emit(f"  ▶ 輸出尺寸: {out_w}x{out_h}")
        else:
            out_w, out_h = width, height

        ext, encode_params = self._get_encode_params()

        sample_sharpness: list[float] = []  # 收集樣本以供使用者調參

        if self.blur_filter_enabled:
            saved_count, skipped_blur = self._extract_with_window_search(
                cap, video_name, video_output_dir, ext, encode_params,
                frame_interval, total_frames, out_w, out_h, sample_sharpness,
            )
        else:
            saved_count = self._extract_simple(
                cap, video_name, video_output_dir, ext, encode_params,
                frame_interval, total_frames, out_w, out_h,
            )
            skipped_blur = 0

        cap.release()
        self.frame_progress_signal.emit(100)

        if sample_sharpness:
            s = np.array(sample_sharpness)
            self.log_signal.emit(
                f"  📊 清晰度統計 (前 {len(s)} 幀): "
                f"min={s.min():.1f}, mean={s.mean():.1f}, "
                f"median={np.median(s):.1f}, max={s.max():.1f}"
            )
            self.log_signal.emit(
                f"     提示:若擷取結果偏模糊,可把門檻拉到接近此影片的 mean 或 median"
            )

        msg = f"✅ {video_name} 完成,共擷取 {saved_count} 張圖片。"
        if skipped_blur > 0:
            msg += f" (有 {skipped_blur} 段整段過模糊而略過)"
        self.log_signal.emit(msg + "\n")

        return saved_count, skipped_blur

    def _extract_with_window_search(
        self, cap, video_name, video_output_dir, ext, encode_params,
        frame_interval, total_frames, out_w, out_h, sample_sharpness,
    ):
        """模糊過濾啟用模式:逐幀計算清晰度,
        每 frame_interval 幀為一個窗口,從中選出最清晰的一幀儲存。
        若整段最清晰的一幀仍低於門檻,則整段略過。
        """
        saved_count = 0
        skipped_blur = 0
        frame_count = 0
        seg_index = 0

        best_frame = None
        best_sharpness = -1.0

        def flush_segment():
            nonlocal saved_count, skipped_blur, best_frame, best_sharpness
            if best_frame is None:
                return
            if best_sharpness >= self.blur_threshold:
                out_frame = best_frame
                if self.scale_percent != 100:
                    out_frame = cv2.resize(
                        out_frame, (out_w, out_h),
                        interpolation=cv2.INTER_AREA,
                    )
                output_filepath = os.path.join(
                    video_output_dir, f"{video_name}_{saved_count:04d}.{ext}"
                )
                if cv_imwrite(output_filepath, out_frame, encode_params):
                    if saved_count == 0:
                        self.log_signal.emit(f"  📂 儲存位置: {video_output_dir}")
                    saved_count += 1
                else:
                    self.log_signal.emit(f"  ⚠️ 寫入失敗: {output_filepath}")
            else:
                skipped_blur += 1
                if skipped_blur <= 3:
                    self.log_signal.emit(
                        f"  ⏭️ 第 {seg_index + 1} 段最清晰僅 {best_sharpness:.1f},"
                        f"低於門檻 {self.blur_threshold:.1f},整段略過"
                    )
                elif skipped_blur == 4:
                    self.log_signal.emit("  ⏭️ ...(後續略過訊息不再逐一顯示)")

        while cap.isOpened():
            if self._is_cancelled:
                break
            success, frame = cap.read()
            if not success:
                break

            sharpness = calc_sharpness(frame)
            if len(sample_sharpness) < 50:
                sample_sharpness.append(sharpness)

            if sharpness > best_sharpness:
                best_sharpness = sharpness
                # 複製避免某些 OpenCV 後端重用緩衝區
                best_frame = frame.copy()

            frame_count += 1

            # 段落結束 → 決定是否儲存
            if frame_count % frame_interval == 0:
                flush_segment()
                best_frame = None
                best_sharpness = -1.0
                seg_index += 1

            if total_frames > 0 and frame_count % 30 == 0:
                fp = min(100, int(frame_count / total_frames * 100))
                self.frame_progress_signal.emit(fp)

        # 處理結尾不足 frame_interval 的段落
        if not self._is_cancelled:
            flush_segment()

        return saved_count, skipped_blur

    def _extract_simple(
        self, cap, video_name, video_output_dir, ext, encode_params,
        frame_interval, total_frames, out_w, out_h,
    ):
        """模糊過濾關閉模式:每 frame_interval 幀直接擷取一幀(原始行為)。"""
        saved_count = 0
        frame_count = 0

        while cap.isOpened():
            if self._is_cancelled:
                break
            success, frame = cap.read()
            if not success:
                break

            if frame_count % frame_interval == 0:
                if self.scale_percent != 100:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                output_filepath = os.path.join(
                    video_output_dir, f"{video_name}_{saved_count:04d}.{ext}"
                )
                if cv_imwrite(output_filepath, frame, encode_params):
                    if saved_count == 0:
                        self.log_signal.emit(f"  📂 儲存位置: {video_output_dir}")
                    saved_count += 1
                else:
                    self.log_signal.emit(f"  ⚠️ 寫入失敗: {output_filepath}")

            frame_count += 1

            if total_frames > 0 and frame_count % 30 == 0:
                fp = min(100, int(frame_count / total_frames * 100))
                self.frame_progress_signal.emit(fp)

        return saved_count

    def _get_encode_params(self):
        if self.output_format == "png":
            return "png", [cv2.IMWRITE_PNG_COMPRESSION, 3]
        elif self.output_format == "webp":
            return "webp", [cv2.IMWRITE_WEBP_QUALITY, self.jpg_quality]
        else:
            return "jpg", [cv2.IMWRITE_JPEG_QUALITY, self.jpg_quality]


# ======================================================================
# 拖放支援的 LineEdit
# ======================================================================
class DragDropLineEdit(QLineEdit):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if os.path.isdir(path):
                self.setText(path)
            elif os.path.isfile(path):
                self.setText(os.path.dirname(path))


# ======================================================================
# 主視窗
# ======================================================================
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.settings = QSettings("VideoTool", "VideoToolMerged")
        self.extractor_thread = None
        self.collector_thread = None
        self.extension_checkboxes: dict[str, QCheckBox] = {}
        # 預先算好資料根目錄 (src 同層的 data),供 setup_ui 使用
        self._data_root = self._compute_data_root()
        self.setWindowTitle("影片批次處理工具 v3.2")
        self.resize(1600, 900)
        self.setAcceptDrops(True)
        self.setup_ui()
        self._apply_style()
        self._load_settings()

    @staticmethod
    def _compute_data_root() -> str:
        """自動偵測資料根目錄。

        慣例:程式放在 project/src/ 下,資料放在 project/data/ 下。
        所以從本檔案的位置往上跳一層,接 'data' 子資料夾。
        支援 PyInstaller 打包後的 .exe (用 sys.executable)。
        """
        if getattr(sys, 'frozen', False):
            base_dir = os.path.dirname(sys.executable)
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.abspath(os.path.join(os.path.dirname(base_dir), "data"))

    def _apply_style(self):
        """簡潔樸素的樣式"""
        self.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #c0c0c0;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QPushButton {
                padding: 6px 12px;
            }
        """)

    def setup_ui(self):
        # 外層只放捲軸 (避免內容塞不下時整個畫面爆出去)
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setFrameShape(QScrollArea.NoFrame)
        outer_layout.addWidget(scroll)

        content = QWidget()
        scroll.setWidget(content)

        layout = QVBoxLayout(content)

        # ============================================================
        # 📅 一條龍模式 (依日期自動完成「收集 → 擷取」整套流程)
        # ============================================================
        self.pipeline_group = QGroupBox(
            "📅 一條龍模式 (輸入日期一鍵完成「收集 → 擷取」)"
        )
        pipeline_layout = QVBoxLayout()

        # 說明文字
        pipeline_hint = QLabel(
            "資料夾結構慣例:\n"
            "  data/原始影像/{日期}拍攝/   ← 你手動放原始影像\n"
            "  data/影像收集/{日期}收集/   ← 自動建立,放收集後的影片\n"
            "  data/擷取影像/{日期}影像/   ← 自動建立,放擷取出的圖片"
        )
        pipeline_hint.setStyleSheet(
            "color: #555; background: #f5f5f5; padding: 6px; "
            "border-radius: 4px; font-size: 11px;"
        )
        pipeline_layout.addWidget(pipeline_hint)

        # 資料根目錄 (自動偵測,不需手動選擇)
        data_root_layout = QHBoxLayout()
        data_root_layout.addWidget(QLabel("資料根目錄:"))
        self.data_root_label = QLabel()
        # 顯示偵測到的路徑,並標示是否真的存在
        if os.path.isdir(self._data_root):
            self.data_root_label.setText(f"{self._data_root}   ✅ 已偵測")
        else:
            self.data_root_label.setText(
                f"{self._data_root}   ❌ 不存在 (請確認 src 同層有 data 資料夾)"
            )
        self.data_root_label.setStyleSheet(
            "color: #333; font-family: Consolas, Menlo, monospace; "
            "background: #f5f5f5; padding: 4px 8px; border-radius: 3px;"
        )
        # 讓使用者可以選取/複製這串路徑
        self.data_root_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        data_root_layout.addWidget(self.data_root_label, 1)
        pipeline_layout.addLayout(data_root_layout)

        # 日期 + 執行按鈕
        date_run_layout = QHBoxLayout()
        date_run_layout.addWidget(QLabel("日期:"))
        self.date_entry = QLineEdit()
        self.date_entry.setPlaceholderText("例如: 4-24")
        self.date_entry.setMaximumWidth(180)
        self.date_entry.returnPressed.connect(self._start_pipeline)
        date_run_layout.addWidget(self.date_entry)
        date_run_layout.addSpacing(10)

        self.pipeline_preview_btn = QPushButton(" 預覽路徑")
        self.pipeline_preview_btn.setIcon(Icons.make_icon(Icons.SEARCH))
        self.pipeline_preview_btn.clicked.connect(self._preview_pipeline_paths)
        date_run_layout.addWidget(self.pipeline_preview_btn)

        self.pipeline_run_btn = QPushButton(" 一鍵執行")
        self.pipeline_run_btn.setIcon(Icons.make_icon(Icons.PLAY))
        self.pipeline_run_btn.setMinimumHeight(34)
        self.pipeline_run_btn.setStyleSheet("font-weight: bold;")
        self.pipeline_run_btn.clicked.connect(self._start_pipeline)
        date_run_layout.addWidget(self.pipeline_run_btn)
        date_run_layout.addStretch()
        pipeline_layout.addLayout(date_run_layout)

        self.pipeline_group.setLayout(pipeline_layout)
        layout.addWidget(self.pipeline_group)

        # ============================================================
        # 影片收集區塊 (可啟用/停用)
        # ============================================================
        self.collect_group = QGroupBox("📥 影片收集 (選用:從多層資料夾蒐集影片)")
        self.collect_group.setCheckable(True)
        self.collect_group.setChecked(False)
        self.collect_group.toggled.connect(self._on_collect_toggled)

        collect_layout = QVBoxLayout()

        # 來源資料夾 (遞迴掃描)
        src_layout = QHBoxLayout()
        self.collect_src_entry = DragDropLineEdit()
        self.collect_src_entry.setPlaceholderText("選擇或拖曳來源資料夾 (會遞迴掃描子資料夾)...")
        self.collect_src_btn = QPushButton(" 瀏覽")
        self.collect_src_btn.setIcon(Icons.make_icon(Icons.FOLDER))
        self.collect_src_btn.setFixedWidth(90)
        self.collect_src_btn.clicked.connect(self._browse_collect_src)
        src_layout.addWidget(QLabel("來源資料夾:"))
        src_layout.addWidget(self.collect_src_entry)
        src_layout.addWidget(self.collect_src_btn)
        collect_layout.addLayout(src_layout)

        # 收集目標資料夾 (收集到這個資料夾,完成後會自動填入下方的「影片資料夾」)
        tgt_layout = QHBoxLayout()
        self.collect_tgt_entry = DragDropLineEdit()
        self.collect_tgt_entry.setPlaceholderText(
            "選擇或拖曳收集目標資料夾 (留空則自動使用下方「影片資料夾」)..."
        )
        self.collect_tgt_btn = QPushButton(" 瀏覽")
        self.collect_tgt_btn.setIcon(Icons.make_icon(Icons.FOLDER))
        self.collect_tgt_btn.setFixedWidth(90)
        self.collect_tgt_btn.clicked.connect(self._browse_collect_tgt)
        tgt_layout.addWidget(QLabel("收集目標:"))
        tgt_layout.addWidget(self.collect_tgt_entry)
        tgt_layout.addWidget(self.collect_tgt_btn)
        collect_layout.addLayout(tgt_layout)

        # 影片格式選擇
        ext_label = QLabel("要收集的影片格式:")
        collect_layout.addWidget(ext_label)

        ext_grid = QGridLayout()
        ext_grid.setSpacing(4)
        default_exts = sorted(VIDEO_EXTENSIONS_SET)
        for i, ext in enumerate(default_exts):
            cb = QCheckBox(ext)
            cb.setChecked(True)
            self.extension_checkboxes[ext] = cb
            row, col = divmod(i, 6)
            ext_grid.addWidget(cb, row, col)
        collect_layout.addLayout(ext_grid)

        # 全選 / 取消全選
        select_btn_layout = QHBoxLayout()
        select_all_btn = QPushButton("全選")
        select_all_btn.clicked.connect(lambda: self._toggle_all_extensions(True))
        select_none_btn = QPushButton("取消全選")
        select_none_btn.clicked.connect(lambda: self._toggle_all_extensions(False))
        select_btn_layout.addWidget(select_all_btn)
        select_btn_layout.addWidget(select_none_btn)
        select_btn_layout.addStretch()
        collect_layout.addLayout(select_btn_layout)

        # 排除關鍵字 (用來跳過 depth / 深度影像)
        exclude_layout = QHBoxLayout()
        self.exclude_entry = QLineEdit()
        self.exclude_entry.setPlaceholderText(
            "影片路徑(含資料夾名)中包含這些關鍵字的會被跳過,用逗號分隔"
        )
        self.exclude_entry.setText("depth, 深度")
        self.exclude_entry.setToolTip(
            "用來跳過不想處理的影片(例如深度影像)。\n"
            "比對的是「相對於來源資料夾」的完整路徑,大小寫不敏感。\n"
            "範例:填「depth, 深度」,則 4-24拍攝/depth/xxx.mp4 或\n"
            "      4-24拍攝/cam_depth_01.mp4 都會被跳過。\n"
            "留空則不過濾。"
        )
        exclude_layout.addWidget(QLabel("排除關鍵字:"))
        exclude_layout.addWidget(self.exclude_entry)
        collect_layout.addLayout(exclude_layout)

        # 操作模式
        action_layout = QHBoxLayout()
        action_layout.addWidget(QLabel("操作模式:"))
        self.radio_copy = QRadioButton("複製 (保留原檔)")
        self.radio_move = QRadioButton("移動 (刪除原檔)")
        self.radio_copy.setChecked(True)
        self.action_group = QButtonGroup()
        self.action_group.addButton(self.radio_copy)
        self.action_group.addButton(self.radio_move)
        action_layout.addWidget(self.radio_copy)
        action_layout.addWidget(self.radio_move)
        action_layout.addStretch()
        collect_layout.addLayout(action_layout)

        # 執行按鈕
        collect_btn_layout = QHBoxLayout()
        self.preview_btn = QPushButton(" 預覽")
        self.preview_btn.setIcon(Icons.make_icon(Icons.SEARCH))
        self.preview_btn.clicked.connect(self._start_preview)

        self.collect_btn = QPushButton(" 開始收集")
        self.collect_btn.setIcon(Icons.make_icon(Icons.COLLECT))
        self.collect_btn.clicked.connect(self._start_collect)

        self.collect_cancel_btn = QPushButton(" 取消收集")
        self.collect_cancel_btn.setIcon(Icons.make_icon(Icons.STOP))
        self.collect_cancel_btn.setEnabled(False)
        self.collect_cancel_btn.clicked.connect(self._cancel_collect)

        collect_btn_layout.addWidget(self.preview_btn)
        collect_btn_layout.addWidget(self.collect_btn)
        collect_btn_layout.addWidget(self.collect_cancel_btn)
        collect_layout.addLayout(collect_btn_layout)

        # 收集進度條
        collect_progress_layout = QHBoxLayout()
        collect_progress_layout.addWidget(QLabel("收集進度:"))
        self.collect_progress_bar = QProgressBar()
        self.collect_progress_bar.setValue(0)
        collect_progress_layout.addWidget(self.collect_progress_bar)
        collect_layout.addLayout(collect_progress_layout)

        self.collect_group.setLayout(collect_layout)
        layout.addWidget(self.collect_group)

        # ============================================================
        # 路徑設定
        # ============================================================
        path_group = QGroupBox("📂 路徑設定 (可直接拖曳資料夾)")
        path_layout = QVBoxLayout()

        input_layout = QHBoxLayout()
        self.input_entry = DragDropLineEdit()
        self.input_entry.setPlaceholderText(
            "選擇或拖曳影片資料夾 (若啟用收集,會自動填入收集後的資料夾)..."
        )
        self.input_btn = QPushButton(" 瀏覽")
        self.input_btn.setIcon(Icons.make_icon(Icons.FOLDER))
        self.input_btn.setFixedWidth(90)
        self.input_btn.clicked.connect(self.browse_input)
        input_layout.addWidget(QLabel("影片資料夾:"))
        input_layout.addWidget(self.input_entry)
        input_layout.addWidget(self.input_btn)
        path_layout.addLayout(input_layout)

        output_layout = QHBoxLayout()
        self.output_entry = DragDropLineEdit()
        self.output_entry.setPlaceholderText("選擇或拖曳輸出資料夾...")
        self.output_btn = QPushButton(" 瀏覽")
        self.output_btn.setIcon(Icons.make_icon(Icons.FOLDER))
        self.output_btn.setFixedWidth(90)
        self.output_btn.clicked.connect(self.browse_output)
        output_layout.addWidget(QLabel("輸出資料夾:"))
        output_layout.addWidget(self.output_entry)
        output_layout.addWidget(self.output_btn)
        path_layout.addLayout(output_layout)

        path_group.setLayout(path_layout)
        layout.addWidget(path_group)

        # ============================================================
        # 擷取設定
        # ============================================================
        settings_group = QGroupBox("⚙️ 擷取設定")
        settings_layout = QFormLayout()

        self.interval_spinbox = QDoubleSpinBox()
        self.interval_spinbox.setRange(0.1, 3600.0)
        self.interval_spinbox.setSingleStep(0.5)
        self.interval_spinbox.setValue(1.0)
        self.interval_spinbox.setSuffix(" 秒")
        settings_layout.addRow("截圖間隔 (每 N 秒截一張):", self.interval_spinbox)

        format_layout = QHBoxLayout()
        self.format_combo = QComboBox()
        self.format_combo.addItems(["JPG", "PNG", "WebP"])
        self.format_combo.currentTextChanged.connect(self._on_format_changed)
        format_layout.addWidget(self.format_combo)
        format_layout.addStretch()
        settings_layout.addRow("輸出格式:", format_layout)

        self.quality_spinbox = QSpinBox()
        self.quality_spinbox.setRange(1, 100)
        self.quality_spinbox.setValue(95)
        self.quality_spinbox.setSuffix(" %")
        self.quality_spinbox.setToolTip("JPG / WebP 的壓縮品質,PNG 時此設定無效。")
        self.quality_label = QLabel("壓縮品質:")
        settings_layout.addRow(self.quality_label, self.quality_spinbox)

        self.scale_spinbox = QSpinBox()
        self.scale_spinbox.setRange(10, 100)
        self.scale_spinbox.setValue(100)
        self.scale_spinbox.setSingleStep(10)
        self.scale_spinbox.setSuffix(" %")
        self.scale_spinbox.setToolTip("100% = 保持原始大小,50% = 長寬各縮一半。")
        settings_layout.addRow("輸出縮放比例:", self.scale_spinbox)

        settings_group.setLayout(settings_layout)
        layout.addWidget(settings_group)

        # ============================================================
        # 模糊過濾
        # ============================================================
        blur_group = QGroupBox("🔍 模糊過濾 (啟用時:每段窗口中挑選最清晰的一幀)")
        blur_layout = QHBoxLayout()

        self.blur_checkbox = QCheckBox("啟用")
        self.blur_checkbox.setChecked(True)
        self.blur_checkbox.toggled.connect(self._on_blur_toggled)

        self.blur_label = QLabel("門檻值:")
        self.blur_spinbox = QDoubleSpinBox()
        self.blur_spinbox.setRange(1.0, 10000.0)
        self.blur_spinbox.setSingleStep(10.0)
        self.blur_spinbox.setValue(150.0)
        self.blur_spinbox.setToolTip(
            "啟用時,每 N 秒會掃描整段幀並挑出 Laplacian 變異數最高的一張。\n"
            "若整段最清晰的一張仍低於此門檻,則整段略過。\n"
            "建議值:100~300 (數值越高過濾越嚴格)。\n"
            "可參考日誌中印出的「清晰度統計」(mean / median) 來決定。"
        )

        blur_layout.addWidget(self.blur_checkbox)
        blur_layout.addSpacing(10)
        blur_layout.addWidget(self.blur_label)
        blur_layout.addWidget(self.blur_spinbox)
        blur_layout.addStretch()

        blur_group.setLayout(blur_layout)
        layout.addWidget(blur_group)

        # ============================================================
        # 控制按鈕 (轉換相關)
        # ============================================================
        btn_layout = QHBoxLayout()
        self.start_btn = QPushButton(" 開始轉換")
        self.start_btn.setIcon(Icons.make_icon(Icons.PLAY))
        self.start_btn.setMinimumHeight(40)
        self.start_btn.clicked.connect(self.start_extraction)

        self.cancel_btn = QPushButton(" 取消")
        self.cancel_btn.setIcon(Icons.make_icon(Icons.STOP))
        self.cancel_btn.setMinimumHeight(40)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_extraction)

        btn_layout.addWidget(self.start_btn)
        btn_layout.addWidget(self.cancel_btn)

        self.open_folder_btn = QPushButton(" 開啟輸出資料夾")
        self.open_folder_btn.setIcon(Icons.make_icon(Icons.OPEN_FOLDER))
        self.open_folder_btn.setMinimumHeight(40)
        self.open_folder_btn.clicked.connect(self.open_output_folder)
        btn_layout.addWidget(self.open_folder_btn)
        layout.addLayout(btn_layout)

        # ============================================================
        # 轉換進度條
        # ============================================================
        progress_layout = QHBoxLayout()
        progress_layout.addWidget(QLabel("總進度:"))
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        progress_layout.addWidget(self.progress_bar)
        layout.addLayout(progress_layout)

        frame_progress_layout = QHBoxLayout()
        frame_progress_layout.addWidget(QLabel("目前影片:"))
        self.frame_progress_bar = QProgressBar()
        self.frame_progress_bar.setValue(0)
        frame_progress_layout.addWidget(self.frame_progress_bar)
        layout.addLayout(frame_progress_layout)

        # ============================================================
        # 日誌
        # ============================================================
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMinimumHeight(140)
        layout.addWidget(self.log_text)

        # 初始狀態:收集區塊預設關閉,內部元件停用
        self._on_collect_toggled(False)

    # ----------------------------------------------------------------
    # 收集區塊事件
    # ----------------------------------------------------------------
    def _on_collect_toggled(self, checked):
        # QGroupBox 勾選時會自動啟用/停用子控件
        pass

    def _browse_collect_src(self):
        start_dir = self.collect_src_entry.text() or ""
        folder = QFileDialog.getExistingDirectory(self, "選擇來源資料夾 (會遞迴掃描)", start_dir)
        if folder:
            self.collect_src_entry.setText(folder)

    def _browse_collect_tgt(self):
        start_dir = self.collect_tgt_entry.text() or self.input_entry.text() or ""
        folder = QFileDialog.getExistingDirectory(self, "選擇收集目標資料夾", start_dir)
        if folder:
            self.collect_tgt_entry.setText(folder)

    def _toggle_all_extensions(self, checked: bool):
        for cb in self.extension_checkboxes.values():
            cb.setChecked(checked)

    def _get_selected_extensions(self) -> set:
        return {ext for ext, cb in self.extension_checkboxes.items() if cb.isChecked()}

    def _validate_collect(self) -> bool:
        src = self.collect_src_entry.text().strip()
        tgt = self.collect_tgt_entry.text().strip() or self.input_entry.text().strip()

        if not src:
            QMessageBox.warning(self, "警告", "請設定「來源資料夾」!")
            return False
        if not os.path.isdir(src):
            QMessageBox.warning(self, "警告", f"來源資料夾不存在:\n{src}")
            return False
        if not tgt:
            QMessageBox.warning(
                self, "警告",
                "請設定「收集目標」資料夾\n"
                "(或填入下方的「影片資料夾」作為預設目標)!"
            )
            return False
        if os.path.abspath(src) == os.path.abspath(tgt):
            QMessageBox.warning(self, "警告", "來源和目標資料夾不能相同!")
            return False
        if not self._get_selected_extensions():
            QMessageBox.warning(self, "警告", "請至少選擇一種影片格式!")
            return False
        return True

    def _start_preview(self):
        if not self._validate_collect():
            return
        self._launch_collector(preview_only=True)

    def _start_collect(self):
        if not self._validate_collect():
            return

        if self.radio_move.isChecked():
            reply = QMessageBox.question(
                self, "確認移動",
                "您選擇了「移動」模式,原始檔案將被刪除。\n\n確定要繼續嗎?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return

        self._launch_collector(preview_only=False)

    def _launch_collector(self, preview_only: bool):
        if self.collector_thread and self.collector_thread.isRunning():
            return

        # 決定目標:優先使用收集目標,沒填則 fallback 到影片資料夾
        tgt_dir = (self.collect_tgt_entry.text().strip()
                   or self.input_entry.text().strip())

        self.collect_btn.setEnabled(False)
        self.preview_btn.setEnabled(False)
        self.collect_cancel_btn.setEnabled(True)
        self.collect_progress_bar.setValue(0)
        self.log_text.clear()

        self.collector_thread = VideoCollectorThread(
            source_dir=self.collect_src_entry.text().strip(),
            target_dir=tgt_dir,
            action='copy' if self.radio_copy.isChecked() else 'move',
            extensions=self._get_selected_extensions(),
            preview_only=preview_only,
            exclude_keywords=[
                kw.strip() for kw in self.exclude_entry.text().split(',')
                if kw.strip()
            ],
        )
        self.collector_thread.log_signal.connect(self.append_log)
        self.collector_thread.progress_signal.connect(self.collect_progress_bar.setValue)
        self.collector_thread.finished_signal.connect(self._collect_finished)
        self.collector_thread.start()

    def _cancel_collect(self):
        if self.collector_thread and self.collector_thread.isRunning():
            self.collector_thread.cancel()
            self.collect_cancel_btn.setEnabled(False)
            self.append_log("正在取消收集...")

    def _collect_finished(self, success: bool, target_dir: str):
        self.collect_btn.setEnabled(True)
        self.preview_btn.setEnabled(True)
        self.collect_cancel_btn.setEnabled(False)

        # 旗標:目前是否在 pipeline 模式中 (一鍵執行)
        in_pipeline = getattr(self, '_pipeline_mode', False)

        if success and target_dir:
            # 自動把收集的目標資料夾填入下方的「影片資料夾」,方便直接轉換
            if self.input_entry.text().strip() != target_dir:
                self.input_entry.setText(target_dir)
                self.append_log(f"📌 已將「影片資料夾」自動設為: {target_dir}")

            if in_pipeline:
                # Pipeline 模式:不問,直接接續執行擷取
                self._pipeline_mode = False
                self.append_log("\n" + "═" * 40)
                self.append_log("▶▶ 收集完成,接續執行影像擷取...")
                self.append_log("═" * 40 + "\n")
                self.start_extraction()
                return

            # 一般模式:仍然詢問使用者
            reply = QMessageBox.question(
                self, "收集完成",
                "影片收集完成!\n\n是否立即開始將收集到的影片轉換為圖片?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
            )
            if reply == QMessageBox.Yes:
                self.start_extraction()
        else:
            # 收集失敗或被取消;若在 pipeline 模式,清除旗標避免下次誤觸發
            if in_pipeline:
                self._pipeline_mode = False
                self.append_log("⛔ 一條龍流程因收集未完成而中止。")

    # ----------------------------------------------------------------
    # 一條龍模式
    # ----------------------------------------------------------------
    def _compute_pipeline_paths(self):
        """根據資料根目錄與日期算出三個對應路徑;若日期為空,回傳 None。"""
        date = self.date_entry.text().strip()
        if not date:
            return None
        return {
            'source':  os.path.join(self._data_root, "原始影像", f"{date}拍攝"),
            'collect': os.path.join(self._data_root, "影像收集", f"{date}收集"),
            'extract': os.path.join(self._data_root, "擷取影像", f"{date}影像"),
        }

    def _preview_pipeline_paths(self):
        paths = self._compute_pipeline_paths()
        if not paths:
            QMessageBox.warning(self, "警告", "請先填入「日期」!")
            return
        if not os.path.isdir(self._data_root):
            QMessageBox.warning(
                self, "錯誤",
                f"資料根目錄不存在:\n  {self._data_root}\n\n"
                "請確認此程式 (src 資料夾) 同層有 data 資料夾。"
            )
            return

        def status(p, must_exist):
            exists = os.path.isdir(p)
            if exists:
                return "✅ 存在"
            return "❌ 不存在 (必須先建立)" if must_exist else "🆕 將自動建立"

        msg = (
            f"📁 收集來源 (遞迴掃描):\n"
            f"  {paths['source']}\n"
            f"  {status(paths['source'], must_exist=True)}\n\n"
            f"📁 收集目標:\n"
            f"  {paths['collect']}\n"
            f"  {status(paths['collect'], must_exist=False)}\n\n"
            f"📁 擷取輸出:\n"
            f"  {paths['extract']}\n"
            f"  {status(paths['extract'], must_exist=False)}"
        )
        QMessageBox.information(self, "預覽路徑", msg)

    def _start_pipeline(self):
        # 若已在執行就不重啟
        if (self.collector_thread and self.collector_thread.isRunning()) or \
           (self.extractor_thread and self.extractor_thread.isRunning()):
            QMessageBox.information(self, "提示", "已有任務正在執行中,請先等待完成或取消。")
            return

        paths = self._compute_pipeline_paths()
        if not paths:
            QMessageBox.warning(self, "警告", "請先填入「日期」!")
            return

        if not os.path.isdir(self._data_root):
            QMessageBox.warning(
                self, "錯誤",
                f"資料根目錄不存在:\n  {self._data_root}\n\n"
                "請確認此程式 (src 資料夾) 同層有 data 資料夾。"
            )
            return

        if not os.path.isdir(paths['source']):
            QMessageBox.warning(
                self, "錯誤",
                f"找不到收集來源資料夾:\n  {paths['source']}\n\n"
                f"請確認 data/原始影像/{self.date_entry.text().strip()}拍攝/ 存在。"
            )
            return

        if not self._get_selected_extensions():
            QMessageBox.warning(self, "警告", "請至少在「影片收集」中選擇一種影片格式!")
            return

        # 自動填入下方的所有欄位,讓使用者看到實際路徑
        self.collect_group.setChecked(True)
        self.collect_src_entry.setText(paths['source'])
        self.collect_tgt_entry.setText(paths['collect'])
        self.input_entry.setText(paths['collect'])
        self.output_entry.setText(paths['extract'])

        # 啟動前先在日誌上明示流程
        self.log_text.clear()
        self.append_log("═" * 40)
        self.append_log(f"📅 一條龍模式啟動 — 日期: {self.date_entry.text().strip()}")
        self.append_log(f"   收集來源: {paths['source']}")
        self.append_log(f"   收集目標: {paths['collect']}")
        self.append_log(f"   擷取輸出: {paths['extract']}")
        self.append_log("═" * 40 + "\n")

        # 設旗標讓 _collect_finished 自動接續到 start_extraction
        self._pipeline_mode = True

        # 移動模式時仍保險地確認一次
        if self.radio_move.isChecked():
            reply = QMessageBox.question(
                self, "確認移動",
                "目前操作模式是「移動」,原始檔案將被刪除。\n\n要繼續嗎?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                self._pipeline_mode = False
                return

        self._launch_collector(preview_only=False)

    # ----------------------------------------------------------------
    # 設定存取
    # ----------------------------------------------------------------
    def _save_settings(self):
        self.settings.setValue("input_dir", self.input_entry.text())
        self.settings.setValue("output_dir", self.output_entry.text())
        self.settings.setValue("interval", self.interval_spinbox.value())
        self.settings.setValue("format", self.format_combo.currentText())
        self.settings.setValue("quality", self.quality_spinbox.value())
        self.settings.setValue("scale", self.scale_spinbox.value())
        self.settings.setValue("blur_enabled", self.blur_checkbox.isChecked())
        self.settings.setValue("blur_threshold", self.blur_spinbox.value())
        # 收集相關
        self.settings.setValue("collect_enabled", self.collect_group.isChecked())
        self.settings.setValue("collect_src", self.collect_src_entry.text())
        self.settings.setValue("collect_tgt", self.collect_tgt_entry.text())
        self.settings.setValue("collect_action",
                               "copy" if self.radio_copy.isChecked() else "move")
        self.settings.setValue("collect_exts", list(self._get_selected_extensions()))
        self.settings.setValue("exclude_keywords", self.exclude_entry.text())
        # 一條龍模式 (data_root 為自動偵測,不再儲存)
        self.settings.setValue("pipeline_date", self.date_entry.text())

    def _load_settings(self):
        if self.settings.contains("input_dir"):
            self.input_entry.setText(self.settings.value("input_dir", ""))
        if self.settings.contains("output_dir"):
            self.output_entry.setText(self.settings.value("output_dir", ""))
        if self.settings.contains("interval"):
            self.interval_spinbox.setValue(float(self.settings.value("interval", 1.0)))
        if self.settings.contains("format"):
            idx = self.format_combo.findText(self.settings.value("format", "JPG"))
            if idx >= 0:
                self.format_combo.setCurrentIndex(idx)
        if self.settings.contains("quality"):
            self.quality_spinbox.setValue(int(self.settings.value("quality", 95)))
        if self.settings.contains("scale"):
            self.scale_spinbox.setValue(int(self.settings.value("scale", 100)))
        if self.settings.contains("blur_enabled"):
            self.blur_checkbox.setChecked(
                self.settings.value("blur_enabled", True, type=bool)
            )
        if self.settings.contains("blur_threshold"):
            self.blur_spinbox.setValue(float(self.settings.value("blur_threshold", 150.0)))

        # 收集相關
        if self.settings.contains("collect_enabled"):
            self.collect_group.setChecked(
                self.settings.value("collect_enabled", False, type=bool)
            )
        if self.settings.contains("collect_src"):
            self.collect_src_entry.setText(self.settings.value("collect_src", ""))
        if self.settings.contains("collect_tgt"):
            self.collect_tgt_entry.setText(self.settings.value("collect_tgt", ""))
        if self.settings.contains("collect_action"):
            action = self.settings.value("collect_action", "copy")
            if action == "move":
                self.radio_move.setChecked(True)
            else:
                self.radio_copy.setChecked(True)
        if self.settings.contains("collect_exts"):
            saved_exts = self.settings.value("collect_exts", None)
            if saved_exts:
                for ext, cb in self.extension_checkboxes.items():
                    cb.setChecked(ext in saved_exts)
        if self.settings.contains("exclude_keywords"):
            self.exclude_entry.setText(
                self.settings.value("exclude_keywords", "depth, 深度")
            )
        # 一條龍模式 (data_root 為自動偵測,不需從設定載入)
        if self.settings.contains("pipeline_date"):
            self.date_entry.setText(self.settings.value("pipeline_date", ""))

    # ----------------------------------------------------------------
    # 轉換相關 UI 事件
    # ----------------------------------------------------------------
    def _on_format_changed(self, text):
        is_png = (text == "PNG")
        self.quality_spinbox.setEnabled(not is_png)
        self.quality_label.setEnabled(not is_png)

    def _on_blur_toggled(self, checked):
        self.blur_label.setEnabled(checked)
        self.blur_spinbox.setEnabled(checked)

    def browse_input(self):
        start_dir = self.input_entry.text() or ""
        folder = QFileDialog.getExistingDirectory(self, "選擇影片資料夾", start_dir)
        if folder:
            self.input_entry.setText(folder)

    def browse_output(self):
        start_dir = self.output_entry.text() or ""
        folder = QFileDialog.getExistingDirectory(self, "選擇圖片輸出資料夾", start_dir)
        if folder:
            self.output_entry.setText(folder)

    # ----------------------------------------------------------------
    # 轉換執行控制
    # ----------------------------------------------------------------
    def start_extraction(self):
        input_dir = self.input_entry.text().strip()
        output_dir = self.output_entry.text().strip()

        if not input_dir or not output_dir:
            QMessageBox.warning(self, "警告", "請先選擇影片資料夾與輸出資料夾!")
            return

        if not os.path.isdir(input_dir):
            QMessageBox.warning(self, "警告", f"影片資料夾不存在:\n{input_dir}")
            return

        if self.extractor_thread is not None and self.extractor_thread.isRunning():
            return

        self._save_settings()

        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress_bar.setValue(0)
        self.frame_progress_bar.setValue(0)

        self.extractor_thread = VideoExtractorThread(
            input_dir=input_dir,
            output_dir=output_dir,
            interval_seconds=self.interval_spinbox.value(),
            blur_filter_enabled=self.blur_checkbox.isChecked(),
            blur_threshold=self.blur_spinbox.value(),
            output_format=self.format_combo.currentText().lower(),
            jpg_quality=self.quality_spinbox.value(),
            scale_percent=self.scale_spinbox.value(),
        )
        self.extractor_thread.log_signal.connect(self.append_log)
        self.extractor_thread.progress_signal.connect(self.progress_bar.setValue)
        self.extractor_thread.frame_progress_signal.connect(self.frame_progress_bar.setValue)
        self.extractor_thread.finished_signal.connect(self.extraction_finished)
        self.extractor_thread.start()

    def cancel_extraction(self):
        if self.extractor_thread and self.extractor_thread.isRunning():
            self.extractor_thread.cancel()
            self.cancel_btn.setEnabled(False)
            self.append_log("正在取消,等待目前幀處理完畢...")

    def append_log(self, msg):
        self.log_text.append(msg)
        self.log_text.ensureCursorVisible()

    def extraction_finished(self):
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        output_dir = self.output_entry.text().strip()
        reply = QMessageBox.question(
            self, "完成",
            f"處理已結束!\n\n輸出資料夾:\n{output_dir}\n\n是否立即開啟輸出資料夾?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
        )
        if reply == QMessageBox.Yes:
            self.open_output_folder()

    def open_output_folder(self):
        folder = self.output_entry.text().strip()
        if not folder or not os.path.isdir(folder):
            QMessageBox.warning(self, "警告", "輸出資料夾不存在,請先執行轉換。")
            return
        system_name = platform.system()
        if system_name == "Windows":
            os.startfile(folder)
        elif system_name == "Darwin":
            subprocess.Popen(["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])

    def closeEvent(self, event):
        self._save_settings()
        for th in (self.extractor_thread, self.collector_thread):
            if th and th.isRunning():
                th.cancel()
                th.wait(3000)
        event.accept()


def _set_app_icon(app: QApplication, window: QWidget):
    """設定應用程式和視窗的圖示。

    會依序嘗試以下檔案 (放在程式同目錄):
      icon.ico, icon.png, app.ico, app.png
    找到就用,找不到就略過。
    """
    # 取得程式所在目錄 (支援 PyInstaller 打包)
    if getattr(sys, 'frozen', False):
        base_dir = os.path.dirname(sys.executable)
    else:
        base_dir = os.path.dirname(os.path.abspath(__file__))

    candidates = ['icon.ico', 'icon.png', 'app.ico', 'app.png']
    icon_path = None
    for name in candidates:
        p = os.path.join(base_dir, name)
        if os.path.isfile(p):
            icon_path = p
            break

    if icon_path is None:
        return

    icon = QIcon(icon_path)
    app.setWindowIcon(icon)    # 整個 App 的預設圖示
    window.setWindowIcon(icon) # 主視窗圖示 (工作列也吃這個)


def _set_windows_app_id():
    """Windows 專用:設定 AppUserModelID,讓工作列使用自訂圖示而不是 Python 的預設圖示。"""
    if platform.system() != "Windows":
        return
    try:
        import ctypes
        # 任意字串即可,但建議有層次結構: 公司.產品.子產品.版本
        app_id = "VideoTool.BatchProcessor.3.2"
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


if __name__ == "__main__":
    _set_windows_app_id()  # 必須在 QApplication 建立之前呼叫
    app = QApplication(sys.argv)
    window = MainWindow()
    _set_app_icon(app, window)
    window.show()
    sys.exit(app.exec())