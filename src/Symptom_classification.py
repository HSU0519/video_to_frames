"""
影像分類工具 v1.0
------------------------------------------------------------
從「擷取影像」資料夾讀圖片,逐張分類成 4 種病害或刪除。

慣例資料夾結構 (跟 video_tool.py 共用):
  project/
  ├─ src/                   ← 本程式放這
  └─ data/
     ├─ 擷取影像/
     │  └─ {date}影像/      ← 來源 (用 video_tool.py 產生)
     └─ 分類後/              ← 自動建立
        └─ {date}分類/
           ├─ Anthracnose/
           ├─ Erwinia/
           ├─ Fusarium/
           └─ Phytophthora/

鍵盤快速鍵 (圖片瀏覽時):
  1 / 2 / 3 / 4   →  分類成 Anthracnose / Erwinia / Fusarium / Phytophthora
  D / Delete      →  刪除目前圖片
  ←               →  上一張
  → / Space       →  跳過
  Z / Ctrl+Z      →  撤銷上一個動作 (僅複製/移動可撤銷)
"""

import sys
import os
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import cv2
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPushButton, QRadioButton,
                               QButtonGroup, QMessageBox, QTextEdit, QProgressBar)
from PySide6.QtCore import Qt, QSettings
from PySide6.QtGui import QPixmap, QImage, QKeySequence


# ======================================================================
# 設定
# ======================================================================
DISEASES = ["Anthracnose", "Erwinia", "Fusarium", "Phytophthora"]
DISEASE_COLORS = {
    "Anthracnose":  "#c0392b",
    "Erwinia":      "#d68910",
    "Fusarium":     "#229954",
    "Phytophthora": "#2874a6",
}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}


# ======================================================================
# 中文路徑相容
# ======================================================================
def cv_imread(filepath):
    data = np.fromfile(filepath, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_pixmap(path: str) -> Optional[QPixmap]:
    """穩健地載入圖片為 QPixmap。
    Qt 在 Windows 中文路徑下偶爾會失敗,退回 cv2 + numpy 讀。"""
    pixmap = QPixmap(path)
    if not pixmap.isNull():
        return pixmap
    img = cv_imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, ch = img.shape
    qimg = QImage(img.data, w, h, ch * w, QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


# ======================================================================
# 自動縮放的圖片顯示元件
# ======================================================================
class ImageView(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self._original_pixmap: Optional[QPixmap] = None
        self.setMinimumSize(500, 350)
        self.setStyleSheet(
            "background: #2b2b2b; color: #888; "
            "border: 1px solid #444; border-radius: 4px; font-size: 16px;"
        )
        self.setText("尚未載入圖片")

    def set_image(self, pixmap: Optional[QPixmap]):
        self._original_pixmap = pixmap
        if pixmap is None:
            self.setText("⚠️ 無法載入此圖片")
            return
        self._update_display()

    def clear_image(self, message: str = ""):
        self._original_pixmap = None
        self.clear()
        self.setText(message or "尚未載入圖片")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_display()

    def _update_display(self):
        if self._original_pixmap is None or self._original_pixmap.isNull():
            return
        # 留一點邊距
        target = self.size()
        target.setWidth(max(1, target.width() - 4))
        target.setHeight(max(1, target.height() - 4))
        scaled = self._original_pixmap.scaled(
            target, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.setPixmap(scaled)


# ======================================================================
# 主視窗
# ======================================================================
class ClassifierWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.settings = QSettings("VideoTool", "ImageClassifier")
        self._data_root = self._compute_data_root()

        self.image_paths: list[Path] = []
        self.current_index = 0
        self.history: list[dict] = []  # for undo
        self.stats = self._fresh_stats()
        self._delete_confirmed = False  # 第一次刪除時要確認

        self.setWindowTitle("影像分類工具 v1.0")
        self.resize(1280, 850)
        self._setup_ui()
        self._load_settings()
        self._refresh_image_view()

    # ----------------------------------------------------------------
    # 自動偵測資料根目錄 (與 video_tool.py 同邏輯)
    # ----------------------------------------------------------------
    @staticmethod
    def _compute_data_root() -> str:
        if getattr(sys, 'frozen', False):
            base_dir = os.path.dirname(sys.executable)
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.abspath(os.path.join(os.path.dirname(base_dir), "data"))

    @staticmethod
    def _fresh_stats() -> dict:
        s = {d: 0 for d in DISEASES}
        s['deleted'] = 0
        s['skipped'] = 0
        return s

    # ----------------------------------------------------------------
    # UI
    # ----------------------------------------------------------------
    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # ─── 資料根目錄 ─────────────────────────────────
        top = QHBoxLayout()
        top.addWidget(QLabel("資料根目錄:"))
        data_root_label = QLabel()
        if os.path.isdir(self._data_root):
            data_root_label.setText(f"{self._data_root}   ✅ 已偵測")
        else:
            data_root_label.setText(
                f"{self._data_root}   ❌ 不存在 (請確認 src 同層有 data 資料夾)"
            )
        data_root_label.setStyleSheet(
            "color: #333; font-family: Consolas, Menlo, monospace; "
            "background: #f5f5f5; padding: 4px 8px; border-radius: 3px;"
        )
        data_root_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        top.addWidget(data_root_label, 1)
        layout.addLayout(top)

        # ─── 日期 + 操作模式 + 載入 ──────────────────────
        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("日期:"))
        self.date_entry = QLineEdit()
        self.date_entry.setPlaceholderText("例如: 4-24 (對應 data/擷取影像/4-24影像/)")
        self.date_entry.setMaximumWidth(280)
        self.date_entry.returnPressed.connect(self._load_images)
        ctrl.addWidget(self.date_entry)

        ctrl.addSpacing(20)
        ctrl.addWidget(QLabel("操作模式:"))
        self.radio_copy = QRadioButton("複製 (保留原檔)")
        self.radio_move = QRadioButton("移動 (從來源移除)")
        self.radio_move.setChecked(True)  # 標註工作通常用移動,避免重複處理
        action_group = QButtonGroup(self)
        action_group.addButton(self.radio_copy)
        action_group.addButton(self.radio_move)
        ctrl.addWidget(self.radio_copy)
        ctrl.addWidget(self.radio_move)
        ctrl.addStretch()

        self.load_btn = QPushButton("📂 載入圖片")
        self.load_btn.setMinimumWidth(120)
        self.load_btn.setMinimumHeight(32)
        self.load_btn.clicked.connect(self._load_images)
        ctrl.addWidget(self.load_btn)
        layout.addLayout(ctrl)

        # ─── 統計列 + 進度條 ─────────────────────────────
        self.stats_label = QLabel("尚未載入圖片")
        self.stats_label.setStyleSheet("color: #444; padding: 4px 0; font-size: 12px;")
        layout.addWidget(self.stats_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximumHeight(14)
        layout.addWidget(self.progress_bar)

        # ─── 當前檔案路徑 ────────────────────────────────
        self.current_file_label = QLabel("—")
        self.current_file_label.setStyleSheet(
            "color: #666; font-family: Consolas, Menlo, monospace; "
            "padding: 2px 0; font-size: 11px;"
        )
        self.current_file_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.current_file_label)

        # ─── 圖片顯示 (主要區域) ─────────────────────────
        self.image_view = ImageView()
        layout.addWidget(self.image_view, 1)  # stretch=1 吃掉剩餘空間

        # ─── 分類按鈕 ────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.disease_btns: dict[str, QPushButton] = {}
        for i, disease in enumerate(DISEASES):
            btn = QPushButton(f"{disease}\n[{i + 1}]")
            btn.setMinimumHeight(64)
            btn.setStyleSheet(self._disease_btn_style(DISEASE_COLORS[disease]))
            btn.clicked.connect(lambda checked=False, d=disease: self._classify(d))
            self.disease_btns[disease] = btn
            btn_row.addWidget(btn)

        # 分隔
        sep = QLabel()
        sep.setFixedWidth(2)
        sep.setStyleSheet("background: #ccc;")
        btn_row.addWidget(sep)

        self.delete_btn = QPushButton("🗑 刪除\n[D]")
        self.delete_btn.setMinimumHeight(64)
        self.delete_btn.setStyleSheet(self._disease_btn_style("#555"))
        self.delete_btn.clicked.connect(self._delete)
        btn_row.addWidget(self.delete_btn)
        layout.addLayout(btn_row)

        # ─── 導覽按鈕 ────────────────────────────────────
        nav = QHBoxLayout()
        self.prev_btn = QPushButton("← 上一張")
        self.prev_btn.clicked.connect(self._prev)
        self.skip_btn = QPushButton("跳過 → [Space]")
        self.skip_btn.clicked.connect(self._skip)
        self.undo_btn = QPushButton("↺ 撤銷 [Z]")
        self.undo_btn.clicked.connect(self._undo)
        self.open_target_btn = QPushButton("📁 開啟分類資料夾")
        self.open_target_btn.clicked.connect(self._open_target_folder)
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.skip_btn)
        nav.addStretch()
        nav.addWidget(self.undo_btn)
        nav.addWidget(self.open_target_btn)
        layout.addLayout(nav)

        # ─── 日誌 ────────────────────────────────────────
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(110)
        layout.addWidget(self.log_text)

        # 焦點:讓主視窗能收到鍵盤事件 (而不是被 LineEdit 吃掉)
        self.setFocusPolicy(Qt.StrongFocus)

    @staticmethod
    def _disease_btn_style(color: str) -> str:
        return f"""
            QPushButton {{
                background-color: {color};
                color: white;
                font-weight: bold;
                font-size: 14px;
                border-radius: 5px;
                padding: 8px;
                border: 0;
            }}
            QPushButton:hover {{
                background-color: {color};
                border: 2px solid white;
            }}
            QPushButton:pressed {{
                padding-top: 10px;
            }}
            QPushButton:disabled {{
                background-color: #bbb;
                color: #eee;
            }}
        """

    # ----------------------------------------------------------------
    # 鍵盤事件 (避開 LineEdit 等文字框,以免在輸入日期時誤觸發)
    # ----------------------------------------------------------------
    def keyPressEvent(self, event):
        focus = QApplication.focusWidget()
        if isinstance(focus, (QLineEdit, QTextEdit)):
            super().keyPressEvent(event)
            return

        key = event.key()
        text = event.text().lower()
        modifiers = event.modifiers()

        # 1-4 → 病害分類
        for i, disease in enumerate(DISEASES):
            if text == str(i + 1):
                self._classify(disease)
                return

        if text == 'd' or key == Qt.Key_Delete:
            self._delete()
            return
        if key == Qt.Key_Left:
            self._prev()
            return
        if key in (Qt.Key_Right, Qt.Key_Space):
            self._skip()
            return
        if text == 'z' or (key == Qt.Key_Z and (modifiers & Qt.ControlModifier)):
            self._undo()
            return

        super().keyPressEvent(event)

    # ----------------------------------------------------------------
    # 載入圖片
    # ----------------------------------------------------------------
    def _load_images(self):
        date = self.date_entry.text().strip()
        if not date:
            QMessageBox.warning(self, "警告", "請先輸入日期!")
            self.date_entry.setFocus()
            return

        if not os.path.isdir(self._data_root):
            QMessageBox.warning(
                self, "錯誤",
                f"資料根目錄不存在:\n  {self._data_root}\n\n"
                "請確認此程式 (src 資料夾) 同層有 data 資料夾。"
            )
            return

        source_dir = Path(self._data_root) / "擷取影像" / f"{date}影像"
        if not source_dir.is_dir():
            QMessageBox.warning(
                self, "錯誤",
                f"找不到圖片資料夾:\n  {source_dir}\n\n"
                f"請確認 data/擷取影像/{date}影像/ 存在\n"
                "(這通常是 video_tool.py 一條龍模式的輸出)。"
            )
            return

        # 遞迴掃描所有圖片
        paths = sorted([
            p for p in source_dir.rglob('*')
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ])

        if not paths:
            QMessageBox.information(
                self, "提示", f"在以下路徑找不到任何圖片:\n  {source_dir}"
            )
            return

        self.image_paths = paths
        self.current_index = 0
        self.history.clear()
        self.stats = self._fresh_stats()
        self._delete_confirmed = False

        self.log_text.clear()
        self.append_log(f"📂 已載入 {len(paths)} 張圖片自:")
        self.append_log(f"   {source_dir}")
        self.append_log(
            "鍵盤: 1/2/3/4=分類, D=刪除, ←=上一張, →/Space=跳過, Z=撤銷"
        )
        self._refresh_image_view()
        self.setFocus()  # 把焦點搶回主視窗,讓鍵盤馬上能用

    # ----------------------------------------------------------------
    # 分類 / 刪除 / 撤銷 / 導覽
    # ----------------------------------------------------------------
    def _classify(self, disease: str):
        if not self._has_current():
            return
        date = self.date_entry.text().strip()
        if not date:
            return

        target_dir = Path(self._data_root) / "分類後" / f"{date}分類" / disease
        target_dir.mkdir(parents=True, exist_ok=True)

        src = self.image_paths[self.current_index]
        target_path = self._unique_path(target_dir / src.name)
        action = 'move' if self.radio_move.isChecked() else 'copy'

        try:
            if action == 'move':
                shutil.move(str(src), str(target_path))
            else:
                shutil.copy2(str(src), str(target_path))
        except Exception as e:
            QMessageBox.warning(self, "錯誤", f"檔案操作失敗:\n{e}")
            return

        self.history.append({
            'action': action, 'src': str(src),
            'dst': str(target_path), 'category': disease,
        })
        self.stats[disease] += 1
        icon = "📋" if action == 'copy' else "➡️"
        verb = "複製" if action == 'copy' else "移動"
        self.append_log(f"{icon} [{disease}] {verb}: {src.name}")
        self._advance()

    def _delete(self):
        if not self._has_current():
            return
        src = self.image_paths[self.current_index]

        if not self._delete_confirmed:
            reply = QMessageBox.question(
                self, "確認刪除",
                f"確定要刪除這張圖片嗎?\n\n  {src.name}\n\n"
                "⚠️ 會直接從硬碟刪除,且「撤銷」無法還原。\n"
                "之後同一個 session 的刪除不會再詢問。",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return
            self._delete_confirmed = True

        try:
            os.remove(str(src))
        except Exception as e:
            QMessageBox.warning(self, "錯誤", f"刪除失敗:\n{e}")
            return

        self.history.append({
            'action': 'delete', 'src': str(src), 'dst': None, 'category': None,
        })
        self.stats['deleted'] += 1
        self.append_log(f"🗑 刪除: {src.name}")
        self._advance()

    def _undo(self):
        if not self.history:
            self.append_log("⚠️ 沒有可撤銷的動作")
            return
        last = self.history[-1]
        action = last['action']

        if action == 'delete':
            self.append_log("⚠️ 刪除動作無法撤銷 (檔案已從硬碟移除)")
            return

        try:
            if action == 'copy':
                # 把複製出去的檔案刪掉
                if os.path.exists(last['dst']):
                    os.remove(last['dst'])
            elif action == 'move':
                # 移回原本位置
                Path(last['src']).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(last['dst'], last['src'])
        except Exception as e:
            QMessageBox.warning(self, "錯誤", f"撤銷失敗:\n{e}")
            return

        self.history.pop()
        self.stats[last['category']] -= 1
        # 退回上一張 (撤銷後重看)
        self.current_index = max(0, self.current_index - 1)
        self.append_log(f"↺ 已撤銷: {os.path.basename(last['src'])}")
        self._refresh_image_view()

    def _prev(self):
        if not self.image_paths or self.current_index == 0:
            return
        self.current_index -= 1
        self._refresh_image_view()

    def _skip(self):
        if not self._has_current():
            return
        self.stats['skipped'] += 1
        self.append_log(
            f"⏭️ 跳過: {self.image_paths[self.current_index].name}"
        )
        self._advance()

    def _advance(self):
        self.current_index += 1
        if self.current_index >= len(self.image_paths):
            self._refresh_image_view()
            self._show_completion()
        else:
            self._refresh_image_view()

    # ----------------------------------------------------------------
    # 顯示更新 / 輔助
    # ----------------------------------------------------------------
    def _has_current(self) -> bool:
        return bool(self.image_paths) and 0 <= self.current_index < len(self.image_paths)

    @staticmethod
    def _unique_path(path: Path) -> Path:
        """目標檔名衝突時自動加 _1, _2..."""
        if not path.exists():
            return path
        stem, suffix, parent = path.stem, path.suffix, path.parent
        n = 1
        while True:
            candidate = parent / f"{stem}_{n}{suffix}"
            if not candidate.exists():
                return candidate
            n += 1

    def _refresh_image_view(self):
        total = len(self.image_paths)
        if total == 0:
            self.image_view.clear_image("尚未載入圖片")
            self.current_file_label.setText("—")
            self.progress_bar.setValue(0)
            self.stats_label.setText("尚未載入圖片")
            self._update_buttons(enabled=False)
            return

        if self.current_index >= total:
            self.image_view.clear_image("🎉 全部處理完畢!")
            self.current_file_label.setText("—")
            self.progress_bar.setValue(100)
            self._update_buttons(enabled=False)
        else:
            path = self.image_paths[self.current_index]
            pixmap = load_pixmap(str(path))
            self.image_view.set_image(pixmap)
            try:
                rel = path.relative_to(self._data_root)
                display_path = str(rel)
            except ValueError:
                display_path = str(path)
            self.current_file_label.setText(f"📄 {display_path}")
            self.progress_bar.setValue(int((self.current_index / total) * 100))
            self._update_buttons(enabled=True)

        self._update_stats_label()

    def _update_buttons(self, enabled: bool):
        for btn in self.disease_btns.values():
            btn.setEnabled(enabled)
        self.delete_btn.setEnabled(enabled)
        self.skip_btn.setEnabled(enabled)
        self.prev_btn.setEnabled(bool(self.image_paths) and self.current_index > 0)
        # 撤銷只在有非刪除歷史時可用
        can_undo = any(h['action'] != 'delete' for h in self.history)
        self.undo_btn.setEnabled(can_undo)

    def _update_stats_label(self):
        total = len(self.image_paths)
        if total == 0:
            return
        idx = min(self.current_index, total)
        remaining = max(0, total - idx)
        parts = [f"📊 {idx}/{total} (剩 {remaining})"]
        for d in DISEASES:
            if self.stats[d] > 0:
                parts.append(f"{d}: {self.stats[d]}")
        if self.stats['deleted'] > 0:
            parts.append(f"刪除: {self.stats['deleted']}")
        if self.stats['skipped'] > 0:
            parts.append(f"跳過: {self.stats['skipped']}")
        self.stats_label.setText("    ".join(parts))

    def _show_completion(self):
        msg = "🎉 全部圖片處理完畢!\n\n"
        for d in DISEASES:
            msg += f"  {d}: {self.stats[d]}\n"
        msg += f"  刪除: {self.stats['deleted']}\n"
        msg += f"  跳過: {self.stats['skipped']}\n\n"
        date = self.date_entry.text().strip()
        target = Path(self._data_root) / "分類後" / f"{date}分類"
        msg += f"輸出資料夾: {target}"
        QMessageBox.information(self, "完成", msg)

    def _open_target_folder(self):
        date = self.date_entry.text().strip()
        if not date:
            QMessageBox.information(self, "提示", "請先輸入日期。")
            return
        target = Path(self._data_root) / "分類後" / f"{date}分類"
        if not target.is_dir():
            QMessageBox.information(
                self, "提示",
                f"資料夾尚未建立:\n{target}\n\n(分類至少一張後就會自動建立)"
            )
            return
        import platform
        import subprocess
        system = platform.system()
        if system == "Windows":
            os.startfile(str(target))
        elif system == "Darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])

    def append_log(self, msg: str):
        self.log_text.append(msg)
        self.log_text.ensureCursorVisible()

    # ----------------------------------------------------------------
    # 設定持久化
    # ----------------------------------------------------------------
    def _save_settings(self):
        self.settings.setValue("date", self.date_entry.text())
        self.settings.setValue(
            "action", "move" if self.radio_move.isChecked() else "copy"
        )

    def _load_settings(self):
        if self.settings.contains("date"):
            self.date_entry.setText(self.settings.value("date", ""))
        if self.settings.contains("action"):
            if self.settings.value("action", "move") == "copy":
                self.radio_copy.setChecked(True)
            else:
                self.radio_move.setChecked(True)

    def closeEvent(self, event):
        self._save_settings()
        event.accept()


# ======================================================================
# 程式進入點
# ======================================================================
def _set_windows_app_id():
    import platform
    if platform.system() != "Windows":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "VideoTool.ImageClassifier.1.0"
        )
    except Exception:
        pass


if __name__ == "__main__":
    _set_windows_app_id()
    app = QApplication(sys.argv)
    window = ClassifierWindow()
    window.show()
    sys.exit(app.exec())