'''
Created on 2025/02/15

@author: kento
'''
import cv2
import os
import numpy as np
import tkinter as tk
from tkinter import Label
from PIL import Image, ImageTk, ImageGrab
import logging
from concurrent.futures import ThreadPoolExecutor
import datetime
import logging
import time

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("match_log.txt", mode="a")]
)

# カメラ設定
cap = cv2.VideoCapture('/dev/video0')  # カメラデバイスを設定
if not cap.isOpened():
    logging.error("カメラを開けません。デバイスを確認してください。")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)  # 解像度設定
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)

# 評価枠の設定（初期値）
evaluation_rect_positions = [
    # position1-6_A
    [5, 225, 100, 100], 
    [5, 0, 100, 100], 
    [265, 225, 100, 100], 
    [265, 0, 100, 100], 
    [525, 225, 100, 100], 
    [525, 0, 100, 100], 
    # position1-6_B
    [140, 330, 100, 100], 
    [140, 90, 100, 100], 
    [400, 330, 100, 100], 
    [400, 90, 100, 100], 
    [660, 330, 100, 100], 
    [660, 90, 100, 100]
] 

evaluation_rect_index = 0  # 最初の評価枠位置を選択
frame_skip = 1  # フレームスキップ間隔
frame_count = 0  # フレームカウント初期化
last_frame = None  # 最後に取得したフレーム
raw_frame = None  # 評価情報描画前のフレーム
recording = False  # 録画状態フラグ
video_writer = None  # 動画ライターオブジェクト
evaluation_active = True  # 評価機能が有効かどうか

# 評価結果のカウント
ok_count = 0  # 連続OKカウント
ng_count = 0  # 連続NGカウント
max_ok_count = 5  # 連続OK回数
max_ng_count = 5  # 連続NG回数
not_decided_count = 0  # 判断できなかった回数

# 画像・動画保存用のフォルダ設定
base_folder = "/home/kento/Feature-basedImageRecognition/ProjectFolder/Insulator DFR5-70204/image"
ok_folder = os.path.join(base_folder, "OK_image")
ng_folder = os.path.join(base_folder, "NG_image")
evaluation_folder = os.path.join(base_folder, "Evaluation_image")
video_folder = "/home/kento/Feature-basedImageRecognition/ProjectFolder/Insulator DFR5-70204/video"
os.makedirs(video_folder, exist_ok=True)
os.makedirs(ok_folder, exist_ok=True)
os.makedirs(ng_folder, exist_ok=True)
os.makedirs(evaluation_folder, exist_ok=True)

# ORB特徴量の初期化
def initialize_orb():
    return cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, edgeThreshold=15, patchSize=31)

orb = initialize_orb()

# 画像前処理関数（ヒストグラム均一化）
def preprocess_image(image):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    equalized = cv2.equalizeHist(gray)
    return equalized

# テンプレート画像のロード
def load_templates(folder):
    templates = []
    keypoints_descriptors = []
    for filename in os.listdir(folder):
        if filename.endswith(('.jpg', '.png')):
            filepath = os.path.join(folder, filename)
            image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if image is not None:
                processed_image = preprocess_image(image)
                kp, des = orb.detectAndCompute(processed_image, None)
                templates.append(processed_image)
                keypoints_descriptors.append((kp, des))
           
            else:
                logging.warning(f"無効なテンプレートファイルをスキップ: {filepath}")
    return templates, keypoints_descriptors

# OKとNGテンプレートのロード
# 評価枠位置ごとのテンプレートロード時にログを追加
# OKとNGテンプレートのロード
def load_current_templates():
    position_number = evaluation_rect_index + 1  # 評価枠の位置番号（1から開始）
    
    # position番号に基づいてAまたはBのフォルダを選択
    if position_number <= 6:  # position1〜6はA
        ok_folder_current = os.path.join(ok_folder, f"position{position_number}_A")
        ng_folder_current = os.path.join(ng_folder, f"position{position_number}_A")
    else:  # position7〜12はB
        ok_folder_current = os.path.join(ok_folder, f"position{position_number - 6}_B")
        ng_folder_current = os.path.join(ng_folder, f"position{position_number - 6}_B")

    # OKテンプレートのロード
    ok_templates, ok_kp_des = load_templates(ok_folder_current)
    # NGテンプレートのロード
    ng_templates, ng_kp_des = load_templates(ng_folder_current)
    
    return ok_templates, ok_kp_des, ng_templates, ng_kp_des

# 特徴点マッチング関数
def match_features(region, kp_des_templates):
    processed_region = preprocess_image(region)
    kp2, des2 = orb.detectAndCompute(processed_region, None)
    if des2 is None or len(des2) == 0:
        return 0

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    max_matches = 0

    for kp1, des1 in kp_des_templates:
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)
        num_good_matches = len([m for m in matches if m.distance < 40])  # 距離が50以下を「良いマッチ」と見なす
        max_matches = max(max_matches, num_good_matches)

    # マッチ数を0～100にスケール
    scaled_matches = min(100, int((max_matches / 100) * 100))
    return scaled_matches

# Tkinterウィンドウ設定
root = tk.Tk()
root.title("Template Matching System")  # ウィンドウタイトル
root.geometry("1024x768")  # ウィンドウサイズ
root.resizable(False, False)  # ウィンドウのリサイズを無効に

# カメラ映像表示用のCanvas
camera_canvas = tk.Canvas(root, width=800, height=600, bg="black")
camera_canvas.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

# 不具合ガイドラベルA
defective_labelA = Label(
    root,
    text="Short：Elastmer",
    font=("Consolas", 9, "bold"),
    fg="white",
    bg="gray",
    relief="raised",
    width=15, height=1,
    padx=0,
    pady=10
)
defective_labelA.place(relx=0.895, rely=0.115, anchor=tk.NW)

# 不具合ガイドラベルB
defective_labelB = Label(
    root,
     text="Short：Grip",
    font=("Consolas", 9, "bold"),
    fg="white",
    bg="gray",
    relief="raised",
    width=15, height=1,
    padx=0,
    pady=10
)
defective_labelB.place(relx=0.895, rely=0.425, anchor=tk.NW)

# プロジェクト名
header_label = Label(root, text="Insulator:DFR5-70204", font=("Consolas", 20, "bold"), fg="white", bg="blue")
header_label.place(relx=0.5, rely=0.05, anchor=tk.CENTER)

# 操作ガイドラベル
guide_label = Label(
    root,
    text="Operation Guide",
    font=("Consolas", 10, "bold"),
    fg="white",
    bg="gray",
    relief="raised",
    width=15, height=1,
    padx=0,
    pady=10
)
guide_label.place(relx=0.01, rely=0.95, anchor=tk.NW)

details_label = Label(
    root, 
    text="'o': Save OKimage, 'n': Save NGimage, 'c': Save Screenshot, 'm': Save Video, 'r': Re-evaluate, 'q': Exit", 
    font=("Consolas", 11, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=110, height=1,
    padx=0,
    pady=10
)
details_label.place(relx=0.12, rely=0.95, anchor=tk.NW)

# 評価状態ラベルを追加（評価中、評価完了）
status_label = Label(root, text="Under evaluation. position1", font=("Consolas", 16, "bold"), bg="lightgreen", width=40, height=1)
status_label.place(relx=0.5, rely=0.92, anchor=tk.CENTER)
# 現在の評価枠位置を表示
status_label.config(text=f"Under evaluation. position{evaluation_rect_index + 1}", bg="lightgreen")  # 現在の評価枠を表示

# 結果表示ラベル（現在の評価結果）
result_label_current = Label(root, text="", anchor="center", font=("Consolas", 16, "bold"), bg="white", width=4)
result_label_current.place(relx=0.1, rely=0.05, anchor=tk.NW)

resultname_label = Label(
    root, 
    text="Rating:", 
    font=("Consolas", 15, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=8, height=1,
    padx=0,
    pady=10
)
resultname_label.place(relx=0.009, rely=0.04, anchor=tk.NW)

# 最終結果表示ラベル（1つ目の評価）
result_position1_A = Label(root, text="", font=("Consolas", 16, "bold"), bg="white", width=3)
result_position1_A.place(relx=0.995, rely=0.20, anchor=tk.SE)

label_position1_A= Label(
    root, 
    text="position1_A:", 
    font=("Consolas", 8, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=12, height=1,
    padx=0,
    pady=10
)
label_position1_A.place(relx=0.895, rely=0.17, anchor=tk.NW)

# 最終結果表示ラベル（2つ目の評価）
result_position2_A = Label(root, text="", font=("Consolas", 16, "bold"), bg="white", width=3)
result_position2_A.place(relx=0.995, rely=0.24, anchor=tk.SE)

label_position2_A= Label(
    root, 
    text="position2_A:", 
    font=("Consolas", 8, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=12, height=1,
    padx=0,
    pady=10
)
label_position2_A.place(relx=0.895, rely=0.21, anchor=tk.NW)

# 最終結果表示ラベル（3つ目の評価）
result_position3_A = Label(root, text="", font=("Consolas", 16, "bold"), bg="white", width=3)
result_position3_A.place(relx=0.995, rely=0.28, anchor=tk.SE)

label_position3_A= Label(
    root, 
    text="position3_A:", 
    font=("Consolas", 8, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=12, height=1,
    padx=0,
    pady=10
)
label_position3_A.place(relx=0.895, rely=0.25, anchor=tk.NW)

# 最終結果表示ラベル（4つ目の評価）
result_position4_A = Label(root, text="", font=("Consolas", 16, "bold"), bg="white", width=3)
result_position4_A.place(relx=0.995, rely=0.32, anchor=tk.SE)

label_position4_A= Label(
    root, 
    text="position4_A:", 
    font=("Consolas", 8, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=12, height=1,
    padx=0,
    pady=10
)
label_position4_A.place(relx=0.895, rely=0.29, anchor=tk.NW)

# 最終結果表示ラベル（5つ目の評価）
result_position5_A = Label(root, text="", font=("Consolas", 16, "bold"), bg="white", width=3)
result_position5_A.place(relx=0.995, rely=0.36, anchor=tk.SE)

label_position5_A= Label(
    root, 
    text="position5_A:", 
    font=("Consolas", 8, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=12, height=1,
    padx=0,
    pady=10
)
label_position5_A.place(relx=0.895, rely=0.33, anchor=tk.NW)

# 最終結果表示ラベル（6つ目の評価）
result_position6_A = Label(root, text="", font=("Consolas", 16, "bold"), bg="white", width=3)
result_position6_A.place(relx=0.995, rely=0.40, anchor=tk.SE)

label_position6_A= Label(
    root, 
    text="position6_A:", 
    font=("Consolas", 8, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=12, height=1,
    padx=0,
    pady=10
)
label_position6_A.place(relx=0.895, rely=0.37, anchor=tk.NW)

# 最終結果表示ラベル（7つ目の評価）
result_position1_B = Label(root, text="", font=("Consolas", 16, "bold"), bg="white", width=3)
result_position1_B.place(relx=0.995, rely=0.51, anchor=tk.SE)

label_position1_B= Label(
    root, 
    text="position1_B:", 
    font=("Consolas", 8, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=12, height=1,
    padx=0,
    pady=10
)
label_position1_B.place(relx=0.895, rely=0.48, anchor=tk.NW)

# 最終結果表示ラベル（8つ目の評価）
result_position2_B = Label(root, text="", font=("Consolas", 16, "bold"), bg="white", width=3)
result_position2_B.place(relx=0.995, rely=0.55, anchor=tk.SE)

label_position2_B= Label(
    root, 
    text="position2_B:", 
    font=("Consolas", 8, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=12, height=1,
    padx=0,
    pady=10
)
label_position2_B.place(relx=0.895, rely=0.52, anchor=tk.NW)

# 最終結果表示ラベル（9つ目の評価）
result_position3_B = Label(root, text="", font=("Consolas", 16, "bold"), bg="white", width=3)
result_position3_B.place(relx=0.995, rely=0.59, anchor=tk.SE)

label_position3_B= Label(
    root, 
    text="position3_B:", 
    font=("Consolas", 8, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=12, height=1,
    padx=0,
    pady=10
)
label_position3_B.place(relx=0.895, rely=0.56, anchor=tk.NW)

# 最終結果表示ラベル（10つ目の評価）
result_position4_B = Label(root, text="", font=("Consolas", 16, "bold"), bg="white", width=3)
result_position4_B.place(relx=0.995, rely=0.63, anchor=tk.SE)

label_position4_B= Label(
    root, 
    text="position4_B:", 
    font=("Consolas", 8, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=12, height=1,
    padx=0,
    pady=10
)
label_position4_B.place(relx=0.895, rely=0.60, anchor=tk.NW)

# 最終結果表示ラベル（11つ目の評価）
result_position5_B = Label(root, text="", font=("Consolas", 16, "bold"), bg="white", width=3)
result_position5_B.place(relx=0.995, rely=0.67, anchor=tk.SE)

label_position5_B= Label(
    root, 
    text="position5_B:", 
    font=("Consolas", 8, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=12, height=1,
    padx=0,
    pady=10
)
label_position5_B.place(relx=0.895, rely=0.64, anchor=tk.NW)

# 最終結果表示ラベル（12つ目の評価）
result_position6_B = Label(root, text="", font=("Consolas", 16, "bold"), bg="white", width=3)
result_position6_B.place(relx=0.995, rely=0.71, anchor=tk.SE)

label_position6_B= Label(
    root, 
    text="position6_B:", 
    font=("Consolas", 8, "bold"), 
    justify=tk.LEFT,
    bg=root["bg"],
    relief="flat",
    borderwidth=0,
    width=12, height=1,
    padx=0,
    pady=10
)
label_position6_B.place(relx=0.895, rely=0.68, anchor=tk.NW)

# スレッドプールの作成
executor = ThreadPoolExecutor()

# ウィンドウ全体をキャプチャする関数
def save_screenshot():
    # 現在の日付を "YYYY-MM-DD_HH-MM" 形式で取得
    date_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")

    # 日付けを使って作成
    screenshot_filename = f"{date_str}.png"

    # Tkinterウィンドウ全体をキャプチャ
    x = root.winfo_rootx()  # ウィンドウの左上X座標
    y = root.winfo_rooty()  # ウィンドウの左上Y座標
    width = root.winfo_width()  # ウィンドウの幅
    height = root.winfo_height()  # ウィンドウの高さ

    # 画面全体の画像をキャプチャ
    screenshot = ImageGrab.grab(bbox=(x, y, x + width, y + height))

    # スクリーンショット保存先のフォルダ（`evaluation_folder`を使用）
    evaluation_folder = os.path.join(base_folder, "Evaluation_image")
    
    # ファイルパスを決定
    save_path = os.path.join(evaluation_folder, screenshot_filename)

    # スクリーンショットを保存
    screenshot.save(save_path)
    logging.info(f"スクリーンショット保存: {save_path}")

# フレーム更新関数の修正
def update_frame():
    global frame_count, evaluation_rect_index, last_frame, raw_frame, ok_count, ng_count, evaluation_active, ok_templates, ok_kp_des, ng_templates, ng_kp_des, not_decided_count, video_writer, recording

    # カメラフレームは常に更新
    ret, frame = cap.read()  # カメラからフレームを取得
    if not ret:
        logging.error("カメラのフレームを取得できません。")
        return

    frame_count += 1
    if frame_count % frame_skip != 0:  # 指定したフレーム間隔で処理をスキップ
        root.after(10, update_frame)
        return
    
    # Tkinterウィンドウ枠のキャプチャ
    x1 = root.winfo_rootx()
    y1 = root.winfo_rooty()
    x2 = x1 + root.winfo_width()
    y2 = y1 + root.winfo_height()
    window_frame = ImageGrab.grab(bbox=(x1, y1, x2, y2))
    window_frame = np.array(window_frame)  # 追加: PIL 画像を numpy 配列に変換
    window_frame = cv2.cvtColor(window_frame, cv2.COLOR_RGB2BGR)

    # 録画処理
    if recording and video_writer is not None:
        video_writer.write(window_frame)

    # 評価枠のインデックスが範囲内であるかチェック
    if evaluation_rect_index >= len(evaluation_rect_positions):
        logging.info("評価が完了しました。")
        evaluation_active = False
        
        # 評価完了のメッセージを表示
        status_label.config(text="Evaluation completed.", bg="lightblue")

        # 評価完了メッセージが表示された後にスクリーンショットを保存
        root.after(2000, save_screenshot)  # 2秒後にスクリーンショットを保存

        return

    # 評価枠のインデックスに基づきテンプレートを再習得
    if evaluation_active:
        # 評価枠位置を設定
        evaluation_rect = evaluation_rect_positions[evaluation_rect_index]
        x, y, w, h = evaluation_rect
        
        # 新しいテンプレートを再習得
        ok_templates, ok_kp_des, ng_templates, ng_kp_des = load_current_templates()

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        evaluation_region = gray_frame[y:y+h, x:x+w]

        # 特徴点マッチングを並列で実行
        with ThreadPoolExecutor() as executor:
            future_ok = executor.submit(match_features, evaluation_region, ok_kp_des)
            future_ng = executor.submit(match_features, evaluation_region, ng_kp_des)

            matches_ok = future_ok.result()
            matches_ng = future_ng.result()
        
        # 初期化：label は必ず設定されるべき
        label = "-"  # デフォルト値を設定

        if matches_ng > 50:
            label = "NG"
            ng_count += 1
            ok_count = 0
            not_decided_count = 0
        elif matches_ok > 50:
            label = "OK"
            ok_count += 1
            ng_count = 0
            not_decided_count = 0
        else:
            # どちらの判定にも満たない場合は未決定
            label = "-"
            not_decided_count += 1

        # 5回連続で "Not Decided" の場合は強制的に "NG"
        if not_decided_count >= 5:
            label = "NG"
            ng_count += 1
            ok_count = 0
            not_decided_count = 0  # カウントリセット

        # 評価領域を縮小して処理軽減
        evaluation_region = gray_frame[y:y+h, x:x+w]

        # ラベルの色を設定
        label_color = "green" if label == "OK" else "red" if label == "NG" else "black"  # OKなら緑、NGなら赤、それ以外（Not Decidedなど）は黒
        result_label_current.config(text=label, fg=label_color)  # ラベルに結果を反映

        # ログに評価枠の情報を追加
        logging.info(f"Evaluation Area: {evaluation_rect_index}")
        logging.info(f"Frame: {frame_count}, OK Matches: {matches_ok} %, NG Matches: {matches_ng} %, Label: {label}")

        # 最終評価結果を表示（1つ目の評価）
        if evaluation_rect_index == 0:
            result_position1_A.config(text=f"{label}", fg=label_color)
        # 最終評価結果を表示（2つ目の評価）
        if evaluation_rect_index == 1:
            result_position2_A.config(text=f"{label}", fg=label_color)
        # 最終評価結果を表示（3つ目の評価）
        if evaluation_rect_index == 2:
            result_position3_A.config(text=f"{label}", fg=label_color)
        # 最終評価結果を表示（4つ目の評価）
        if evaluation_rect_index == 3:
            result_position4_A.config(text=f"{label}", fg=label_color)
        # 最終評価結果を表示（5つ目の評価）
        if evaluation_rect_index == 4:
            result_position5_A.config(text=f"{label}", fg=label_color)
        # 最終評価結果を表示（6つ目の評価）
        if evaluation_rect_index == 5:
            result_position6_A.config(text=f"{label}", fg=label_color)
        # 最終評価結果を表示（7つ目の評価）
        if evaluation_rect_index == 6:
            result_position1_B.config(text=f"{label}", fg=label_color)
        # 最終評価結果を表示（8つ目の評価）
        if evaluation_rect_index == 7:
            result_position2_B.config(text=f"{label}", fg=label_color)
        # 最終評価結果を表示（9つ目の評価）
        if evaluation_rect_index == 8:
            result_position3_B.config(text=f"{label}", fg=label_color)
        # 最終評価結果を表示（10つ目の評価）
        if evaluation_rect_index == 9:
            result_position4_B.config(text=f"{label}", fg=label_color)
        # 最終評価結果を表示（11つ目の評価）
        if evaluation_rect_index == 10:
            result_position5_B.config(text=f"{label}", fg=label_color)
        # 最終評価結果を表示（12つ目の評価）
        if evaluation_rect_index == 11:
            result_position6_B.config(text=f"{label}", fg=label_color)

        # 評価枠の評価が終わったら次に移動
        if ng_count >= max_ng_count or ok_count >= max_ok_count:
            evaluation_rect_index += 1
            if evaluation_rect_index >= len(evaluation_rect_positions):
                evaluation_active = False  # 最後の評価枠が終わったら評価を停止
                # 現在の評価枠位置を表示
                status_label.config(text="Evaluation completed.", bg="lightblue")  # 評価完了に変更
            else:
                # 評価枠が切り替わる際にカウントをリセット
                ng_count = 0
                ok_count = 0
                # 新しい評価枠に基づいてテンプレートを再読み込み
                ok_templates, ok_kp_des, ng_templates, ng_kp_des = load_current_templates()

    # フレームに評価情報を描画
    raw_frame = frame.copy()  # 描画前のフレームを保存
    if evaluation_active:
        evaluation_rect = evaluation_rect_positions[evaluation_rect_index]
        x, y, w, h = evaluation_rect
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)  # 評価枠（緑色）

    match_info = f"OK Matches: {matches_ok} %, NG Matches: {matches_ng} %"
    match_info_position = (15, 20)
    cv2.putText(frame, match_info, match_info_position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Tkinter用に画像変換
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = ImageTk.PhotoImage(Image.fromarray(rgb_frame))
    camera_canvas.create_image(0, 0, anchor=tk.NW, image=img)
    camera_canvas.img = img
   
   # 現在の評価枠位置を表示
    if 0 <= evaluation_rect_index < 6:  # position1_A ~ position6_A
        status_label.config(text=f"Under evaluation. position{evaluation_rect_index + 1}_A", bg="lightgreen")
    else:  # position7_B ~ position12_B
        status_label.config(text=f"Under evaluation. position{evaluation_rect_index - 5}_B", bg="lightgreen")

    root.after(10, update_frame)

# 保存先のフォルダを動的に決定する関数
def get_save_folder_for_position(position_number, result_type):
    """
    保存場所を評価枠位置と結果に基づいて決定
    position_number: 評価枠の位置番号（1, 2, など）
    result_type: "OK" または "NG"
    """
    # position_number に基づいて A または B を決定
    if position_number <= 6:
        result_folder = os.path.join(ok_folder if result_type == "OK" else ng_folder, f"position{position_number}_A")
    else:
        result_folder = os.path.join(ok_folder if result_type == "OK" else ng_folder, f"position{position_number - 6}_B")
    
    os.makedirs(result_folder, exist_ok=True)  # フォルダが存在しない場合は作成
    return result_folder

# 評価領域を保存する関数
def save_evaluation_region(frame, position_number, result_type):
    """
    評価領域を保存する関数
    frame: カメラフレーム
    position_number: 評価枠の位置番号
    result_type: "OK" または "NG"
    """
    # 評価枠位置を取得（位置情報は評価枠のインデックスを元に定義している前提）
    evaluation_rect = evaluation_rect_positions[position_number - 1]  # position_number は 1 から始まる
    x, y, w, h = evaluation_rect
    evaluation_region = frame[y:y+h, x:x+w]  # 評価領域を切り取る

    # 保存先のフォルダを取得
    save_folder = get_save_folder_for_position(position_number, result_type)
    
    # ファイルパスを決定して画像を保存
    save_path = os.path.join(save_folder, f"{result_type}_position{position_number}_{frame_count}.jpg")
    
    try:
        cv2.imwrite(save_path, evaluation_region)
        logging.info(f"{result_type}画像保存: {save_path}")
    except Exception as e:
        logging.error(f"画像保存エラー: {e}")

# キー入力イベントの処理
def handle_keypress(event):
    global recording, video_writer, evaluation_active, evaluation_rect_index, raw_frame, ok_count, ng_count, not_decided_count

    key = event.char
    if key == 'm':  # 'm'キーで録画開始・停止
        if not recording:
            # 現在の日付を "YYYY-MM-DD_HH-MM" 形式で取得
            date_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")
        
            # 動画ファイル名に日付を追加
            filepath = os.path.join(video_folder, f"{date_str}.avi")
        
            # Tkinterウィンドウのサイズを取得
            width = root.winfo_width()
            height = root.winfo_height()

            # 動画のコーデック設定（ここではXVIDを使用）
            fourcc = cv2.VideoWriter_fourcc(*'XVID')  
            video_writer = cv2.VideoWriter(filepath, fourcc, 20.0, (width, height))  # 動的にウィンドウサイズを指定
            recording = True
            logging.info(f"動画録画開始: {filepath}")
        
        else:
            video_writer.release()  # 録画停止
            video_writer = None
            recording = False
            logging.info("動画録画停止")

    elif key == 'o':  # OK画像保存
        if raw_frame is not None:
            save_evaluation_region(raw_frame, evaluation_rect_index + 1, "OK")  # 評価枠位置に応じた保存
    elif key == 'n':  # NG画像保存
        if raw_frame is not None:
            save_evaluation_region(raw_frame, evaluation_rect_index + 1, "NG")  # 評価枠位置に応じた保存
    elif key == 'c':  # スクリーンショット保存
        filepath = os.path.join(evaluation_folder, f"eval_{frame_count}.jpg")
        if raw_frame is not None:
            cv2.imwrite(filepath, raw_frame)
            logging.info(f"評価枠画像保存: {filepath}")
    elif key == 'q':  # アプリ終了
        root.destroy()
    elif key == 'r':  # 評価枠を初期位置に戻す（評価完了後も再評価を開始）
        # 評価を再開する前にカウントとインデックスをリセット
        evaluation_rect_index = 0  # 最初の評価枠に戻す
        evaluation_active = True  # 評価を再開
        ok_count = 0  # OKカウントをリセット
        ng_count = 0  # NGカウントをリセット
        not_decided_count = 0  # 判断できなかった回数をリセット
        logging.info(f"評価枠を初期位置に戻して再評価を開始")

        # フレームの更新を再開するためにroot.after()を呼び出してフレーム処理を再スケジュール
        root.after(10, update_frame)  # 10ms後に再度update_frame()を呼び出してフレーム処理を開始

# Tkinterウィンドウにキーイベントをバインド
root.bind("<Key>", handle_keypress)

# アプリ終了時の処理
def on_closing():
    logging.info("アプリケーションを終了します。")
    if cap.isOpened():
        cap.release()  # カメラリソースを解放
    root.destroy()  # Tkinterウィンドウを閉じる

root.protocol("WM_DELETE_WINDOW", on_closing)

# メインループ開始
update_frame()
root.mainloop()
