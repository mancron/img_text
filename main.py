import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import pytesseract
import numpy as np
import re
import os

# [중요] Tesseract 경로 설정
# Tesseract-OCR 프로그램이 설치된 경로를 정확히 지정해야 합니다.
# 설치가 안 되어 있다면 https://github.com/UB-Mannheim/tesseract/wiki 에서 다운로드하세요.
tesseract_path = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

if os.path.exists(tesseract_path):
    pytesseract.pytesseract.tesseract_cmd = tesseract_path
else:
    # 경로에 파일이 없다면 경고 메시지는 띄우지 않지만, 실행 시 에러가 날 수 있음
    print(f"경고: {tesseract_path} 경로에서 Tesseract를 찾을 수 없습니다. 설치 경로를 확인해주세요.")


class IDCardOCRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("주민등록증 OCR 분석기")
        self.root.geometry("800x600")

        # --- 상단: 버튼 영역 ---
        self.top_frame = tk.Frame(root, pady=10)
        self.top_frame.pack(side="top", fill="x")

        self.btn_load = tk.Button(self.top_frame, text="이미지 선택", command=self.load_image, height=2, width=20,
                                  bg="#e1e1e1")
        self.btn_load.pack()

        # --- 메인: 좌우 분할 영역 ---
        self.main_frame = tk.Frame(root, padx=10, pady=10)
        self.main_frame.pack(fill="both", expand=True)

        # 왼쪽: 이미지 표시
        self.left_frame = tk.LabelFrame(self.main_frame, text="원본 이미지", width=380)
        self.left_frame.pack(side="left", fill="both", expand=True, padx=5)
        self.lbl_image = tk.Label(self.left_frame, text="이미지를 선택해주세요")
        self.lbl_image.pack(expand=True)

        # 오른쪽: 분석 결과 표시
        self.right_frame = tk.LabelFrame(self.main_frame, text="분석 결과", width=380)
        self.right_frame.pack(side="right", fill="both", expand=True, padx=5)

        # 결과 표시용 위젯들 생성
        self.create_result_widgets()

    def create_result_widgets(self):
        # 라벨과 입력창을 쌍으로 생성하는 헬퍼 함수
        labels = ["이름", "주민등록번호", "주소", "발행일", "발행지역/청장"]
        self.entries = {}

        for idx, label_text in enumerate(labels):
            frame = tk.Frame(self.right_frame, pady=5)
            frame.pack(fill="x")

            lbl = tk.Label(frame, text=label_text, width=15, anchor="w", font=("맑은 고딕", 10, "bold"))
            lbl.pack(side="left", padx=10)

            entry = tk.Entry(frame, font=("맑은 고딕", 10))
            entry.pack(side="left", fill="x", expand=True, padx=10)

            self.entries[label_text] = entry

        # 원본 텍스트 확인용 (디버깅용)
        tk.Label(self.right_frame, text="[전체 추출 텍스트]", anchor="w", pady=10).pack(fill="x", padx=10)
        self.txt_raw = tk.Text(self.right_frame, height=10, font=("맑은 고딕", 9))
        self.txt_raw.pack(fill="both", expand=True, padx=10, pady=5)

    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if not file_path:
            return

        # 1. GUI에 이미지 표시
        self.display_image(file_path)

        # 2. OCR 수행 및 분석
        self.process_image(file_path)

    def display_image(self, path):
        # Pillow로 이미지 열기 및 리사이즈
        img = Image.open(path)

        # 화면 비율에 맞춰 리사이즈 (가로 최대 350px)
        base_width = 350
        w_percent = (base_width / float(img.size[0]))
        h_size = int((float(img.size[1]) * float(w_percent)))
        img = img.resize((base_width, h_size), Image.Resampling.LANCZOS)

        self.tk_image = ImageTk.PhotoImage(img)
        self.lbl_image.config(text="", image=self.tk_image)

    def process_image(self, path):
        try:
            # [수정] 한글 경로 문제 해결을 위해 np.fromfile과 cv2.imdecode 사용
            img_array = np.fromfile(path, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

            if img is None:
                raise Exception("이미지를 읽을 수 없습니다. (파일이 손상되었거나 지원되지 않는 형식입니다.)")

            # [추가] 이미지 확대 (Upscaling) - 한자/특수문자 간섭을 줄이고 인식률을 높임
            # 원본보다 2배(scale=2) 확대합니다.
            scale = 2
            width = int(img.shape[1] * scale)
            height = int(img.shape[0] * scale)
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_CUBIC)

            # OpenCV로 이미지 전처리
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # [추가] 가우시안 블러로 노이즈 제거 (확대 후 부드럽게 처리)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            # 이진화
            thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

            # OCR 실행
            # [수정] 한자 인식을 위해 chi_sim(간체) 추가.
            # 주의: Tesseract 설치 경로의 tessdata 폴더에 chi_sim.traineddata 파일이 있어야 합니다.
            # 없다면 https://github.com/tesseract-ocr/tessdata_best 에서 다운로드하세요.
            try:
                text = pytesseract.image_to_string(thresh, lang='kor+eng+chi_tra')
            except pytesseract.TesseractError:
                # chi_sim 데이터가 없어서 에러가 발생하면 기존 kor+eng로 폴백
                print("경고: 한자 데이터(chi_sim)를 찾을 수 없어 한글+영어로 시도합니다.")
                text = pytesseract.image_to_string(thresh, lang='kor+eng')

            # 원본 텍스트 창에 출력
            self.txt_raw.delete(1.0, tk.END)
            self.txt_raw.insert(tk.END, text)

            # 텍스트 파싱 (정보 분류)
            parsed_data = self.parse_id_card_text(text)

            # 결과창에 채워넣기
            self.entries["이름"].delete(0, tk.END)
            self.entries["이름"].insert(0, parsed_data.get("Name", ""))

            self.entries["주민등록번호"].delete(0, tk.END)
            self.entries["주민등록번호"].insert(0, parsed_data.get("ID", ""))

            self.entries["주소"].delete(0, tk.END)
            self.entries["주소"].insert(0, parsed_data.get("Address", ""))

            self.entries["발행일"].delete(0, tk.END)
            self.entries["발행일"].insert(0, parsed_data.get("Date", ""))

            self.entries["발행지역/청장"].delete(0, tk.END)
            self.entries["발행지역/청장"].insert(0, parsed_data.get("Authority", ""))

        except Exception as e:
            error_msg = str(e)
            if "tesseract is not installed" in error_msg:
                error_msg += "\n\n[해결법] Tesseract-OCR이 설치되지 않았거나 경로 설정이 잘못되었습니다."
            messagebox.showerror("에러", f"처리 중 오류가 발생했습니다.\n{error_msg}")

    def parse_id_card_text(self, text):
        """
        OCR로 추출된 비정형 텍스트에서 정보를 추출하는 로직입니다.
        정규표현식(Regex)을 사용하여 패턴을 찾습니다.
        """
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        data = {"Name": "", "ID": "", "Address": "", "Date": "", "Authority": ""}

        # 1. 주민등록번호 찾기 (가장 확실한 패턴: 000000-0000000)
        id_pattern = re.compile(r'(\d{6})\s*[-]\s*(\d{7})')
        id_line_idx = -1

        for idx, line in enumerate(lines):
            match = id_pattern.search(line)
            if match:
                data["ID"] = f"{match.group(1)}-{match.group(2)}"
                id_line_idx = idx
                break

        # 2. 이름 찾기 (주민번호 윗줄 탐색)
        ignore_words = ["주민", "등록증", "주민등록증", "발행", "증"]

        if id_line_idx > 0:
            start_idx = id_line_idx - 1
            end_idx = max(-1, id_line_idx - 5)

            for i in range(start_idx, end_idx, -1):
                line = lines[i]
                # 괄호 제거 (필요하다면 주석 해제)
                # line = re.sub(r'\(.*?\)', '', line)

                # [수정] 한글과 한자(unicode 범위)를 모두 포함하여 2~4글자 단어 찾기
                candidates = re.findall(r'([가-힣\u4e00-\u9fff]{2,4})', line)

                found_valid_name = False
                for candidate in candidates:
                    if candidate not in ignore_words:
                        data["Name"] = candidate
                        found_valid_name = True
                        break

                if found_valid_name:
                    break

        # 3. 날짜 찾기 (YYYY. MM. DD 패턴)
        date_pattern = re.compile(r'(\d{4}[. ]+\d{1,2}[. ]+\d{1,2})')
        date_line_idx = -1

        for idx, line in enumerate(lines):
            if date_pattern.search(line):
                data["Date"] = date_pattern.search(line).group(1)
                date_line_idx = idx

        # 4. 주소 찾기 (주민번호 아랫줄 ~ 날짜 윗줄 사이)
        if id_line_idx != -1 and date_line_idx != -1:
            address_lines = []
            for i in range(id_line_idx + 1, date_line_idx):
                line = lines[i]
                if "발행" in line: continue
                address_lines.append(line)
            data["Address"] = " ".join(address_lines)

        # 5. 발행지역/청장 (날짜 바로 아랫줄 혹은 맨 마지막 줄)
        raw_authority = ""
        if date_line_idx != -1 and date_line_idx + 1 < len(lines):
            raw_authority = lines[date_line_idx + 1]
        elif len(lines) > 0:
            raw_authority = lines[-1]

        # [수정] 발행지역/청장 라인에서 인장(영어, 특수문자) 제거하고 한글만 남김
        data["Authority"] = re.sub(r'[^가-힣\s]', '', raw_authority).strip()

        return data


if __name__ == "__main__":
    root = tk.Tk()
    app = IDCardOCRApp(root)
    root.mainloop()