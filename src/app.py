import json
import re
from io import BytesIO
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
IMPROVED_MODEL_DIR = MODELS_DIR / "improved"
BASE_MODEL_DIR = MODELS_DIR / "base"
MODEL_DIR = IMPROVED_MODEL_DIR if IMPROVED_MODEL_DIR.exists() else BASE_MODEL_DIR
DATASET_PATH = PROJECT_ROOT / "dataset" / "dataset.xlsx"
DATA_DIR = PROJECT_ROOT / "data"
HISTORY_PATH = DATA_DIR / "history.xlsx"

AI_LABEL_ID = 0
HUMAN_LABEL_ID = 1
DEFAULT_HUMAN_THRESHOLD = 0.41
LABEL_NAMES = {
    AI_LABEL_ID: "ИИ",
    HUMAN_LABEL_ID: "Человек",
}


def load_human_threshold(model_dir):
    calibration_path = model_dir / "calibration.json"
    if not calibration_path.exists():
        return DEFAULT_HUMAN_THRESHOLD

    with calibration_path.open("r", encoding="utf-8") as file:
        calibration = json.load(file)
    return float(calibration.get("human_threshold", DEFAULT_HUMAN_THRESHOLD))


def normalize_text(text):
    return re.sub(r"\s+", " ", text).strip()


def decode_uploaded_text(uploaded_file):
    raw = uploaded_file.getvalue()
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def extract_text_from_upload(uploaded_file):
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix in [".txt", ".md"]:
        return decode_uploaded_text(uploaded_file)

    if suffix == ".docx":
        from docx import Document

        document = Document(BytesIO(uploaded_file.getvalue()))
        paragraphs = [paragraph.text for paragraph in document.paragraphs]
        table_cells = []
        for table in document.tables:
            for row in table.rows:
                table_cells.extend(cell.text for cell in row.cells)
        return "\n".join([*paragraphs, *table_cells])

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(uploaded_file.getvalue()))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages)

    raise ValueError("Поддерживаются только .txt, .md, .docx и .pdf.")


def split_sentences(text):
    sentences = re.split(r"(?<=[.!?…])\s+", text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def text_features(text):
    normalized = normalize_text(text)
    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", normalized.lower())
    sentences = split_sentences(normalized)
    sentence_lengths = [
        len(re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", sentence))
        for sentence in sentences
    ]

    unique_words = len(set(words))
    word_count = len(words)
    avg_sentence = sum(sentence_lengths) / max(1, len(sentence_lengths))
    sentence_variability = (
        pd.Series(sentence_lengths).std()
        if len(sentence_lengths) > 1
        else 0.0
    )
    lexical_diversity = unique_words / max(1, word_count)
    punctuation_density = len(re.findall(r"[,:;!?]", normalized)) / max(1, word_count)

    first_person_markers = re.findall(
        r"\b(я|мне|меня|мой|моя|моё|мои|думаю|считаю|заметил|заметила)\b",
        normalized.lower(),
    )
    formal_markers = re.findall(
        r"\b(таким образом|следовательно|в заключение|необходимо отметить|"
        r"важно подчеркнуть|в данном контексте|подводя итог|с одной стороны)\b",
        normalized.lower(),
    )
    repeated_sentence_starts = 0
    starts = []
    for sentence in sentences:
        start = " ".join(re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", sentence.lower())[:3])
        if start:
            starts.append(start)
    if starts:
        repeated_sentence_starts = len(starts) - len(set(starts))

    return {
        "word_count": word_count,
        "sentence_count": len(sentences),
        "avg_sentence": avg_sentence,
        "sentence_variability": float(sentence_variability) if sentence_variability == sentence_variability else 0.0,
        "lexical_diversity": lexical_diversity,
        "punctuation_density": punctuation_density,
        "first_person_count": len(first_person_markers),
        "formal_marker_count": len(formal_markers),
        "repeated_sentence_starts": repeated_sentence_starts,
    }


def aspect_signals(text, human_probability, human_threshold):
    features = text_features(text)
    ai_signals = []
    human_signals = []

    if human_probability < human_threshold:
        ai_signals.append(f"Вероятность Human ниже порога: {human_probability:.1%} < {human_threshold:.1%}.")
    else:
        human_signals.append(f"Вероятность Human выше порога: {human_probability:.1%} >= {human_threshold:.1%}.")

    if features["avg_sentence"] >= 24:
        ai_signals.append(f"Длинные предложения в среднем: {features['avg_sentence']:.1f} слов.")
    elif features["avg_sentence"] <= 13 and features["sentence_count"] >= 3:
        human_signals.append(f"Короткие предложения в среднем: {features['avg_sentence']:.1f} слов.")

    if features["sentence_variability"] <= 6 and features["sentence_count"] >= 5:
        ai_signals.append("Длина предложений довольно ровная, текст выглядит равномерно структурированным.")
    elif features["sentence_variability"] >= 12:
        human_signals.append("Длина предложений заметно меняется, есть более естественный ритм.")

    if features["formal_marker_count"] >= 2:
        ai_signals.append("Есть несколько формальных связок и обобщающих оборотов.")

    if features["first_person_count"] >= 2:
        human_signals.append("Есть личные маркеры и авторская позиция от первого лица.")

    if features["lexical_diversity"] < 0.42 and features["word_count"] >= 120:
        ai_signals.append(f"Низкое лексическое разнообразие: {features['lexical_diversity']:.2f}.")
    elif features["lexical_diversity"] > 0.62 and features["word_count"] >= 80:
        human_signals.append(f"Высокое лексическое разнообразие: {features['lexical_diversity']:.2f}.")

    if features["repeated_sentence_starts"] >= 2:
        ai_signals.append("Повторяются начала предложений, возможен шаблонный стиль.")

    if not ai_signals:
        ai_signals.append("Явных текстовых сигналов ИИ по простым признакам мало.")
    if not human_signals:
        human_signals.append("Явных текстовых сигналов человека по простым признакам мало.")

    return features, ai_signals, human_signals


def predict_text(text):
    import torch

    tokenizer, model, device, threshold = load_model()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512,
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.nn.functional.softmax(logits, dim=-1)[0]
    human_probability = probs[HUMAN_LABEL_ID].item()
    ai_probability = probs[AI_LABEL_ID].item()
    prediction = (
        HUMAN_LABEL_ID
        if human_probability >= threshold
        else AI_LABEL_ID
    )
    confidence = (
        human_probability
        if prediction == HUMAN_LABEL_ID
        else 1.0 - human_probability
    )
    return prediction, confidence, ai_probability, human_probability, threshold


def analysis_record(text, file_name=""):
    prediction, confidence, ai_probability, human_probability, threshold = predict_text(text)
    features, ai_signals, human_signals = aspect_signals(
        text,
        human_probability,
        threshold,
    )
    now = datetime.now().isoformat(timespec="seconds")
    return {
        "created_at": now,
        "file_name": file_name,
        "text": text,
        "prediction": prediction,
        "prediction_name": LABEL_NAMES[prediction],
        "confidence": confidence,
        "ai_probability": ai_probability,
        "human_probability": human_probability,
        "human_threshold": threshold,
        "features": features,
        "ai_signals": ai_signals,
        "human_signals": human_signals,
    }


def append_history(record):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    row = {
        "created_at": record["created_at"],
        "file_name": record["file_name"],
        "prediction": record["prediction_name"],
        "confidence": record["confidence"],
        "ai_probability": record["ai_probability"],
        "human_probability": record["human_probability"],
        "word_count": record["features"]["word_count"],
        "sentence_count": record["features"]["sentence_count"],
        "text_preview": normalize_text(record["text"])[:500],
    }
    if HISTORY_PATH.exists():
        df = pd.read_excel(HISTORY_PATH)
    else:
        df = pd.DataFrame()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_excel(HISTORY_PATH, index=False)


def load_history():
    if not HISTORY_PATH.exists():
        return pd.DataFrame()
    return pd.read_excel(HISTORY_PATH)


def register_pdf_font():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    font_path = Path("C:/Windows/Fonts/arial.ttf")
    if font_path.exists() and "Arial" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("Arial", str(font_path)))
    return "Arial" if "Arial" in pdfmetrics.getRegisteredFontNames() else "Helvetica"


def build_pdf_report(record):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = BytesIO()
    font_name = register_pdf_font()
    styles = getSampleStyleSheet()
    normal = ParagraphStyle(
        "NormalRu",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=10,
        leading=14,
    )
    title = ParagraphStyle(
        "TitleRu",
        parent=styles["Title"],
        fontName=font_name,
        fontSize=18,
        leading=22,
        spaceAfter=8,
    )
    heading = ParagraphStyle(
        "HeadingRu",
        parent=styles["Heading2"],
        fontName=font_name,
        fontSize=13,
        leading=16,
        spaceBefore=8,
        spaceAfter=6,
    )
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    story = [
        Paragraph("Отчёт проверки текста", title),
        Paragraph(f"Дата: {escape(record['created_at'])}", normal),
        Paragraph(f"Файл: {escape(record['file_name'] or 'не указан')}", normal),
        Spacer(1, 6),
    ]

    summary_data = [
        ["Вердикт", record["prediction_name"]],
        ["Уверенность", f"{record['confidence']:.2%}"],
        ["Вероятность ИИ", f"{record['ai_probability']:.2%}"],
        ["Вероятность человека", f"{record['human_probability']:.2%}"],
    ]
    table = Table(summary_data, colWidths=[55 * mm, 100 * mm])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), font_name),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f2f6")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d7dce2")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([table, Spacer(1, 8)])

    story.append(Paragraph("Сигналы в сторону ИИ", heading))
    for signal in record["ai_signals"]:
        story.append(Paragraph(f"- {escape(signal)}", normal))

    story.append(Paragraph("Сигналы в сторону человека", heading))
    for signal in record["human_signals"]:
        story.append(Paragraph(f"- {escape(signal)}", normal))

    features = record["features"]
    feature_rows = [
        ["Слов", features["word_count"]],
        ["Предложений", features["sentence_count"]],
        ["Средняя длина предложения", round(features["avg_sentence"], 2)],
        ["Разброс длины предложений", round(features["sentence_variability"], 2)],
        ["Лексическое разнообразие", round(features["lexical_diversity"], 3)],
        ["Формальные связки", features["formal_marker_count"]],
        ["Маркеры первого лица", features["first_person_count"]],
        ["Повторы начал предложений", features["repeated_sentence_starts"]],
    ]
    story.append(Paragraph("Текстовые признаки", heading))
    feature_table = Table(feature_rows, colWidths=[80 * mm, 55 * mm])
    feature_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), font_name),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d7dce2")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([feature_table, Spacer(1, 8)])

    story.append(Paragraph("Фрагмент текста", heading))
    preview = normalize_text(record["text"])[:2500]
    story.append(Paragraph(escape(preview), normal))
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def append_to_dataset(text, label, source_type, domain):
    normalized = normalize_text(text)
    if not normalized:
        raise ValueError("Текст пустой.")

    if DATASET_PATH.exists():
        df = pd.read_excel(DATASET_PATH)
    else:
        DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(columns=["Text", "Label", "Source_type", "domain"])

    required_columns = ["Text", "Label", "Source_type", "domain"]
    for column in required_columns:
        if column not in df.columns:
            df[column] = ""

    existing = df["Text"].astype(str).map(normalize_text)
    if normalized in set(existing):
        return False, "Такой текст уже есть в датасете."

    new_row = {
        "Text": normalized,
        "Label": int(label),
        "Source_type": source_type.strip() or LABEL_NAMES[int(label)],
        "domain": domain.strip() or "User",
        "Added_at": datetime.now().isoformat(timespec="seconds"),
    }
    if "Added_at" not in df.columns:
        df["Added_at"] = ""

    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_excel(DATASET_PATH, index=False)
    return True, "Текст добавлен в датасет. Чтобы модель учла его, запустите переобучение."


st.set_page_config(
    page_title="Детектор текста: ИИ или человек",
    layout="wide",
)


@st.cache_resource
def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(1)

    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"Папка модели не найдена: {MODEL_DIR}")

    required_files = ("config.json", "model.safetensors", "tokenizer.json")
    missing_files = [name for name in required_files if not (MODEL_DIR / name).exists()]
    if missing_files:
        raise FileNotFoundError(
            f"В папке модели не хватает файлов: {', '.join(missing_files)}"
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    threshold = load_human_threshold(MODEL_DIR)
    return tokenizer, model, device, threshold


human_threshold = load_human_threshold(MODEL_DIR) if MODEL_DIR.exists() else DEFAULT_HUMAN_THRESHOLD

st.title("Детектор происхождения текста")
st.caption(f"Модель: {MODEL_DIR.name} | устройство выберется при проверке | порог Human: {human_threshold:.3f}")
if not MODEL_DIR.exists():
    st.error(f"Папка модели не найдена: {MODEL_DIR}")

check_tab, history_tab, dataset_tab = st.tabs(["Проверка", "История", "Датасет"])

with check_tab:
    input_col, result_col = st.columns([1.05, 1])
    with input_col:
        uploaded_file = st.file_uploader(
            "Загрузить файл",
            type=["txt", "md", "docx", "pdf"],
        )
        if uploaded_file is not None:
            try:
                st.session_state["analysis_text"] = extract_text_from_upload(uploaded_file)
                st.session_state["analysis_file_name"] = uploaded_file.name
            except Exception as error:
                st.error(f"Не удалось прочитать файл: {error}")

        user_input = st.text_area(
            "Текст для анализа",
            key="analysis_text",
            height=320,
            placeholder="Вставьте текст или загрузите файл...",
        )
        analyze = st.button("Проверить текст", type="primary", width="stretch")

    if analyze:
        if not user_input.strip():
            st.error("Пожалуйста, введите или загрузите текст для анализа.")
        else:
            with st.spinner("Загружаем модель и анализируем текст... первая проверка может занять дольше."):
                try:
                    record = analysis_record(
                        user_input,
                        st.session_state.get("analysis_file_name", ""),
                    )
                    st.session_state["last_analysis"] = record
                    append_history(record)
                except Exception as error:
                    st.session_state.pop("last_analysis", None)
                    st.error(f"Не удалось выполнить проверку: {error}")
                    st.info(
                        "Если это произошло на Hugging Face Space, откройте Logs. "
                        "Чаще всего причина в нехватке RAM при загрузке модели."
                    )

    analysis = st.session_state.get("last_analysis")
    with result_col:
        if analysis:
            st.subheader("Результат")
            if analysis["prediction"] == HUMAN_LABEL_ID:
                st.success(
                    f"Вердикт: ЧЕЛОВЕК "
                    f"(уверенность: {analysis['confidence']:.2%})"
                )
            else:
                st.info(
                    f"Вердикт: ИСКУССТВЕННЫЙ ИНТЕЛЛЕКТ "
                    f"(уверенность: {analysis['confidence']:.2%})"
                )

            st.progress(
                analysis["human_probability"],
                text=f"Вероятность авторства человека: {analysis['human_probability']:.1%}",
            )

            col_ai, col_human = st.columns(2)
            col_ai.metric("Вероятность ИИ", f"{analysis['ai_probability']:.1%}")
            col_human.metric("Вероятность человека", f"{analysis['human_probability']:.1%}")

            report_pdf = build_pdf_report(analysis)
            st.download_button(
                "Скачать PDF-отчёт",
                data=report_pdf,
                file_name=f"ai_text_report_{analysis['created_at'].replace(':', '-')}.pdf",
                mime="application/pdf",
                width="stretch",
            )
        else:
            st.info("После проверки здесь появятся вердикт, вероятности и отчёт.")

    analysis = st.session_state.get("last_analysis")
    if analysis:
        st.write("---")
        st.subheader("Какие аспекты повлияли")
        left, right = st.columns(2)
        with left:
            st.markdown("**Сигналы в сторону ИИ**")
            for signal in analysis["ai_signals"]:
                st.write(f"- {signal}")
        with right:
            st.markdown("**Сигналы в сторону человека**")
            for signal in analysis["human_signals"]:
                st.write(f"- {signal}")

        with st.expander("Текстовые признаки", expanded=True):
            features = analysis["features"]
            st.dataframe(
                pd.DataFrame(
                    [
                        ("Слов", features["word_count"]),
                        ("Предложений", features["sentence_count"]),
                        ("Средняя длина предложения", round(features["avg_sentence"], 2)),
                        ("Разброс длины предложений", round(features["sentence_variability"], 2)),
                        ("Лексическое разнообразие", round(features["lexical_diversity"], 3)),
                        ("Формальные связки", features["formal_marker_count"]),
                        ("Маркеры первого лица", features["first_person_count"]),
                        ("Повторы начал предложений", features["repeated_sentence_starts"]),
                    ],
                    columns=["Признак", "Значение"],
                ),
                hide_index=True,
                width="stretch",
            )

        st.subheader("Модель ошиблась")
        with st.form("add_to_dataset_form"):
            corrected_label_name = st.radio(
                "Правильная метка",
                options=["ИИ", "Человек"],
                horizontal=True,
                index=0 if analysis["prediction"] == AI_LABEL_ID else 1,
            )
            source_type = st.text_input(
                "Источник/тип",
                value="User-AI" if corrected_label_name == "ИИ" else "User-Human",
            )
            domain = st.selectbox(
                "Домен",
                options=["General", "News", "Social", "Science", "Law", "Education", "Business", "User"],
                index=7,
            )
            custom_domain = st.text_input("Другой домен, если нужен")
            submitted = st.form_submit_button("Добавить в dataset.xlsx")

        if submitted:
            label = AI_LABEL_ID if corrected_label_name == "ИИ" else HUMAN_LABEL_ID
            final_domain = custom_domain.strip() or domain
            try:
                added, message = append_to_dataset(
                    analysis["text"],
                    label,
                    source_type,
                    final_domain,
                )
                if added:
                    st.success(message)
                else:
                    st.warning(message)
            except Exception as error:
                st.error(f"Не удалось добавить текст: {error}")

with history_tab:
    st.subheader("История проверок")
    history = load_history()
    if history.empty:
        st.info("История пока пустая.")
    else:
        display_columns = [
            "created_at",
            "file_name",
            "prediction",
            "confidence",
            "ai_probability",
            "human_probability",
            "word_count",
            "sentence_count",
            "text_preview",
        ]
        existing_columns = [column for column in display_columns if column in history.columns]
        st.dataframe(
            history[existing_columns].sort_values("created_at", ascending=False),
            hide_index=True,
            width="stretch",
        )
        csv = history.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Скачать историю CSV",
            data=csv,
            file_name="ai_text_history.csv",
            mime="text/csv",
        )

with dataset_tab:
    st.subheader("Состояние датасета")
    if DATASET_PATH.exists():
        dataset = pd.read_excel(DATASET_PATH)
        total_rows = len(dataset)
        unique_texts = dataset["Text"].astype(str).map(normalize_text).nunique() if "Text" in dataset.columns else 0
        metric_cols = st.columns(3)
        metric_cols[0].metric("Строк", total_rows)
        metric_cols[1].metric("Уникальных текстов", unique_texts)
        metric_cols[2].metric("Путь", "dataset.xlsx")

        if "Label" in dataset.columns:
            label_counts = dataset["Label"].map(LABEL_NAMES).fillna(dataset["Label"]).value_counts().reset_index()
            label_counts.columns = ["Метка", "Количество"]
            st.dataframe(label_counts, hide_index=True, width="stretch")

        if "domain" in dataset.columns:
            domain_counts = dataset["domain"].value_counts().reset_index()
            domain_counts.columns = ["Домен", "Количество"]
            st.dataframe(domain_counts, hide_index=True, width="stretch")
    else:
        st.warning("Файл dataset.xlsx пока не найден.")
