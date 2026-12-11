"""Arabic Streamlit interface for Udjat."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

from collections import Counter
from html import escape

import streamlit as st

from udjat import arabert, opinions, sentiment, summarize
from udjat.sources import SOURCES, upload
from udjat.sources.common import SourceError

_SOURCE_BY_NAME = {source.name: source for source in SOURCES}


@st.cache_resource(show_spinner="تحميل نموذج المشاعر...")
def _load_svc():
    return sentiment.load_model()


@st.cache_resource(show_spinner="تحميل AraBERT...")
def _load_arabert():
    return arabert.load_model()


@st.cache_resource(show_spinner="جارٍ تجهيز كلمات التوقف...")
def _ensure_nltk_stopwords() -> bool:
    import nltk

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        if not nltk.download("stopwords", quiet=True):
            raise RuntimeError("تعذر تنزيل مورد كلمات التوقف من NLTK.")
        try:
            nltk.data.find("corpora/stopwords")
        except LookupError as exc:
            raise RuntimeError("لم يظهر مورد كلمات التوقف بعد تنزيله.") from exc
    return True


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_cached(source_name: str, query: str, upload_bytes: bytes, upload_name: str):
    source = _SOURCE_BY_NAME[source_name]
    if source_name == upload.name:
        upload.configure_upload(upload_bytes, upload_name)
    return source.fetch(query)


def _sentiment_counts(labels: list[str]) -> dict[str, int]:
    totals = Counter(labels)
    return {label: int(totals.get(label, 0)) for label in ("negative", "positive", "neutral")}


def _arabic_label(label: str) -> str:
    return {"negative": "سلبي", "positive": "إيجابي", "neutral": "محايد"}.get(label, label)


def _metadata_caption(item: dict[str, str]) -> str:
    parts = (
        f'<span dir="ltr">{escape(item[key])}</span>'
        for key in ("source", "date")
        if item.get(key)
    )
    return " · ".join(parts)


st.set_page_config(page_title="Udjat | اسأل مصر", page_icon="🇪🇬", layout="wide")
_ensure_nltk_stopwords()
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Amiri:wght@700&family=Cairo:wght@400;600&display=swap');
    html, body, [class*="css"], .stApp { font-family: 'Cairo', sans-serif; }
    .stApp { direction: rtl; }
    h1, h2, h3 { font-family: 'Amiri', serif; color: #10357A; }
    .stMarkdown, label, [data-testid="stMetricValue"] { text-align: right; color: #10357A; }
    .stMarkdown p, .stMarkdown li { unicode-bidi: plaintext; }
    pre, code, [data-testid="stCode"] { direction: ltr; text-align: left; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.image("assets/udjat-eye.svg", width=64)
st.title("Udjat — اسأل مصر")
st.write("محرك لتحليل الرأي العام العربي من مصادر مفتوحة، مع توضيح المصادر والبيانات المتاحة.")

query = st.text_input("ابحث عن موضوع أو قضية")
uploaded = st.file_uploader("أرفق CSV أو JSON يحتوي تعليقات", type=["csv", "json"])
upload_bytes = uploaded.getvalue() if uploaded is not None else b""
upload_name = uploaded.name if uploaded is not None else ""
upload.configure_upload(upload_bytes if uploaded is not None else None, upload_name)

st.subheader("مصادر البحث")
columns = st.columns(2)
selected_sources = []
for index, source in enumerate(SOURCES):
    is_available = source.available()
    note = source.availability_note()
    with columns[index % 2]:
        selected = st.checkbox(
            source.label_ar,
            value=source.default_selected,
            disabled=not is_available,
            help=note or None,
            key=f"source_{source.name}",
        )
        if not is_available or source.name == "bluesky":
            st.caption(note)
    if selected and is_available:
        selected_sources.append(source)

if st.button("حلّل النتائج", type="primary"):
    st.session_state.pop("udjat_results", None)
    if not query.strip():
        st.warning("اكتب موضوعًا للبحث أولًا.")
    elif not selected_sources:
        st.warning("اختر مصدرًا واحدًا متاحًا على الأقل.")
    else:
        merged: list[dict[str, str]] = []
        failures: list[str] = []
        with st.spinner("جاري جمع النتائج من المصادر المختارة..."):
            for source in selected_sources:
                try:
                    items = _fetch_cached(source.name, query, upload_bytes, upload_name)
                except SourceError as exc:
                    failures.append(f"{source.label_ar}: {exc}")
                    continue
                merged.extend({**item, "_source": source.name} for item in items)

        for failure in failures:
            st.error(failure)

        news_items = [
            item for item in merged
            if getattr(_SOURCE_BY_NAME[item["_source"]], "kind", "") == "news"
        ]
        opinion_items = [
            item for item in merged
            if getattr(_SOURCE_BY_NAME[item["_source"]], "kind", "") != "news"
        ]

        st.session_state["udjat_results"] = {
            "items": merged,
            "news": news_items,
            "opinions": opinion_items,
            "query": query,
        }

results = st.session_state.get("udjat_results")
tab_opinions, tab_press, tab_summary = st.tabs(["رأي الناس", "الصحافة", "الملخص"])

if not results:
    for tab in (tab_opinions, tab_press, tab_summary):
        with tab:
            st.info("اختر المصادر واكتب موضوعًا ثم اضغط «حلّل النتائج».")
else:
    opinion_items = results["opinions"]
    news_items = results["news"]
    texts = [item["text"] for item in opinion_items if item.get("text", "").strip()]

    labels: list[str] = []
    counts = {"negative": 0, "positive": 0}
    model_is_arabert = False
    clusters = []
    analysis_error = ""
    if texts:
        try:
            model_is_arabert = arabert.available()
            if model_is_arabert:
                counts["neutral"] = 0
                labels = arabert.predict(texts, model_bundle=_load_arabert())
            else:
                labels = sentiment.predict(texts, artifacts=_load_svc())
            all_counts = _sentiment_counts(labels)
            counts = (
                all_counts
                if model_is_arabert
                else {label: all_counts[label] for label in ("negative", "positive")}
            )
        except (FileNotFoundError, RuntimeError, ValueError, TypeError) as exc:
            analysis_error = f"تعذر تحليل المشاعر: {exc}"
        if not analysis_error:
            try:
                clusters = opinions.cluster_comments(texts)
            except ValueError as exc:
                analysis_error = str(exc)

    with tab_opinions:
        if analysis_error:
            st.warning(analysis_error)
        if not texts:
            st.info("لم تصل تعليقات قابلة للتحليل من المصادر المختارة.")
        elif labels:
            display_labels = ("negative", "positive", "neutral") if model_is_arabert else (
                "negative",
                "positive",
            )
            total = sum(counts[key] for key in display_labels)
            metric_columns = st.columns(len(display_labels))
            for column, key in zip(metric_columns, display_labels):
                percentage = counts[key] / total * 100 if total else 0
                column.metric(_arabic_label(key), f"{percentage:.1f}%")
            if not model_is_arabert:
                st.caption("الموديل الحالي ثنائي: إيجابي أو سلبي")
            total = sum(counts.values()) or 1
            for key, colour in (
                ("positive", "#C9A227"),
                ("negative", "#10357A"),
                ("neutral", "#8C7B5A"),
            ):
                if counts.get(key, 0) == 0:
                    continue
                pct = counts[key] / total * 100
                st.markdown(
                    f'<div style="margin:8px 0"><div style="display:flex;justify-content:space-between;font-size:14px"><span>{_arabic_label(key)}</span><span>{pct:.1f}%</span></div>'
                    f'<div style="background:#E8E1D2;border-radius:6px;height:14px"><div style="width:{pct:.1f}%;background:{colour};height:14px;border-radius:6px"></div></div></div>',
                    unsafe_allow_html=True,
                )
            st.caption(
                "أعداد التعليقات: "
                + " · ".join(
                    f"{_arabic_label(key)}: {counts[key]}" for key in display_labels
                )
            )

        st.subheader("أبرز مجموعات الرأي")
        if clusters:
            for cluster in clusters[:5]:
                st.markdown(
                    f"**مجموعة {cluster['cluster_id']} — {cluster['count']} تعليق**  \n"
                    f"مصطلحات بارزة: {'، '.join(cluster['top_terms']) or 'لا توجد مصطلحات مميزة'}"
                )
                st.caption(f"تعليق ممثل: {cluster['representative']}")
        elif texts and not analysis_error:
            st.info("لا توجد مجموعات قابلة للعرض.")

        st.subheader("خمسة أمثلة من التعليقات")
        examples = opinion_items[:5]
        if examples:
            for item in examples:
                st.markdown(f"- {item['text']}")
                metadata = _metadata_caption(item)
                if metadata:
                    st.caption(metadata, unsafe_allow_html=True)
        else:
            st.info("لا توجد تعليقات متاحة.")

    with tab_press:
        if not news_items:
            st.info("لا توجد عناوين صحفية في النتائج الحالية.")
        for item in news_items:
            title = item["text"]
            if item.get("url"):
                st.markdown(f"- [{title}]({item['url']})")
            else:
                st.markdown(f"- {title}")
            metadata = _metadata_caption(item)
            if metadata:
                st.caption(metadata, unsafe_allow_html=True)

    with tab_summary:
        st.subheader("ملخص النتائج")
        try:
            summary_text = summarize.summarize(counts, clusters, query=results["query"])
            st.write(summary_text)
        except summarize.SummaryProviderError as exc:
            st.error(str(exc))
        st.subheader("الأعداد المستخدمة")
        metric_columns = st.columns(3)
        metric_columns[0].metric("عدد التعليقات المحللة", sum(counts.values()))
        metric_columns[1].metric("سلبي", counts["negative"])
        metric_columns[2].metric("إيجابي", counts["positive"])
        st.caption(
            f"عدد العناوين الصحفية: {len(news_items)} · عدد مجموعات الرأي: {len(clusters)}"
        )
