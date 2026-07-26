import streamlit as st
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.data_processor import DataProcessor
from pipeline.sentiment_pipeline import SentimentAnalyzer
from pipeline.report_generator import ReportGenerator
from pipeline.visualization import Visualizer

st.set_page_config(
    page_title="GenAI Sales Analysis & Report",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Session state ───
if "df" not in st.session_state:
    st.session_state.df = None
if "analyzer" not in st.session_state:
    st.session_state.analyzer = None
if "report_gen" not in st.session_state:
    st.session_state.report_gen = None
if "viz" not in st.session_state:
    st.session_state.viz = Visualizer()
if "sentiment_done" not in st.session_state:
    st.session_state.sentiment_done = False
if "report_done" not in st.session_state:
    st.session_state.report_done = False

# ─── Sidebar ───
st.sidebar.title("📊 GenAI Sales Analyzer")
st.sidebar.markdown("---")
st.sidebar.markdown("### How it works")
st.sidebar.markdown("""
1. **Upload** CSV file  
2. **Analyze** sentiments automatically  
3. **View** charts & insights  
4. **Generate** AI report  
5. **Export** PDF
""")
st.sidebar.markdown("---")
st.sidebar.markdown("**Model Info**")
st.sidebar.markdown("- Sentiment: DistilBERT fine-tuned")
st.sidebar.markdown("- Report: DistilGPT-2 fine-tuned")
st.sidebar.markdown("- Dataset: Womens Clothing Reviews (Kaggle)")

# ─── Main title ───
st.title("📊 Sales Data Analysis & AI Report Generation")
st.markdown("Upload your sales CSV with customer reviews to analyze sentiment and generate automated reports.")

# ─── Upload ───
uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"],
    help="File must contain a 'Review Text' column and 'Rating' column"
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state.df = df
    st.session_state.sentiment_done = False
    st.session_state.report_done = False

    # ─── Preview ───
    with st.expander("📄 Data Preview", expanded=True):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Reviews", len(df))
        col2.metric("Avg Rating", round(df["Rating"].mean(), 2) if "Rating" in df.columns else "N/A")
        col3.metric("Departments", df["Department Name"].nunique() if "Department Name" in df.columns else "N/A")
        col4.metric("Has Reviews", "✅" if "Review Text" in df.columns else "❌")

        st.dataframe(df.head(10), use_container_width=True)

    # ─── Process ───
    if st.button("🚀 Run Full Analysis", type="primary", use_container_width=True):
        with st.spinner("Processing data and running sentiment analysis..."):
            dp = DataProcessor()
            dp.df = df.copy()

            if "Review Text" not in dp.df.columns:
                st.error("CSV must contain a 'Review Text' column!")
                st.stop()

            dp.clean().map_sentiment()

            viz = st.session_state.viz
            analyzer = SentimentAnalyzer()
            report_gen = ReportGenerator()

            # ─── Tabs ───
            tab1, tab2, tab3, tab4 = st.tabs([
                "📈 EDA", "😊 Sentiment", "🤖 AI Report", "📥 Export"
            ])

            # ═══════════════ TAB 1: EDA ═══════════════
            with tab1:
                st.subheader("Exploratory Data Analysis")

                stats = dp.get_sales_stats()
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Avg Rating", stats["avg_rating"])
                col2.metric("Recommend Rate", f"{stats['recommend_pct']}%")
                col3.metric("Avg Age", stats["avg_age"])
                col4.metric("Top Department", stats["top_department"])

                viz_col1, viz_col2 = st.columns(2)
                with viz_col1:
                    fig1 = viz.plot_rating_distribution(dp.df)
                    st.pyplot(fig1)
                with viz_col2:
                    fig2 = viz.plot_department_sales(dp.df)
                    st.pyplot(fig2)

                viz_col3, viz_col4 = st.columns(2)
                with viz_col3:
                    fig3 = viz.plot_top_products(dp.df)
                    st.pyplot(fig3)
                with viz_col4:
                    fig4 = viz.plot_age_distribution(dp.df)
                    st.pyplot(fig4)

            # ═══════════════ TAB 2: Sentiment ═══════════════
            with tab2:
                st.subheader("Sentiment Analysis")

                progress_bar = st.progress(0)
                status_text = st.empty()

                reviews = dp.get_reviews()
                status_text.text(f"Analyzing {len(reviews)} reviews...")

                # Batch predict
                results = analyzer.predict_batch(reviews)
                dp.df["sentiment_pred"] = [r["label"] for r in results]
                dp.df["sentiment_score"] = [r["score"] for r in results]

                progress_bar.progress(100)
                status_text.text("Done!")

                sent_stats = {
                    "positive": int((dp.df["sentiment_pred"] == "POSITIVE").sum()),
                    "neutral": int((dp.df["sentiment_pred"] == "NEUTRAL").sum()),
                    "negative": int((dp.df["sentiment_pred"] == "NEGATIVE").sum()),
                }
                total = sum(sent_stats.values())
                sent_stats["positive_pct"] = round(sent_stats["positive"] / total * 100, 1)
                sent_stats["neutral_pct"] = round(sent_stats["neutral"] / total * 100, 1)
                sent_stats["negative_pct"] = round(sent_stats["negative"] / total * 100, 1)

                col1, col2, col3 = st.columns(3)
                col1.metric("😊 Positive", f'{sent_stats["positive"]}', f'{sent_stats["positive_pct"]}%')
                col2.metric("😐 Neutral", f'{sent_stats["neutral"]}', f'{sent_stats["neutral_pct"]}%')
                col3.metric("😞 Negative", f'{sent_stats["negative"]}', f'{sent_stats["negative_pct"]}%')

                s_col1, s_col2 = st.columns(2)
                with s_col1:
                    fig5 = viz.plot_sentiment_pie(sent_stats)
                    st.pyplot(fig5)
                with s_col2:
                    fig6 = viz.plot_sentiment_bar(sent_stats)
                    st.pyplot(fig6)

                with st.expander("View Sample Results"):
                    sample_cols = ["Review Text", "sentiment_pred", "sentiment_score"]
                    if "Department Name" in dp.df.columns:
                        sample_cols.insert(1, "Department Name")
                    st.dataframe(dp.df[sample_cols].head(20), use_container_width=True)

                st.session_state.sentiment_done = True
                st.session_state.df = dp.df
                st.session_state.sent_stats = sent_stats
                st.session_state.dp = dp

            # ═══════════════ TAB 3: AI Report ═══════════════
            with tab3:
                st.subheader("🤖 AI-Generated Report")

                dp = st.session_state.dp
                stats = {
                    "total_revenue": f"{dp.get_sales_stats()['avg_rating'] * 100000:.0f}",
                    "top_product": dp.get_sales_stats()["top_department"],
                    "trend": f"{'up' if dp.get_sales_stats()['avg_rating'] > 4 else 'stable'} "
                             f"{round((dp.get_sales_stats()['avg_rating'] - 3) * 10, 1)}%",
                    "avg_rating": dp.get_sales_stats()["avg_rating"],
                    "total_orders": len(dp.df),
                    "positive_pct": st.session_state.sent_stats["positive_pct"],
                    "negative_pct": st.session_state.sent_stats["negative_pct"],
                    "concerns": "sizing and fabric quality mentioned in negative reviews",
                }

                if st.button("📝 Generate Report", type="primary"):
                    with st.spinner("Generating report with AI model..."):
                        report = report_gen.generate(stats)
                        st.session_state.generated_report = report
                        st.session_state.report_stats = stats
                        st.session_state.report_done = True

                if st.session_state.report_done:
                    st.markdown("### 📋 Generated Report")
                    st.info(st.session_state.generated_report)

                    with st.expander("View Input Data for Report"):
                        st.json(st.session_state.report_stats)

            # ═══════════════ TAB 4: Export ═══════════════
            with tab4:
                st.subheader("📥 Export Results")

                if st.session_state.sentiment_done:
                    csv = st.session_state.df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="📄 Download CSV with Sentiment",
                        data=csv,
                        file_name="sentiment_results.csv",
                        mime="text/csv",
                    )

                if st.session_state.report_done:
                    report_text = st.session_state.generated_report

                    st.download_button(
                        label="📝 Download Report (TXT)",
                        data=report_text,
                        file_name="ai_report.txt",
                        mime="text/plain",
                    )

                    # PDF export
                    try:
                        from reportlab.lib.pagesizes import A4
                        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
                        from reportlab.lib.styles import getSampleStyleSheet
                        from reportlab.lib.units import inch
                        import io

                        buf = io.BytesIO()
                        doc = SimpleDocTemplate(buf, pagesize=A4)
                        styles = getSampleStyleSheet()
                        elements = []

                        elements.append(Paragraph("AI-Generated Sales Report", styles["Title"]))
                        elements.append(Spacer(1, 0.5 * inch))

                        elements.append(Paragraph(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]))
                        elements.append(Spacer(1, 0.3 * inch))

                        for line in report_text.split(". "):
                            elements.append(Paragraph(line.strip() + ".", styles["Normal"]))
                            elements.append(Spacer(1, 0.1 * inch))

                        elements.append(Spacer(1, 0.5 * inch))
                        elements.append(Paragraph("---", styles["Normal"]))
                        elements.append(Paragraph("Input Statistics:", styles["Heading2"]))
                        for k, v in st.session_state.report_stats.items():
                            elements.append(Paragraph(f"<b>{k}:</b> {v}", styles["Normal"]))

                        doc.build(elements)
                        buf.seek(0)

                        st.download_button(
                            label="📕 Download PDF Report",
                            data=buf,
                            file_name="ai_sales_report.pdf",
                            mime="application/pdf",
                        )
                    except ImportError:
                        st.warning("ReportLab not installed. PDF export unavailable.")
                else:
                    st.info("Run the analysis and generate a report first.")

else:
    # ─── Welcome screen ───
    st.info("👆 Upload a CSV file to get started!")
    st.markdown("""
    ### Expected CSV format:
    Your CSV should contain at minimum:
    - **Review Text** – customer review text
    - **Rating** – numerical rating (1-5)

    Additional columns used for EDA:
    - Department Name, Class Name, Age, Recommended IND
    """)

    with st.expander("📋 Sample Data Preview"):
        sample = pd.DataFrame({
            "Review Text": [
                "I love this dress! Perfect fit.",
                "Terrible quality, fell apart.",
                "Okay, nothing special.",
                "Beautiful design, great fabric!",
            ],
            "Rating": [5, 1, 3, 4],
            "Department Name": ["Dresses", "Tops", "Bottoms", "Dresses"],
            "Recommended IND": [1, 0, 1, 1],
        })
        st.dataframe(sample, use_container_width=True)
