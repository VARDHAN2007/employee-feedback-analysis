"""Employee Feedback Analysis Agent - Streamlit Application."""

import html

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.auth import (
    authenticate_user,
    clear_feedback_session_data,
    init_auth_db,
    is_authenticated,
    logout_session,
    register_user,
)
from utils.data_processor import (
    calculate_metrics,
    dataframe_to_csv_bytes,
    load_feedback_csv,
    process_feedback_dataframe,
)
from utils.sentiment import analyze_sentiment
from utils.summarizer import summarize_feedback
from utils.advanced_analysis import (
    advanced_insights,
    concern_frequencies,
    prioritize_concerns,
)

st.set_page_config(
    page_title="Employee Feedback Analysis Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }

    .app-header {
        background: linear-gradient(135deg, #131b2e 0%, #1a243d 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    }

    .app-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }

    .app-subtitle {
        font-size: 0.95rem;
        color: #94a3b8;
        margin: 0;
    }

    .metric-card {
        background-color: #131a2a;
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 1.2rem 1.3rem;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
        margin-bottom: 0.75rem;
    }

    .metric-label {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 0.4rem;
    }

    .metric-value {
        font-size: 1.9rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.1;
    }

    .content-card {
        background-color: #131a2a;
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
        margin-top: 0.75rem;
        margin-bottom: 1rem;
    }

    .sentiment-badge {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.9rem;
        margin-top: 0.25rem;
    }

    .badge-positive {
        background-color: rgba(34, 197, 94, 0.16);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.35);
    }

    .badge-negative {
        background-color: rgba(239, 68, 68, 0.16);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }

    .badge-neutral {
        background-color: rgba(148, 163, 184, 0.16);
        color: #cbd5e1;
        border: 1px solid rgba(148, 163, 184, 0.35);
    }

    .badge-mixed {
        background-color: rgba(245, 158, 11, 0.16);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }

    .privacy-box {
        background-color: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        margin-top: 2rem;
        font-size: 0.85rem;
        color: #94a3b8;
    }

    div.stButton > button, div.stDownloadButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1rem !important;
        transition: all 0.15s ease-in-out;
    }

    textarea, input {
        background-color: #0f1624 !important;
        color: #f1f5f9 !important;
        border-radius: 10px !important;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SENTIMENT_COLORS = {
    "Positive": "#22c55e",
    "Negative": "#ef4444",
    "Neutral": "#94a3b8",
    "Mixed": "#f59e0b",
}

NAV_ITEMS = ["Dashboard", "Feedback Input", "CSV Upload", "Analysis Report"]


def init_session_state() -> None:
    """Initialize in-memory session state without persistent feedback storage."""
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "current_user" not in st.session_state:
        st.session_state.current_user = None
    if "session_owner" not in st.session_state:
        st.session_state.session_owner = None
    if "auth_mode" not in st.session_state:
        st.session_state.auth_mode = "Login"
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Dashboard"
    if "feedback_df" not in st.session_state:
        st.session_state.feedback_df = pd.DataFrame(
            columns=["feedback", "sentiment", "analysis_method"]
        )
    if "csv_feedback_df" not in st.session_state:
        st.session_state.csv_feedback_df = pd.DataFrame()
    if "overall_summary" not in st.session_state:
        st.session_state.overall_summary = None
    if "last_single_result" not in st.session_state:
        st.session_state.last_single_result = None


def render_header(authenticated: bool = True) -> None:
    """Render the application header and, when authenticated, navigation & logout."""
    st.markdown(
        """
        <div class="app-header">
            <div class="app-title">Employee Feedback Analysis Agent</div>
            <p class="app-subtitle">
                AI-powered sentiment classification and feedback summarization for HR &amp; team insights
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not authenticated:
        return

    user = st.session_state.current_user or {}
    username = html.escape(str(user.get("username", "User")))
    user_col, logout_col = st.columns([4, 1])
    with user_col:
        st.caption(f"Signed in as **{username}** (session-isolated workspace)")
    with logout_col:
        if st.button("Logout", key="logout_button", width="stretch"):
            logout_session(st.session_state)
            st.rerun()

    cols = st.columns(len(NAV_ITEMS))
    for col, page_name in zip(cols, NAV_ITEMS):
        is_active = st.session_state.active_page == page_name
        with col:
            if st.button(
                page_name,
                key=f"nav_{page_name}",
                width="stretch",
                type="primary" if is_active else "secondary",
            ):
                st.session_state.active_page = page_name
                st.rerun()


def render_auth_page() -> None:
    """Render the Login and Registration interface for unauthenticated users."""
    col_login, col_register = st.columns(2)
    with col_login:
        if st.button(
            "Login",
            key="auth_tab_login",
            width="stretch",
            type="primary" if st.session_state.auth_mode == "Login" else "secondary",
        ):
            st.session_state.auth_mode = "Login"
            st.rerun()
    with col_register:
        if st.button(
            "Create Account",
            key="auth_tab_register",
            width="stretch",
            type="primary" if st.session_state.auth_mode == "Register" else "secondary",
        ):
            st.session_state.auth_mode = "Register"
            st.rerun()

    if st.session_state.auth_mode == "Login":
        st.subheader("Sign In")
        with st.form("login_form"):
            identifier = st.text_input("Username or Email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

        if submitted:
            result = authenticate_user(identifier, password)
            if result["success"]:
                clear_feedback_session_data(st.session_state)
                st.session_state.authenticated = True
                st.session_state.current_user = result["user"]
                st.session_state.session_owner = result["user"]["username"]
                st.session_state.active_page = "Dashboard"
                st.rerun()
            else:
                st.error(result["error"])
    else:
        st.subheader("Create Account")
        st.caption(
            "Password must be at least 8 characters and include uppercase, lowercase, and a number."
        )
        with st.form("register_form"):
            username = st.text_input("Username")
            email = st.text_input("Email Address")
            password = st.text_input("Password", type="password")
            confirm_password = st.text_input("Confirm Password", type="password")
            submitted = st.form_submit_button("Register", type="primary", width="stretch")

        if submitted:
            if password != confirm_password:
                st.error("Passwords do not match.")
            else:
                result = register_user(username, email, password)
                if result["success"]:
                    st.success("Account created successfully! Please sign in with your new credentials.")
                    st.session_state.auth_mode = "Login"
                else:
                    st.error(result["error"])


def render_metric_card(label: str, value: str, accent: str = "#f8fafc") -> None:
    """Render a styled metric card."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value" style="color: {accent};">{html.escape(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_summary_block(summary_data: dict) -> None:
    """Display summary, main concerns, and positive observations."""
    if summary_data.get("warning"):
        st.info(summary_data["warning"])

    st.markdown(
        f"""
        <div class="content-card">
            <h4 style="margin-top:0; color:#f8fafc;">Feedback Summary</h4>
            <p style="color:#cbd5e1; line-height:1.6;">{html.escape(summary_data['summary'])}</p>
            <p style="font-size:0.8rem; color:#64748b; margin-bottom:0;">
                Method: {html.escape(summary_data.get('method', 'N/A'))}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Main Concerns")
        concerns = summary_data.get("concerns", [])
        if concerns:
            for item in concerns:
                st.markdown(f"- {item}")
        else:
            st.caption("No major concerns identified.")

    with col_right:
        st.markdown("#### Positive Observations")
        positives = summary_data.get("positives", [])
        if positives:
            for item in positives:
                st.markdown(f"- {item}")
        else:
            st.caption("No specific positive highlights identified.")


def render_advanced_insights(feedback_df: pd.DataFrame) -> None:
    """Display beginner-friendly advanced insights for analyzed feedback."""
    if feedback_df is None or feedback_df.empty:
        return

    items = feedback_df["feedback"].dropna().astype(str).tolist()
    labels = feedback_df["sentiment"].dropna().astype(str).tolist()
    insights = advanced_insights(items, labels)
    frequencies = concern_frequencies(items)
    priorities = prioritize_concerns(items)

    st.markdown("### Advanced Insights")
    satisfaction = (
        round(
            (sum(feedback_df["sentiment"].isin(["Positive", "Mixed"]).astype(int)) / len(feedback_df)) * 100,
            1,
        )
        if len(feedback_df)
        else 0.0
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card("Positive/Mixed Satisfaction", f"{satisfaction}%")
    with c2:
        render_metric_card("Positive:Negative Ratio", str(insights["positive_negative_ratio"]))
    with c3:
        render_metric_card("Distinct Concerns", str(len(frequencies)))

    left, right = st.columns(2)
    with left:
        st.markdown("#### Top Employee Concerns")
        if frequencies:
            for concern, count in list(frequencies.items())[:5]:
                st.markdown(f"- {concern}: {count}")
        else:
            st.caption("No concerns were identified in the analyzed feedback.")
    with right:
        st.markdown("#### Important Mixed Feedback")
        if insights["mixed_observations"]:
            for item in insights["mixed_observations"]:
                st.markdown(f"- {item}")
        else:
            st.caption("No mixed feedback observations were identified.")

    if frequencies:
        concern_df = pd.DataFrame(
            {"Concern": list(frequencies.keys()), "Mentions": list(frequencies.values())}
        )
        concern_fig = px.bar(
            concern_df, x="Mentions", y="Concern", orientation="h",
            title="Concern Frequency", text="Mentions",
        )
        concern_fig.update_layout(
            paper_bgcolor="#131a2a", plot_bgcolor="#131a2a", font_color="#e2e8f0",
            yaxis={"categoryorder": "total ascending"},
        )
        st.plotly_chart(concern_fig, width="stretch")

    if priorities:
        priority_df = pd.DataFrame(priorities)
        priority_fig = px.bar(
            priority_df, x="Concern", y="Mentions", color="Priority",
            title="Priority-wise Concern Analysis", text="Mentions",
        )
        priority_fig.update_layout(paper_bgcolor="#131a2a", plot_bgcolor="#131a2a", font_color="#e2e8f0")
        st.plotly_chart(priority_fig, width="stretch")

        st.markdown("#### Concern Priorities")
        st.dataframe(priority_df, width="stretch", hide_index=True)

    if insights["recommendations"]:
        st.markdown("#### Management Recommendations")
        for recommendation in insights["recommendations"]:
            st.markdown(f"- {recommendation}")


def render_dashboard() -> None:
    """Render the main dashboard with counts and sentiment distribution chart."""
    st.subheader("Overview Dashboard")
    df = st.session_state.feedback_df
    metrics = calculate_metrics(df)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_metric_card("Total Submissions", str(metrics["total"]))
    with c2:
        render_metric_card("Positive", str(metrics["positive_count"]), "#4ade80")
    with c3:
        render_metric_card("Negative", str(metrics["negative_count"]), "#f87171")
    with c4:
        render_metric_card("Neutral", str(metrics["neutral_count"]), "#cbd5e1")
    with c5:
        render_metric_card("Mixed", str(metrics["mixed_count"]), "#fbbf24")

    if metrics["total"] == 0:
        st.info(
            "No feedback analyzed yet. Use **Feedback Input** for a single entry "
            "or **CSV Upload** to analyze a batch of employee feedback."
        )
        return

    chart_df = pd.DataFrame(
        {
            "Sentiment": ["Positive", "Negative", "Neutral", "Mixed"],
            "Count": [
                metrics["positive_count"],
                metrics["negative_count"],
                metrics["neutral_count"],
                metrics["mixed_count"],
            ],
        }
    )

    fig = px.bar(
        chart_df,
        x="Sentiment",
        y="Count",
        color="Sentiment",
        color_discrete_map=SENTIMENT_COLORS,
        text="Count",
        title="Sentiment Distribution",
    )
    fig.update_layout(
        paper_bgcolor="#131a2a",
        plot_bgcolor="#131a2a",
        font_color="#e2e8f0",
        showlegend=False,
        xaxis_title="",
        yaxis_title="Number of Submissions",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, width="stretch")

    # Advanced dashboard insights reuse the same in-memory analyzed data.
    render_advanced_insights(df)


def render_feedback_input() -> None:
    """Render manual feedback input, sentiment result, and summary."""
    st.subheader("Analyze Single Feedback")

    feedback_text = st.text_area(
        "Enter employee feedback",
        placeholder="Example: The flexible work schedule helps my work-life balance, though sprint deadlines feel tight.",
        height=140,
    )

    if st.button("Analyze Feedback", type="primary"):
        if not feedback_text or not feedback_text.strip():
            st.warning("Please enter employee feedback before clicking Analyze Feedback.")
        else:
            with st.spinner("Analyzing feedback..."):
                try:
                    sentiment_res = analyze_sentiment(feedback_text)
                    summary_res = summarize_feedback([feedback_text])

                    new_row = pd.DataFrame(
                        [
                            {
                                "feedback": feedback_text.strip(),
                                "sentiment": sentiment_res["sentiment"],
                                "analysis_method": sentiment_res["method"],
                            }
                        ]
                    )
                    st.session_state.feedback_df = pd.concat(
                        [st.session_state.feedback_df, new_row], ignore_index=True
                    )
                    st.session_state.overall_summary = summarize_feedback(
                        st.session_state.feedback_df["feedback"].tolist()
                    )
                    st.session_state.last_single_result = {
                        "feedback": feedback_text.strip(),
                        "sentiment_res": sentiment_res,
                        "summary_res": summary_res,
                    }
                except ValueError as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("Unable to complete analysis due to an unexpected error.")

    result = st.session_state.last_single_result
    if result:
        sentiment_res = result["sentiment_res"]
        sentiment_label = sentiment_res["sentiment"]
        badge_class = f"badge-{sentiment_label.lower()}"

        if sentiment_res.get("warning"):
            st.info(sentiment_res["warning"])

        st.markdown(
            f"""
            <div class="content-card">
                <div class="metric-label">Entered Feedback</div>
                <p style="color:#e2e8f0; margin-bottom:1rem;">{html.escape(result['feedback'])}</p>
                <div class="metric-label">Sentiment Result</div>
                <span class="sentiment-badge {badge_class}">{html.escape(sentiment_label)}</span>
                <p style="font-size:0.8rem; color:#64748b; margin-top:0.65rem; margin-bottom:0;">
                    Method: {html.escape(sentiment_res.get('method', 'N/A'))}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_summary_block(result["summary_res"])


def render_csv_upload() -> None:
    """Render CSV upload, batch sentiment table, and overall summary."""
    st.subheader("Batch CSV Feedback Analysis")
    st.caption("Upload a CSV file containing a `feedback` column. Personal employee columns are ignored for privacy.")

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            preview_df = load_feedback_csv(uploaded_file)
            st.markdown("#### Uploaded Feedback")
            st.dataframe(preview_df, width="stretch", hide_index=True)
        except ValueError as exc:
            st.error(str(exc))

        if st.button("Analyze CSV Feedback", type="primary"):
            with st.spinner("Reading and analyzing CSV feedback..."):
                try:
                    if hasattr(uploaded_file, "seek"):
                        uploaded_file.seek(0)
                    raw_df = load_feedback_csv(uploaded_file)
                    analyzed_df = process_feedback_dataframe(raw_df)
                    summary_res = summarize_feedback(analyzed_df["feedback"].tolist())

                    st.session_state.feedback_df = analyzed_df
                    st.session_state.csv_feedback_df = analyzed_df
                    st.session_state.overall_summary = summary_res
                    st.success(f"Successfully analyzed {len(analyzed_df)} feedback entries.")
                except ValueError as exc:
                    st.error(str(exc))
                except Exception:
                    st.error("An unexpected error occurred while processing the CSV.")

    df = st.session_state.csv_feedback_df
    if not df.empty:
        st.markdown("#### Sentiment Results")
        display_df = df[
            ["feedback", "sentiment", "positive_observations", "main_concerns"]
        ]
        st.dataframe(display_df, width="stretch", hide_index=True)

        metrics = calculate_metrics(df)
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            render_metric_card("Total", str(metrics["total"]))
        with c2:
            render_metric_card("Positive", str(metrics["positive_count"]), "#4ade80")
        with c3:
            render_metric_card("Negative", str(metrics["negative_count"]), "#f87171")
        with c4:
            render_metric_card("Neutral", str(metrics["neutral_count"]), "#cbd5e1")
        with c5:
            render_metric_card("Mixed", str(metrics["mixed_count"]), "#fbbf24")

        chart_df = pd.DataFrame(
            {
                "Sentiment": ["Positive", "Negative", "Neutral", "Mixed"],
                "Count": [
                    metrics["positive_count"],
                    metrics["negative_count"],
                    metrics["neutral_count"],
                    metrics["mixed_count"],
                ],
            }
        )
        pie_fig = px.pie(chart_df, names="Sentiment", values="Count", title="Sentiment Distribution")
        pie_fig.update_layout(paper_bgcolor="#131a2a", font_color="#e2e8f0")
        st.plotly_chart(pie_fig, width="stretch")

        bar_fig = px.bar(
            chart_df,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            text="Count",
            title="Feedback Counts",
        )
        bar_fig.update_layout(paper_bgcolor="#131a2a", plot_bgcolor="#131a2a", font_color="#e2e8f0", showlegend=False)
        st.plotly_chart(bar_fig, width="stretch")

        st.download_button(
            label="Download Analyzed Results (CSV)",
            data=dataframe_to_csv_bytes(df),
            file_name="analyzed_employee_feedback.csv",
            mime="text/csv",
            type="primary",
        )

        if st.session_state.overall_summary:
            render_summary_block(st.session_state.overall_summary)
        render_advanced_insights(df)


def render_analysis_report() -> None:
    """Render the analysis report with percentages, summary, and CSV download."""
    st.subheader("Analysis Report")
    df = st.session_state.feedback_df

    if df.empty:
        st.info("No analyzed feedback available yet. Analyze feedback or upload a CSV first.")
        return

    metrics = calculate_metrics(df)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_metric_card("Total Analyzed", str(metrics["total"]))
    with c2:
        render_metric_card("Positive %", f"{metrics['positive_pct']}%", "#4ade80")
    with c3:
        render_metric_card("Negative %", f"{metrics['negative_pct']}%", "#f87171")
    with c4:
        render_metric_card("Neutral %", f"{metrics['neutral_pct']}%", "#cbd5e1")
    with c5:
        render_metric_card("Mixed %", f"{metrics['mixed_pct']}%", "#fbbf24")

    if st.session_state.overall_summary is None:
        st.session_state.overall_summary = summarize_feedback(df["feedback"].tolist())

    render_summary_block(st.session_state.overall_summary)
    render_advanced_insights(df)

    col_dl, col_clear = st.columns([2, 1])
    with col_dl:
        st.download_button(
            label="Download Analyzed Results (CSV)",
            data=dataframe_to_csv_bytes(df),
            file_name="analyzed_employee_feedback.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with col_clear:
        if st.button("Clear Session Data", width="stretch"):
            st.session_state.feedback_df = pd.DataFrame(
                columns=["feedback", "sentiment", "analysis_method"]
            )
            st.session_state.csv_feedback_df = pd.DataFrame()
            st.session_state.overall_summary = None
            st.session_state.last_single_result = None
            st.rerun()


def render_privacy_notice() -> None:
    """Display the data privacy, external API, and AI accuracy disclaimer."""
    st.markdown(
        """
        <div class="privacy-box">
            <strong>Privacy &amp; AI Disclaimer:</strong>
            <ul style="margin: 0.45rem 0 0 1.15rem; padding: 0;">
                <li><strong>What is processed:</strong> Feedback text you submit or upload, plus your account username, email, and bcrypt password hash for sign-in.</li>
                <li><strong>External AI transmission:</strong> When an OpenAI API key is configured, feedback is sent to the external OpenAI API after best-effort masking of common identifiers (emails, phone numbers, SSNs, numeric employee IDs). <em>Complete anonymization is not guaranteed.</em> Without an API key, the local rule-based fallback runs without external transmission.</li>
                <li><strong>CSV &amp; feedback data:</strong> Uploaded CSV files are processed in memory only; non-feedback columns are ignored, no feedback is permanently saved, and session data is cleared on logout.</li>
                <li><strong>Account storage:</strong> User account credentials (username, email, and hashed password) are stored locally in SQLite (<code>data/users.db</code>), separate from feedback data.</li>
                <li><strong>What to avoid uploading:</strong> Do not upload passwords, API keys, SSNs, financial/medical records, or sensitive personal identifiers.</li>
                <li><strong>AI accuracy:</strong> AI-generated sentiment classifications and summaries are assistive insights and may not always be 100% accurate.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the Streamlit application."""
    init_auth_db()
    init_session_state()

    if not is_authenticated(st.session_state):
        render_header(authenticated=False)
        render_auth_page()
        render_privacy_notice()
        return

    current_username = st.session_state.current_user["username"]
    if st.session_state.session_owner != current_username:
        clear_feedback_session_data(st.session_state)
        st.session_state.session_owner = current_username

    render_header(authenticated=True)

    page = st.session_state.active_page
    if page == "Dashboard":
        render_dashboard()
    elif page == "Feedback Input":
        render_feedback_input()
    elif page == "CSV Upload":
        render_csv_upload()
    elif page == "Analysis Report":
        render_analysis_report()

    render_privacy_notice()


if __name__ == "__main__":
    main()
