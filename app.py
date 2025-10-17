# app.py
import streamlit as st
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import chi2_contingency
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import io
import os

# -----------------------
# Utilities & Simulation
# -----------------------
def generate_chat_logs(num_records=2000, num_sessions=300, start_date=datetime(2025,10,1)):
    """Generates simulated chat logs (same logic as your script)."""
    intents = [
        'product_search', 'product_search', 'product_search', 'product_search',
        'order_status', 'order_status', 'order_status',
        'greet', 'greet',
        'return_item', 'return_item',
        'complaint',
        'product_recommendation',
        'faq_shipping',
        'goodbye',
        'nlu_fallback', 'nlu_fallback'
    ]
    session_ids = [f'session_{i}' for i in range(num_sessions)]
    data = []
    user_messages_examples = {
        'product_search': ["I'm looking for shoes", "Show me laptops", "Any new headphones?"],
        'order_status': ["Where is my order?", "Status for 12345", "Track my package"],
        'greet': ["hi", "hello there", "good morning"],
        'return_item': ["I want to return this", "how do I make a return", "send this back"],
        'complaint': ["my item was broken", "this is not what I ordered", "I want to complain"],
        'product_recommendation': ["can you suggest a phone?", "recommend something", "what's good?"],
        'faq_shipping': ["how long is delivery", "shipping costs?", "free delivery?"],
        'goodbye': ["bye", "thanks bye", "see you"],
        'nlu_fallback': ["when will you have more stock?", "can I speak to a manager?", "blah blah blah"]
    }
    for _ in range(num_records):
        session_id = random.choice(session_ids)
        timestamp = start_date + timedelta(days=random.randint(0, 13), hours=random.randint(0, 23))
        intent = random.choice(intents)
        user_message = random.choice(user_messages_examples[intent])
        confidence = round(random.uniform(0.1, 0.4), 2) if intent == 'nlu_fallback' else round(random.uniform(0.75, 1.0), 2)
        data.append([session_id, timestamp, user_message, intent, confidence])
    df_logs = pd.DataFrame(data, columns=['session_id', 'timestamp', 'user_message', 'predicted_intent', 'confidence'])
    return df_logs

# -----------------------
# Analysis functions
# -----------------------
def compute_session_metrics(df):
    # ensure timestamp parsed
    df = df.copy()
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], infer_datetime_format=True, errors='coerce')
    else:
        df['timestamp'] = pd.to_datetime('now')
    # session-level metrics
    session_metrics = df.groupby('session_id').agg(
        message_count=('timestamp', 'count'),
        fallback_count=('predicted_intent', lambda x: (x == 'nlu_fallback').sum())
    ).reset_index()
    return session_metrics

def compute_primary_intent(df):
    core_intents_df = df[~df['predicted_intent'].isin(['greet', 'goodbye', 'thank_you'])]
    primary_intent = core_intents_df.groupby('session_id')['predicted_intent'].agg(
        lambda x: x.mode()[0] if not x.empty else 'General'
    ).reset_index()
    primary_intent.rename(columns={'predicted_intent':'user_segment'}, inplace=True)
    return primary_intent

def build_segment_analysis(df):
    primary_intent = compute_primary_intent(df)
    session_metrics = compute_session_metrics(df)
    df_segmented = pd.merge(primary_intent, session_metrics, on='session_id', how='left')
    df_segmented['fallback_rate'] = (df_segmented['fallback_count'] / df_segmented['message_count']).fillna(0) * 100
    segment_analysis = df_segmented.groupby('user_segment').agg(
        user_count=('session_id','nunique'),
        avg_fallback_rate=('fallback_rate','mean')
    ).reset_index().sort_values('user_count', ascending=False)
    return segment_analysis, df_segmented

def build_funnel_from_sessions(df_sessions):
    total = len(df_sessions)
    engaged = int((df_sessions['message_count'] >= 3).sum())
    # define 'order intent' from underlying messages: here we detect sessions whose user_segment contains 'order'
    order_intent = int(df_sessions['user_segment'].str.contains('order', case=False, na=False).sum())
    # converted isn't present in logs; we simulate a converted column if missing (for visualization)
    converted = int(df_sessions.get('converted', pd.Series(0)).sum()) if 'converted' in df_sessions.columns else int(total * 0.08)
    funnel = pd.DataFrame({
        'stage': ['Sessions','Engaged (messages>=3)','Order Intent in Journey','Converted'],
        'count': [total, engaged, order_intent, converted]
    })
    return funnel

def top_journeys(df, n=15):
    # make simple journey string per session (concatenate intents by timestamp)
    df_sorted = df.sort_values(['session_id','timestamp'])
    journeys = df_sorted.groupby('session_id')['predicted_intent'].apply(lambda x: ' > '.join(x.astype(str))).reset_index(name='journey')
    merged = df_sorted.merge(journeys, on='session_id').drop_duplicates('session_id')[['session_id','journey']]
    # compute conversion mock
    merged['converted'] = 0
    top_j = merged.groupby('journey').agg(sessions=('session_id','count')).reset_index().sort_values('sessions', ascending=False).head(n)
    return top_j, merged

def run_ab_test_analysis():
    # replicate your A/B test logic but return DataFrame and results
    data = {
        'session_id': [f's{i}' for i in range(200)],
        'version': ['A'] * 100 + ['B'] * 100,
        'task_completed': ([True] * 65 + [False] * 35) + ([True] * 78 + [False] * 22)
    }
    df_ab = pd.DataFrame(data)
    contingency = pd.crosstab(df_ab['version'], df_ab['task_completed'])
    chi2, p_value, _, _ = chi2_contingency(contingency)
    completion_rates = df_ab.groupby('version')['task_completed'].mean().reset_index()
    completion_rates['task_completed'] *= 100
    return contingency, chi2, p_value, completion_rates

def discover_new_intents(unseen_utterances, n_clusters=3):
    vec = TfidfVectorizer(stop_words='english')
    X = vec.fit_transform(unseen_utterances)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(X)
    clusters = {}
    for i,label in enumerate(kmeans.labels_):
        clusters.setdefault(label, []).append(unseen_utterances[i])
    return clusters

# -----------------------
# Streamlit app UI
# -----------------------
st.set_page_config(layout="wide", page_title="Chatbot Dashboard", initial_sidebar_state='expanded')
st.title("Chatbot Analytics Dashboard — (Simulator + Upload)")

# Sidebar: data source
st.sidebar.header("Data source")
uploaded_file = st.sidebar.file_uploader("Upload chat_logs.csv (columns: session_id,timestamp,user_message,predicted_intent,confidence)", type=['csv','json'])
use_sim = st.sidebar.checkbox("Use simulated data", value=True)
save_pngs = st.sidebar.checkbox("Save PNGs to disk", value=False)

df = None
if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.json'):
            df = pd.read_json(uploaded_file)
        else:
            df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"Loaded {uploaded_file.name} ({len(df)} rows)")
    except Exception as e:
        st.sidebar.error(f"Failed to load uploaded file: {e}")

if df is None and use_sim:
    df = generate_chat_logs()
    st.sidebar.info("Using simulated chat logs (in-memory).")

if df is None:
    st.warning("No data available. Upload a file or enable simulated data.")
    st.stop()

# Basic preview and preprocessing
st.header("Raw data preview")
df_preview = df.head(200)
st.dataframe(df_preview)

# ensure timestamp
if 'timestamp' in df.columns:
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
else:
    df['timestamp'] = pd.to_datetime('now')

# Filters
st.sidebar.header("Filters")
min_date = df['timestamp'].min().date()
max_date = df['timestamp'].max().date()
date_range = st.sidebar.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
platforms = df.get('platform', pd.Series(dtype=str)).dropna().unique().tolist()
# platform optional; many logs won't have it
selected_platforms = st.sidebar.multiselect("Platform (if available)", options=platforms, default=platforms)

# apply basic filters
mask = (df['timestamp'].dt.date >= date_range[0]) & (df['timestamp'].dt.date <= date_range[1])
if selected_platforms:
    if 'platform' in df.columns:
        mask &= df['platform'].isin(selected_platforms)
filtered = df[mask].copy()
st.markdown(f"**Filtered rows:** {len(filtered):,}")

# -----------------------
# Segment analysis
# -----------------------
st.subheader("User segmentation & fallback rates")
segment_analysis, df_segmented = build_segment_analysis(filtered)
if segment_analysis.empty:
    st.info("No segmentation possible with current filters.")
else:
    fig_seg = px.bar(segment_analysis, x='user_segment', y='user_count', title='User Segmentation by Primary Intent',
                     labels={'user_segment':'Primary Intent','user_count':'Unique Users'}, text='user_count')
    st.plotly_chart(fig_seg, use_container_width=True)
    if save_pngs:
        fig_seg.write_image("user_segmentation.png")
    fig_fallback = px.bar(segment_analysis.sort_values('avg_fallback_rate', ascending=False),
                          x='user_segment', y='avg_fallback_rate', title='Average Fallback Rate per Segment',
                          labels={'avg_fallback_rate':'Fallback Rate (%)', 'user_segment':'Primary Intent'})
    st.plotly_chart(fig_fallback, use_container_width=True)
    if save_pngs:
        fig_fallback.write_image("fallback_rate.png")
    st.dataframe(segment_analysis)

# -----------------------
# Funnel & journeys
# -----------------------
st.subheader("Funnel & Top Journeys")
funnel_df = build_funnel_from_sessions(df_segmented)
fig_funnel = px.bar(funnel_df, x='count', y='stage', orientation='h', title='Conversion Funnel (session-level)')
st.plotly_chart(fig_funnel, use_container_width=True)
st.dataframe(funnel_df)

top_j, journeys_df = top_journeys(filtered, n=20)
if not top_j.empty:
    fig_j = px.bar(top_j.sort_values('sessions', ascending=True), x='sessions', y='journey', orientation='h', title='Top Journeys')
    st.plotly_chart(fig_j, use_container_width=True)
    st.dataframe(top_j)
    if save_pngs:
        fig_j.write_image("top_journeys.png")
else:
    st.info("No journey data available.")

# Sankey (simple edges)
def journeys_to_sankey(df, top_n=30):
    journeys = df.sort_values(['session_id','timestamp']).groupby('session_id')['predicted_intent'].apply(lambda x: ' > '.join(x.astype(str))).reset_index(name='journey')['journey']
    edges = {}
    for j in journeys.dropna():
        parts = [p.strip() for p in j.split('>') if p.strip()]
        for i in range(len(parts)-1):
            edges[(parts[i], parts[i+1])] = edges.get((parts[i], parts[i+1]), 0) + 1
    top = sorted(edges.items(), key=lambda x: x[1], reverse=True)[:top_n]
    nodes = {}
    for (s,t),v in top:
        if s not in nodes: nodes[s] = len(nodes)
        if t not in nodes: nodes[t] = len(nodes)
    source = [nodes[s] for (s,t),v in top]
    target = [nodes[t] for (s,t),v in top]
    value  = [v for (s,t),v in top]
    labels = [k for k in nodes.keys()]
    return source, target, value, labels

src, tgt, val, lbls = journeys_to_sankey(filtered, top_n=30)
if lbls:
    sankey_fig = go.Figure(data=[go.Sankey(node=dict(label=lbls, pad=15), link=dict(source=src, target=tgt, value=val))])
    sankey_fig.update_layout(title_text="Journey Sankey (top edges)", height=500)
    st.plotly_chart(sankey_fig, use_container_width=True)

# -----------------------
# A/B Test
# -----------------------
st.subheader("A/B Test Analysis (simulated)")
contingency, chi2, p_value, completion_rates = run_ab_test_analysis()
st.write("Contingency table (version x task_completed):")
st.dataframe(contingency)
st.write(f"Chi-square: {chi2:.3f}  —  p-value: {p_value:.4f}")
if p_value < 0.05:
    st.success("Statistically significant difference between A and B (p < 0.05).")
else:
    st.info("No statistically significant difference detected (p >= 0.05).")
fig_ab = go.Figure(data=[go.Bar(x=completion_rates['version'], y=completion_rates['task_completed'],
                                text=[f"{v:.1f}%" for v in completion_rates['task_completed']],
                                textposition='auto')])
fig_ab.update_layout(title_text='A/B Test: Task Completion Rate (%)', yaxis_title='Completion %')
st.plotly_chart(fig_ab, use_container_width=True)
if save_pngs:
    fig_ab.write_image("ab_test_results.png")

# -----------------------
# Intent discovery
# -----------------------
st.subheader("Intent discovery (cluster misunderstood utterances)")
default_unseen = [
    "Can I get a discount as BSBI student?",
    "Do you have a discount for BSBI students?",
    "Is there a promo for BSBI students?",
    "Can you please match the prize with Zalando?",
    "Will you check the price on their Website?",
    "I want a price match guarantee from you",
    "My package is lost, what should I do next",
    "The delivery never came to my place"
]
text_input = st.text_area("Paste candidate misunderstood utterances (one per line) for clustering", value="\n".join(default_unseen), height=160)
if st.button("Run clustering for new intents"):
    utterances = [u.strip() for u in text_input.splitlines() if u.strip()]
    if len(utterances) < 2:
        st.warning("Add at least 2 utterances.")
    else:
        clusters = discover_new_intents(utterances, n_clusters=3)
        for cid, items in clusters.items():
            st.markdown(f"**Cluster {cid}**")
            for it in items:
                st.write(f"- {it}")

# -----------------------
# Raw filtered and download
# -----------------------
st.subheader("Filtered raw data (first 500 rows)")
st.dataframe(filtered.head(500))

# Download filtered CSV
buffer = io.StringIO()
filtered.to_csv(buffer, index=False)
buffer.seek(0)
st.download_button("Download filtered CSV", buffer.getvalue(), file_name="chat_logs_filtered.csv", mime="text/csv")

st.markdown("---")
st.markdown("**Notes & next steps:** You can (1) connect this dashboard to your production DB, (2) augment the A/B test loader to accept experiment data, and (3) add automated alerts for fallback spikes. Ask me and I'll produce that code.")
