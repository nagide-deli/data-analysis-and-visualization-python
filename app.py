# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import re

# Set page configuration
st.set_page_config(
    page_title="CORD-19 Data Explorer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2e86ab;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.markdown('<div class="main-header">CORD-19 COVID-19 Research Explorer</div>', unsafe_allow_html=True)
st.write("Explore the CORD-19 dataset containing metadata about COVID-19 research papers.")

@st.cache_data
def load_data():
    """Load and cache the dataset"""
    try:
        df = pd.read_csv('metadata.csv')
        return df
    except FileNotFoundError:
        st.error("Please make sure 'metadata.csv' is in the same directory as this script.")
        return None

@st.cache_data
def clean_data(df):
    """Clean the dataset"""
    df_clean = df.copy()
    
    # Handle dates
    df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
    df_clean['publication_year'] = df_clean['publish_time'].dt.year.fillna(2020)
    
    # Word counts
    df_clean['abstract_word_count'] = df_clean['abstract'].apply(
        lambda x: len(str(x).split()) if pd.notnull(x) else 0
    )
    df_clean['title_word_count'] = df_clean['title'].apply(
        lambda x: len(str(x).split()) if pd.notnull(x) else 0
    )
    
    # Clean journal names
    df_clean['journal_clean'] = df_clean['journal'].str.lower().str.strip().fillna('Unknown')
    
    return df_clean

# Load data
df = load_data()
if df is None:
    st.stop()

df_clean = clean_data(df)

# Sidebar
st.sidebar.title("Filters and Controls")

# Year range selector
min_year = int(df_clean['publication_year'].min())
max_year = int(df_clean['publication_year'].max())
year_range = st.sidebar.slider(
    "Select publication year range:",
    min_value=min_year,
    max_value=max_year,
    value=(min_year, max_year)
)

# Filter data based on selection
filtered_df = df_clean[
    (df_clean['publication_year'] >= year_range[0]) & 
    (df_clean['publication_year'] <= year_range[1])
]

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Publications Analysis", "Content Analysis", "Data Sample"])

with tab1:
    st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Papers", f"{len(filtered_df):,}")
    
    with col2:
        st.metric("Date Range", f"{year_range[0]} - {year_range[1]}")
    
    with col3:
        unique_journals = filtered_df['journal_clean'].nunique()
        st.metric("Unique Journals", f"{unique_journals:,}")
    
    with col4:
        avg_abstract_length = filtered_df['abstract_word_count'].mean()
        st.metric("Avg Abstract Length", f"{avg_abstract_length:.1f} words")
    
    # Publication trend
    st.markdown('<div class="section-header">Publication Trend</div>', unsafe_allow_html=True)
    
    yearly_counts = filtered_df['publication_year'].value_counts().sort_index()
    
    fig = px.line(
        x=yearly_counts.index,
        y=yearly_counts.values,
        title='Publications Over Time',
        labels={'x': 'Year', 'y': 'Number of Publications'}
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.markdown('<div class="section-header">Journal Analysis</div>', unsafe_allow_html=True)
    
    # Top journals
    top_journals_count = st.sidebar.slider("Number of top journals to show:", 5, 20, 10)
    journal_counts = filtered_df['journal_clean'].value_counts().head(top_journals_count)
    
    fig = px.bar(
        x=journal_counts.values,
        y=journal_counts.index,
        orientation='h',
        title=f'Top {top_journals_count} Journals by Publication Count',
        labels={'x': 'Number of Publications', 'y': 'Journal'}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Source distribution
    if 'source_x' in filtered_df.columns:
        st.markdown('<div class="section-header">Source Distribution</div>', unsafe_allow_html=True)
        
        source_counts = filtered_df['source_x'].value_counts().head(10)
        fig = px.pie(
            values=source_counts.values,
            names=source_counts.index,
            title='Top 10 Sources'
        )
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.markdown('<div class="section-header">Content Analysis</div>', unsafe_allow_html=True)
    
    # Word frequency analysis
    analysis_type = st.radio("Analyze:", ["Titles", "Abstracts"], horizontal=True)
    
    column = 'title' if analysis_type == "Titles" else 'abstract'
    top_words_count = st.slider("Number of top words to show:", 10, 50, 20)
    
    # Combine text and find common words
    all_text = ' '.join(filtered_df[column].dropna().astype(str))
    words = re.findall(r'\b[a-zA-Z]{4,}\b', all_text.lower())
    
    # Filter stop words
    stop_words = {'this', 'that', 'with', 'from', 'have', 'which', 'their', 'were', 'been', 'they',
                  'the', 'and', 'of', 'in', 'to', 'a', 'for', 'on', 'as', 'by', 'is', 'are', 'was'}
    
    word_freq = Counter([word for word in words if word not in stop_words and not word.isdigit()])
    top_words = word_freq.most_common(top_words_count)
    
    words, counts = zip(*top_words)
    
    fig = px.bar(
        x=counts,
        y=words,
        orientation='h',
        title=f'Top {top_words_count} Words in {analysis_type}',
        labels={'x': 'Frequency', 'y': 'Word'}
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Word cloud
    st.markdown('<div class="section-header">Word Cloud</div>', unsafe_allow_html=True)
    
    if st.button("Generate Word Cloud"):
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(all_text)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(f'Word Cloud of {analysis_type}')
        st.pyplot(fig)

with tab4:
    st.markdown('<div class="section-header">Data Sample</div>', unsafe_allow_html=True)
    
    sample_size = st.slider("Sample size:", 5, 100, 10)
    
    st.dataframe(
        filtered_df[['title', 'journal', 'publication_year', 'abstract_word_count']].head(sample_size),
        use_container_width=True
    )
    
    # Data summary
    st.markdown('<div class="section-header">Data Summary</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Missing Values Summary:**")
        missing_data = filtered_df.isnull().sum()
        missing_data = missing_data[missing_data > 0]
        for col, count in missing_data.items():
            st.write(f"{col}: {count} missing values ({count/len(filtered_df)*100:.1f}%)")
    
    with col2:
        st.write("**Column Information:**")
        st.write(f"Total columns: {len(filtered_df.columns)}")
        st.write(f"Total rows: {len(filtered_df):,}")
        st.write(f"Memory usage: {filtered_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# Footer
st.sidebar.markdown("---")
st.sidebar.info(
    "CORD-19 Dataset Explorer | "
    "COVID-19 Research Analysis | "
    "Built with Streamlit"
)