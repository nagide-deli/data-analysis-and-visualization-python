# cord19_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import re
import os
import sys
import warnings
warnings.filterwarnings('ignore')

def setup_plotting():
    """Set up matplotlib styling"""
    plt.style.use('default')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (12, 8)

def create_sample_data():
    """Create realistic sample CORD-19 data"""
    print("Creating sample CORD-19 dataset...")
    
    # Realistic sample data that mimics the actual CORD-19 structure
    np.random.seed(42)  # For reproducible results
    
    # Sample journals and sources
    journals = ['The Lancet', 'Nature', 'Science', 'JAMA', 'BMJ', 'NEJM', 'Cell', 
                'PNAS', 'PLOS One', 'BioRxiv', 'MedRxiv', 'Elsevier', 'Springer']
    
    sources = ['WHO', 'PubMed', 'PubMed Central', 'Elsevier', 'Springer', 
               'BioRxiv', 'MedRxiv', 'CZI', 'Other']
    
    # COVID-19 related keywords for realistic titles
    covid_keywords = [
        'COVID-19', 'SARS-CoV-2', 'pandemic', 'vaccine', 'treatment', 
        'transmission', 'lockdown', 'epidemiology', 'clinical', 'public health',
        'diagnostic', 'therapeutic', 'virology', 'immunology', 'genomic',
        'variant', 'mask', 'social distancing', 'mortality', 'ICU'
    ]
    
    # Generate sample data
    n_samples = 500  # Reduced size for faster processing
    
    data = {
        'cord_uid': [f'cord_uid_{i:05d}' for i in range(n_samples)],
        'title': [],
        'abstract': [],
        'journal': np.random.choice(journals, n_samples),
        'publish_time': pd.date_range('2019-12-01', periods=n_samples, freq='D').strftime('%Y-%m-%d'),
        'source_x': np.random.choice(sources, n_samples),
        'authors': [f'Author_{i} et al.' for i in range(n_samples)],
        'url': [f'https://example.com/paper_{i}' for i in range(n_samples)]
    }
    
    # Generate realistic titles and abstracts
    for i in range(n_samples):
        # Create realistic title
        keywords = np.random.choice(covid_keywords, size=3, replace=False)
        title = f"Study of {keywords[0]}, {keywords[1]}, and {keywords[2]} in COVID-19 Patients"
        data['title'].append(title)
        
        # Create realistic abstract
        abstract = f"This research paper investigates the impact of {keywords[0]} on COVID-19 outcomes. "
        abstract += f"The study examines the relationship between {keywords[1]} and patient recovery rates. "
        abstract += f"Findings suggest that {keywords[2]} plays a significant role in disease progression. "
        abstract += "Further research is needed to confirm these results."
        data['abstract'].append(abstract)
    
    df = pd.DataFrame(data)
    
    # Save the sample data
    df.to_csv('sample_metadata.csv', index=False)
    print(f"Created sample_metadata.csv with {n_samples} records")
    
    return df

def load_data():
    """Load data with error handling - tries multiple file options"""
    file_options = ['metadata.csv', 'sample_metadata.csv']
    
    for file_name in file_options:
        if os.path.exists(file_name):
            print(f"Loading {file_name}...")
            try:
                df = pd.read_csv(file_name)
                print(f"✅ Successfully loaded {file_name}")
                print(f"📊 Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
                return df, file_name
            except Exception as e:
                print(f"❌ Error loading {file_name}: {e}")
                continue
    
    # If no files found, create sample data
    print("❌ No data files found. Creating sample data...")
    df = create_sample_data()
    return df, 'sample_metadata.csv'

def clean_data(df):
    """Clean and prepare the data"""
    print("\n🧹 Cleaning data...")
    
    cleaned_df = df.copy()
    
    # Handle publication dates
    cleaned_df['publish_time'] = pd.to_datetime(cleaned_df['publish_time'], errors='coerce')
    
    # Extract year
    cleaned_df['publication_year'] = cleaned_df['publish_time'].dt.year
    cleaned_df['publication_year'] = cleaned_df['publication_year'].fillna(2020).astype(int)
    
    # Handle missing values in key columns
    text_columns = ['title', 'journal', 'abstract', 'authors']
    for col in text_columns:
        if col in cleaned_df.columns:
            cleaned_df[col] = cleaned_df[col].fillna(f'Unknown {col.title()}')
    
    # Create word counts
    cleaned_df['abstract_word_count'] = cleaned_df['abstract'].apply(
        lambda x: len(str(x).split()) if pd.notnull(x) else 0
    )
    cleaned_df['title_word_count'] = cleaned_df['title'].apply(
        lambda x: len(str(x).split()) if pd.notnull(x) else 0
    )
    
    # Clean journal names
    if 'journal' in cleaned_df.columns:
        cleaned_df['journal_clean'] = cleaned_df['journal'].str.lower().str.strip().fillna('unknown')
    
    print("✅ Data cleaning completed!")
    return cleaned_df

def analyze_publications_over_time(df):
    """Analyze publication trends"""
    print("\n📈 Analyzing publication trends...")
    
    yearly_counts = df['publication_year'].value_counts().sort_index()
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(yearly_counts.index, yearly_counts.values, color='skyblue', edgecolor='navy')
    plt.title('Number of COVID-19 Publications by Year', fontsize=16, fontweight='bold')
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Number of Publications', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{int(height)}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('publications_by_year.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return yearly_counts

def analyze_top_journals(df, top_n=10):
    """Analyze top publishing journals"""
    print(f"\n🏥 Analyzing top {top_n} journals...")
    
    if 'journal_clean' not in df.columns:
        print("❌ Journal data not available")
        return pd.Series()
    
    journal_counts = df['journal_clean'].value_counts().head(top_n)
    
    plt.figure(figsize=(12, 8))
    journal_counts.plot(kind='barh')
    plt.title(f'Top {top_n} Journals Publishing COVID-19 Research', fontsize=16, fontweight='bold')
    plt.xlabel('Number of Publications', fontsize=12)
    plt.tight_layout()
    plt.savefig('top_journals.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return journal_counts

def analyze_word_frequencies(df, column='title', top_n=15):
    """Analyze word frequencies"""
    print(f"\n🔤 Analyzing word frequencies in {column}...")
    
    if column not in df.columns:
        print(f"❌ Column '{column}' not found")
        return []
    
    # Combine all text
    all_text = ' '.join(df[column].astype(str))
    
    # Clean and count words
    words = re.findall(r'\b[a-zA-Z]{3,}\b', all_text.lower())
    
    # Common stop words to exclude
    stop_words = {
        'the', 'and', 'of', 'in', 'to', 'a', 'for', 'with', 'on', 'as', 
        'by', 'from', 'that', 'this', 'is', 'are', 'was', 'were', 'be',
        'have', 'has', 'had', 'but', 'or', 'an', 'it', 'which', 'not',
        'study', 'research', 'paper', 'article', 'review'
    }
    
    # Filter words
    filtered_words = [word for word in words if word not in stop_words and not word.isdigit()]
    word_freq = Counter(filtered_words)
    top_words = word_freq.most_common(top_n)
    
    # Create visualization
    if top_words:
        words, counts = zip(*top_words)
        
        plt.figure(figsize=(12, 8))
        plt.barh(words, counts, color='lightcoral')
        plt.title(f'Top {top_n} Most Frequent Words in {column.capitalize()}s', fontsize=16, fontweight='bold')
        plt.xlabel('Frequency', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'word_frequency_{column}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    return top_words

def create_wordcloud(df, column='title'):
    """Create word cloud"""
    print(f"\n☁️ Creating word cloud for {column}...")
    
    try:
        if column not in df.columns:
            print(f"❌ Column '{column}' not found")
            return
            
        text = ' '.join(df[column].astype(str))
        
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            max_words=100,
            colormap='viridis',
            collocations=False
        ).generate(text)
        
        plt.figure(figsize=(12, 6))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(f'Word Cloud of {column.capitalize()}s', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'wordcloud_{column}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    except Exception as e:
        print(f"❌ Error creating word cloud: {e}")

def analyze_sources(df):
    """Analyze paper distribution by source"""
    if 'source_x' not in df.columns:
        print("❌ Source column not found in dataset")
        return None
        
    print("\n📚 Analyzing sources...")
    
    source_counts = df['source_x'].value_counts().head(10)
    
    plt.figure(figsize=(10, 8))
    plt.pie(source_counts.values, labels=source_counts.index, autopct='%1.1f%%', startangle=90)
    plt.title('Distribution of Papers by Source', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('sources_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return source_counts

def analyze_abstract_length(df):
    """Analyze abstract length distribution"""
    print("\n📏 Analyzing abstract length distribution...")
    
    plt.figure(figsize=(10, 6))
    df['abstract_word_count'].hist(bins=30, edgecolor='black', alpha=0.7, color='lightgreen')
    plt.title('Distribution of Abstract Word Counts', fontsize=16, fontweight='bold')
    plt.xlabel('Word Count')
    plt.ylabel('Number of Papers')
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('abstract_length_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return df['abstract_word_count'].describe()

def generate_report(df, filename):
    """Generate a summary report"""
    print("\n" + "="*60)
    print("📊 CORD-19 COVID-19 RESEARCH ANALYSIS REPORT")
    print("="*60)
    
    print(f"\n📁 Dataset: {filename}")
    print(f"📈 Total publications: {len(df):,}")
    print(f"📅 Date range: {df['publication_year'].min()} - {df['publication_year'].max()}")
    
    if 'journal_clean' in df.columns:
        print(f"🏥 Unique journals: {df['journal_clean'].nunique():,}")
    
    print(f"\n📊 Key Statistics:")
    print(f"   Average abstract length: {df['abstract_word_count'].mean():.1f} words")
    print(f"   Average title length: {df['title_word_count'].mean():.1f} words")
    
    print(f"\n📅 Publication Years:")
    yearly_counts = df['publication_year'].value_counts().sort_index()
    for year, count in yearly_counts.items():
        print(f"   {year}: {count} publications")
    
    if 'journal_clean' in df.columns:
        print(f"\n🏥 Top 5 Journals:")
        top_journals = df['journal_clean'].value_counts().head(5)
        for journal, count in top_journals.items():
            print(f"   {journal.title()}: {count} publications")
    
    # Missing data summary
    print(f"\n❓ Missing Values Summary:")
    missing_data = df.isnull().sum()
    missing_data = missing_data[missing_data > 0]
    if len(missing_data) > 0:
        for col, count in missing_data.items():
            percentage = (count / len(df)) * 100
            print(f"   {col}: {count} missing values ({percentage:.1f}%)")
    else:
        print("   ✅ No missing values in key columns")

def main():
    """Main analysis function"""
    print("🚀 Starting CORD-19 Data Analysis...")
    print("="*50)
    
    # Set up plotting
    setup_plotting()
    
    # Load data
    df, filename = load_data()
    
    # Basic exploration
    print(f"\n🔍 Basic dataset info:")
    print(f"   Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"   Columns: {list(df.columns)}")
    
    # Clean data
    cleaned_df = clean_data(df)
    
    # Perform analyses
    print(f"\n📊 Performing analyses...")
    
    yearly_counts = analyze_publications_over_time(cleaned_df)
    top_journals = analyze_top_journals(cleaned_df)
    title_words = analyze_word_frequencies(cleaned_df, 'title')
    abstract_words = analyze_word_frequencies(cleaned_df, 'abstract')
    
    # Create word clouds
    create_wordcloud(cleaned_df, 'title')
    create_wordcloud(cleaned_df, 'abstract')
    
    # Source analysis (if column exists)
    sources = analyze_sources(cleaned_df)
    
    # Abstract length analysis
    abstract_stats = analyze_abstract_length(cleaned_df)
    
    # Generate report
    generate_report(cleaned_df, filename)
    
    # Success message
    print(f"\n✅ Analysis completed successfully!")
    print(f"\n📁 Generated files:")
    files = [
        'publications_by_year.png',
        'top_journals.png', 
        'word_frequency_title.png',
        'word_frequency_abstract.png',
        'wordcloud_title.png',
        'wordcloud_abstract.png',
        'abstract_length_distribution.png'
    ]
    
    for file in files:
        if os.path.exists(file):
            print(f"   ✅ {file}")
    
    print(f"\n💡 Key Insights:")
    if not yearly_counts.empty:
        max_year = yearly_counts.idxmax()
        max_count = yearly_counts.max()
        print(f"   📈 Peak publication year: {max_year} ({max_count} papers)")
    
    if not top_journals.empty:
        print(f"   🏥 Top journal: {top_journals.index[0].title()} ({top_journals.iloc[0]} publications)")
    
    if title_words:
        print(f"   🔤 Most common word in titles: '{title_words[0][0]}' ({title_words[0][1]} occurrences)")
    
    print(f"\n🎯 Next steps:")
    print(f"   1. To use real data, download metadata.csv from Kaggle")
    print(f"   2. Place it in the same directory as this script")
    print(f"   3. Run the script again")

if __name__ == "__main__":
    main()