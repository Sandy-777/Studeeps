import streamlit as st
import PyPDF2
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import re
import io
import time
from datetime import datetime
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from collections import Counter
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from io import BytesIO
import json
import hashlib

# Configure Streamlit page
st.set_page_config(
    page_title="StudyMate - AI PDF Q&A",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for attractive UI
st.markdown("""
<style>
    /* Main container styling */
    .main {
        padding-top: 2rem;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    
    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
        opacity: 0.9;
    }
    
    /* Feature cards */
    .feature-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    
    /* Status indicators */
    .status-success {
        color: #28a745;
        font-weight: bold;
        padding: 0.5rem 1rem;
        background: #d4edda;
        border-radius: 5px;
        border: 1px solid #c3e6cb;
    }
    
    .status-error {
        color: #dc3545;
        font-weight: bold;
        padding: 0.5rem 1rem;
        background: #f8d7da;
        border-radius: 5px;
        border: 1px solid #f5c6cb;
    }
    
    .status-info {
        color: #0c5460;
        font-weight: bold;
        padding: 0.5rem 1rem;
        background: #d1ecf1;
        border-radius: 5px;
        border: 1px solid #bee5eb;
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: bold;
        transition: transform 0.2s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }
    
    /* Metrics */
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Download required NLTK data
@st.cache_resource
def download_nltk_data():
    try:
        # Try to find punkt_tab first (newer NLTK versions)
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        try:
            nltk.download('punkt_tab')
        except:
            # Fallback to punkt for older versions
            try:
                nltk.download('punkt')
            except:
                pass
    
    try:
        # Try punkt if punkt_tab doesn't work
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        try:
            nltk.download('punkt')
        except:
            pass
    
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        try:
            nltk.download('stopwords')
        except:
            pass

# Download NLTK data with error handling
try:
    download_nltk_data()
except Exception as e:
    st.warning(f"NLTK setup warning: {e}. Some features may be limited.")

class StudyMate:
    def __init__(self):
        pass
        
    def load_model(self):
        """Load the IBM Granite model"""
        try:
            with st.spinner("🤖 Loading IBM Granite model... This may take a few minutes."):
                tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.3-2b-instruct")
                model = AutoModelForCausalLM.from_pretrained(
                    "ibm-granite/granite-3.3-2b-instruct",
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto" if torch.cuda.is_available() else None
                )
                return tokenizer, model, True, "✅ Model loaded successfully!"
        except Exception as e:
            return None, None, False, f"❌ Error loading model: {str(e)}"
    
    def extract_text_from_pdf(self, pdf_file):
        """Extract text content from uploaded PDF"""
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text_content = ""
            
            for page_num, page in enumerate(pdf_reader.pages):
                text_content += f"\n--- Page {page_num + 1} ---\n"
                text_content += page.extract_text()
            
            return text_content, len(pdf_reader.pages)
        except Exception as e:
            st.error(f"Error processing PDF: {str(e)}")
            return "", 0
    
    def split_into_sections(self, text, section_size=1000):
        """Split text into manageable sections"""
        try:
            sentences = sent_tokenize(text)
        except LookupError:
            # Fallback to simple sentence splitting if NLTK data is not available
            sentences = text.split('. ')
            sentences = [s + '.' for s in sentences if s.strip()]
        
        sections = []
        current_section = ""
        
        for sentence in sentences:
            if len(current_section) + len(sentence) < section_size:
                current_section += sentence + " "
            else:
                if current_section:
                    sections.append(current_section.strip())
                current_section = sentence + " "
        
        if current_section:
            sections.append(current_section.strip())
        
        return sections
    
    def find_relevant_context(self, question, text_sections, top_k=3):
        """Find most relevant sections based on question"""
        try:
            question_words = set(word_tokenize(question.lower()))
            stop_words = set(stopwords.words('english'))
        except LookupError:
            # Fallback to simple word splitting if NLTK is not available
            question_words = set(question.lower().split())
            stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should'])
        
        question_words = question_words - stop_words
        
        section_scores = []
        for i, section in enumerate(text_sections):
            try:
                section_words = set(word_tokenize(section.lower())) - stop_words
            except LookupError:
                section_words = set(section.lower().split()) - stop_words
            
            overlap = len(question_words.intersection(section_words))
            section_scores.append((i, overlap, section))
        
        section_scores.sort(key=lambda x: x[1], reverse=True)
        return section_scores[:top_k]
    
    def generate_response(self, prompt, tokenizer, model):
        """Generate response using IBM Granite model"""
        try:
            messages = [{"role": "user", "content": prompt}]
            
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, 
                    max_new_tokens=200,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[-1]:], 
                skip_special_tokens=True
            )
            
            return response.strip()
        except Exception as e:
            return f"❌ Error generating response: {str(e)}"

# Initialize StudyMate
if 'study_mate' not in st.session_state:
    st.session_state.study_mate = StudyMate()

if 'pdf_content' not in st.session_state:
    st.session_state.pdf_content = ""

if 'pdf_sections' not in st.session_state:
    st.session_state.pdf_sections = []

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False

if 'tokenizer' not in st.session_state:
    st.session_state.tokenizer = None

if 'model' not in st.session_state:
    st.session_state.model = None

if 'pdf_stats' not in st.session_state:
    st.session_state.pdf_stats = {}

# Header
st.markdown("""
<div class="main-header">
    <h1>🎓 StudyMate</h1>
    <p>AI-Powered PDF-Based Q&A System for Students</p>
    <p>Upload your study materials, ask questions, and get contextual summaries!</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("## 🚀 Setup & Configuration")
    
    # Model Loading
    st.markdown("### 🤖 AI Model")
    if not st.session_state.model_loaded:
        if st.button("Load IBM Granite Model", type="primary", use_container_width=True):
            tokenizer, model, success, message = st.session_state.study_mate.load_model()
            if success:
                st.session_state.model_loaded = True
                st.session_state.tokenizer = tokenizer
                st.session_state.model = model
                st.success(message)
            else:
                st.error(message)
    else:
        st.success("✅ Model loaded and ready!")
    
    # PDF Upload
    st.markdown("### 📄 Document Upload")
    uploaded_file = st.file_uploader(
        "Upload your PDF document",
        type=['pdf'],
        help="Upload a PDF file to start asking questions about its content"
    )
    
    if uploaded_file is not None:
        if st.button("Process PDF", type="secondary", use_container_width=True):
            with st.spinner("Processing PDF..."):
                text_content, num_pages = st.session_state.study_mate.extract_text_from_pdf(uploaded_file)
                st.session_state.pdf_content = text_content
                st.session_state.pdf_sections = st.session_state.study_mate.split_into_sections(text_content)
                
                # Calculate stats
                word_count = len(text_content.split())
                st.session_state.pdf_stats = {
                    'pages': num_pages,
                    'characters': len(text_content),
                    'words': word_count,
                    'sections': len(st.session_state.pdf_sections)
                }
                
                st.success(f"✅ PDF processed! {num_pages} pages, {word_count:,} words")
    
    # PDF Statistics
    if st.session_state.pdf_stats:
        st.markdown("### 📊 Document Statistics")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Pages", st.session_state.pdf_stats['pages'])
            st.metric("Words", f"{st.session_state.pdf_stats['words']:,}")
        with col2:
            st.metric("Characters", f"{st.session_state.pdf_stats['characters']:,}")
            st.metric("Sections", st.session_state.pdf_stats['sections'])

# Main content area
if st.session_state.pdf_content:
    # Tabs for different features
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "💬 Q&A Chat", 
        "📝 Contextual Summary", 
        "🔍 Key Topics", 
        "📚 Study Questions", 
        "📈 Analytics", 
        "📜 Chat History"
    ])
    
    with tab1:
        st.markdown("## 💬 Ask Questions About Your PDF")
        
        question = st.text_input(
            "Enter your question:",
            placeholder="What is the main concept discussed in chapter 2?",
            help="Ask any question about the content of your PDF"
        )
        
        col1, col2 = st.columns([3, 1])
        with col2:
            ask_button = st.button("🚀 Get Answer", type="primary", use_container_width=True)
        
        if ask_button and question and st.session_state.model_loaded:
            with st.spinner("🤔 Analyzing and generating answer..."):
                # Find relevant context
                relevant_sections = st.session_state.study_mate.find_relevant_context(
                    question, st.session_state.pdf_sections
                )
                
                if relevant_sections:
                    context = relevant_sections[0][2]
                    
                    # Generate answer
                    answer_prompt = f"""Based on the following context from a PDF document, answer the question concisely and accurately.

Context: {context}

Question: {question}

Answer:"""

                    answer = call_granite_with_context(answer_prompt)
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        'timestamp': datetime.now(),
                        'question': question,
                        'answer': answer,
                        'context': context[:500] + "..." if len(context) > 500 else context
                    })
                    
                    # Display answer
                    st.markdown("### 🎯 Answer")
                    st.write(answer)
                    
                    # Display context used
                    with st.expander("📖 Context Used"):
                        st.write(context[:1000] + "..." if len(context) > 1000 else context)
                else:
                    st.warning("❌ No relevant context found in the PDF for your question.")
        elif ask_button and question and not st.session_state.model_loaded:
            st.error("❌ Please load the AI model first from the sidebar!")
        elif ask_button and not question:
            st.warning("❌ Please enter a question!")
    
    with tab2:
        st.markdown("## 📝 Contextual Summarization")
        
        summary_topic = st.text_input(
            "Enter topic or section to summarize:",
            placeholder="Introduction, Chapter 1, Machine Learning, etc.",
            help="Specify a topic or section you want summarized"
        )
        
        if st.button("📋 Generate Summary", type="primary") and summary_topic and st.session_state.model_loaded:
            with st.spinner("📝 Generating contextual summary..."):
                # Find relevant sections
                relevant_sections = st.session_state.study_mate.find_relevant_context(
                    summary_topic, st.session_state.pdf_sections, top_k=3
                )
                
                if relevant_sections:
                    # Combine relevant sections
                    combined_text = ""
                    for _, score, section in relevant_sections:
                        combined_text += section + "\n\n"
                    
                    # Generate summary
                    summary_prompt = f"""Create a comprehensive yet concise summary of the following text. Focus on key concepts, main points, and important details:

{combined_text[:2000]}

Summary:"""
                    
                    summary = st.session_state.study_mate.generate_response(summary_prompt)
                    
                    st.markdown("### 📋 Summary")
                    st.write(summary)
                    
                    # Show relevance scores
                    with st.expander("🎯 Relevance Scores"):
                        for i, (idx, score, section) in enumerate(relevant_sections):
                            st.write(f"**Section {i+1}** (Score: {score}): {section[:200]}...")
    
    with tab3:
        st.markdown("## 🔍 Key Topics Analysis")
        
        if st.button("🔍 Extract Key Topics", type="primary"):
            with st.spinner("Analyzing document for key topics..."):
                # Extract keywords with fallback
                try:
                    words = word_tokenize(st.session_state.pdf_content.lower())
                    stop_words = set(stopwords.words('english'))
                except LookupError:
                    # Fallback to simple splitting if NLTK is not available
                    words = st.session_state.pdf_content.lower().split()
                    stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'])
                
                words = [word for word in words if word.isalpha() and word not in stop_words and len(word) > 3]
                
                word_freq = Counter(words)
                top_topics = word_freq.most_common(15)
                
                # Create visualization
                topics_df = pd.DataFrame(top_topics, columns=['Topic', 'Frequency'])
                
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown("### 📊 Topic Frequency Chart")
                    fig = px.bar(
                        topics_df.head(10), 
                        x='Frequency', 
                        y='Topic', 
                        orientation='h',
                        title="Top 10 Most Frequent Topics",
                        color='Frequency',
                        color_continuous_scale='viridis'
                    )
                    fig.update_layout(height=500)
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.markdown("### 📝 Key Topics List")
                    for i, (topic, freq) in enumerate(top_topics[:10], 1):
                        st.write(f"**{i}. {topic.capitalize()}** - {freq} mentions")
                    
                    # Word cloud data
                    st.markdown("### 🌐 Topics Overview")
                    topics_text = " | ".join([f"{topic} ({freq})" for topic, freq in top_topics[:10]])
                    st.text_area("Topics Summary", topics_text, height=100)
    
    with tab4:
        st.markdown("## 📚 Study Questions Generator")
        
        col1, col2 = st.columns([3, 1])
        with col1:
            question_type = st.selectbox(
                "Question Type:",
                ["General Questions", "Multiple Choice", "Short Answer", "Essay Questions"]
            )
        
        with col2:
            num_questions = st.number_input("Number of Questions:", min_value=3, max_value=10, value=5)
        
        if st.button("📚 Generate Study Questions", type="primary") and st.session_state.model_loaded:
            with st.spinner("🎓 Creating study questions..."):
                # Sample content from different sections
                sample_content = ""
                for i in range(0, min(5, len(st.session_state.pdf_sections)), 1):
                    sample_content += st.session_state.pdf_sections[i][:500] + "\n\n"
                
                prompt = f"""Based on the following educational content, generate {num_questions} {question_type.lower()} that would help students understand and review the key concepts:

{sample_content}

Generate {num_questions} {question_type.lower()} in a clear, educational format:"""
                
                questions = generate_ai_response(prompt)
                
                st.markdown("### 🎯 Generated Study Questions")
                st.write(questions)
                
                # Download option
                questions_json = {
                    'type': question_type,
                    'count': num_questions,
                    'generated_at': datetime.now().isoformat(),
                    'questions': questions
                }
                
                st.download_button(
                    label="📥 Download Questions",
                    data=json.dumps(questions_json, indent=2),
                    file_name=f"study_questions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
        elif not st.session_state.model_loaded:
            if st.button("📚 Generate Study Questions", type="primary"):
                st.error("❌ Please load the AI model first from the sidebar!")
    
    with tab5:
        st.markdown("## 📈 Document Analytics")
        
        if st.session_state.pdf_stats:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    label="📄 Total Pages",
                    value=st.session_state.pdf_stats['pages'],
                    delta=None
                )
            
            with col2:
                st.metric(
                    label="📝 Word Count",
                    value=f"{st.session_state.pdf_stats['words']:,}",
                    delta=None
                )
            
            with col3:
                st.metric(
                    label="🔤 Characters",
                    value=f"{st.session_state.pdf_stats['characters']:,}",
                    delta=None
                )
            
            with col4:
                st.metric(
                    label="📑 Sections",
                    value=st.session_state.pdf_stats['sections'],
                    delta=None
                )
            
            # Reading time estimation
            avg_wpm = 200
            reading_time = st.session_state.pdf_stats['words'] / avg_wpm
            
            st.markdown("### ⏱️ Reading Statistics")
            col1, col2 = st.columns(2)
            
            with col1:
                st.info(f"**Estimated Reading Time:** {reading_time:.1f} minutes")
            
            with col2:
                difficulty = "Easy" if st.session_state.pdf_stats['words'] < 5000 else "Medium" if st.session_state.pdf_stats['words'] < 15000 else "Challenging"
                st.info(f"**Document Complexity:** {difficulty}")
            
            # Usage analytics
            if st.session_state.chat_history:
                st.markdown("### 📊 Usage Analytics")
                
                # Questions asked over time
                questions_df = pd.DataFrame(st.session_state.chat_history)
                questions_df['date'] = pd.to_datetime(questions_df['timestamp']).dt.date
                daily_questions = questions_df.groupby('date').size().reset_index(name='questions')
                
                fig = px.line(
                    daily_questions, 
                    x='date', 
                    y='questions',
                    title='Questions Asked Over Time',
                    markers=True
                )
                st.plotly_chart(fig, use_container_width=True)
    
    with tab6:
        st.markdown("## 📜 Chat History")
        
        if st.session_state.chat_history:
            col1, col2 = st.columns([4, 1])
            with col2:
                if st.button("🗑️ Clear History", type="secondary"):
                    st.session_state.chat_history = []
                    st.rerun()
            
            st.markdown(f"### 💬 Recent Questions ({len(st.session_state.chat_history)} total)")
            
            for i, item in enumerate(reversed(st.session_state.chat_history[-10:]), 1):
                with st.expander(f"Q{i}: {item['question'][:60]}... [{item['timestamp'].strftime('%H:%M:%S')}]"):
                    st.markdown("**Question:**")
                    st.write(item['question'])
                    st.markdown("**Answer:**")
                    st.write(item['answer'])
                    if 'context' in item:
                        st.markdown("**Context Used:**")
                        st.text(item['context'])
                    
                    # Export individual Q&A
                    qa_data = {
                        'question': item['question'],
                        'answer': item['answer'],
                        'timestamp': item['timestamp'].isoformat()
                    }
                    st.download_button(
                        label="📥 Export Q&A",
                        data=json.dumps(qa_data, indent=2),
                        file_name=f"qa_{i}.json",
                        mime="application/json",
                        key=f"export_{i}"
                    )
            
            # Export all history
            if len(st.session_state.chat_history) > 0:
                all_history = []
                for item in st.session_state.chat_history:
                    all_history.append({
                        'question': item['question'],
                        'answer': item['answer'],
                        'timestamp': item['timestamp'].isoformat()
                    })
                
                st.download_button(
                    label="📥 Export All History",
                    data=json.dumps(all_history, indent=2),
                    file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )
        else:
            st.info("💡 No questions asked yet. Go to the Q&A Chat tab to start!")

else:
    # Welcome screen
    st.markdown("""
    <div class="feature-card">
        <h3 style="color: #667eea;">🚀 Getting Started</h3>
        <p style="color: #495057;">Welcome to StudyMate! Follow these steps to begin:</p>
        <ol style="color: #495057;">
            <li><strong>Load the AI Model:</strong> Click "Load IBM Granite Model" in the sidebar</li>
            <li><strong>Upload Your PDF:</strong> Upload your study material using the file uploader</li>
            <li><strong>Process Document:</strong> Click "Process PDF" to analyze your document</li>
            <li><strong>Start Learning:</strong> Use the tabs above to ask questions, get summaries, and more!</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
    
    # Feature highlights
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h4 style="color: #667eea;">💬 Smart Q&A</h4>
            <p style="color: #495057;">Ask questions about your PDF content and get accurate, contextual answers powered by IBM Granite AI.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h4 style="color: #667eea;">📝 Contextual Summaries</h4>
            <p style="color: #495057;">Generate intelligent summaries of specific sections or topics within your documents.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <h4 style="color: #667eea;">📚 Study Tools</h4>
            <p style="color: #495057;">Extract key topics, generate study questions, and track your learning progress.</p>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>🎓 StudyMate - Powered by IBM Granite AI Model | Built with ❤️ using Streamlit</p>
</div>
""", unsafe_allow_html=True)