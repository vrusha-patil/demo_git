import streamlit as st
import fitz  # PyMuPDF
import os
import time
import json
from groq import Groq

# ==========================================
# CONFIGURATION & API KEY
# ==========================================
# REPLACE THE STRING BELOW WITH YOUR ACTUAL GROQ API KEY
GROQ_API_KEY = "GROQ_API_KEYYOUR_API_KEY_HERE"

# ==========================================
# PAGE SETUP & PREMIUM DARK THEME (CSS)
# ==========================================
st.set_page_config(page_title="AI PDF Summarizer", page_icon="📄", layout="centered")

st.markdown(f"""
    <style>
    /* Main App Background */
    .stApp {{
        background-color: #0F172A;
        color: #FFFFFF;
        font-family: 'Inter', sans-serif;
    }}

    /* Global Typography */
    h1, h2, h3 {{
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }}
    
    p {{
        color: #CBD5E1 !important;
    }}

    /* Step Containers */
    .step-card {{
        background-color: #1E293B;
        padding: 2rem;
        border-radius: 16px;
        border: 1px solid #334155;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
        margin-bottom: 2rem;
    }}

    /* Document Info Cards */
    .info-card-container {{
        display: flex;
        gap: 1rem;
        margin: 1.5rem 0;
    }}
    .info-card {{
        flex: 1;
        background: #1E293B;
        border: 1px solid #334155;
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        transition: transform 0.2s;
    }}
    .info-card:hover {{
        transform: translateY(-5px);
        border-color: #3B82F6;
    }}
    .info-val {{
        font-size: 1.5rem;
        font-weight: bold;
        color: #3B82F6;
        display: block;
    }}
    .info-label {{
        font-size: 0.8rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }}

    /* Buttons */
    .stButton>button {{
        background: #3B82F6 !important;
        color: white !important;
        border: none !important;
        padding: 0.75rem 2rem !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        width: 100% !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 6px -1px rgba(59, 130, 246, 0.5) !important;
    }}
    .stButton>button:hover {{
        background: #2563EB !important;
        box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.6) !important;
        transform: translateY(-2px);
    }}

    /* Success Message */
    .success-card {{
        background-color: rgba(34, 197, 94, 0.1);
        border: 1px solid #22C55E;
        color: #22C55E;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        margin: 1rem 0;
    }}

    /* AI Summary Output Card */
    .summary-container {{
        background-color: #1E293B;
        padding: 2.5rem;
        border-radius: 16px;
        border-left: 4px solid #3B82F6;
        line-height: 1.8;
        font-size: 1.05rem;
        color: #F8FAFC;
        margin-top: 2rem;
    }}

    /* Footer */
    .footer {{
        text-align: center;
        color: #64748B;
        font-size: 0.85rem;
        margin-top: 4rem;
        padding-bottom: 2rem;
    }}

    /* Hide default Streamlit decoration */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}
    </style>
""", unsafe_allow_html=True)

# ==========================================
# CORE LOGIC FUNCTIONS
# ==========================================

def extract_pdf_text(file):
    """Extracts text from uploaded PDF using PyMuPDF."""
    try:
        doc = fitz.open(stream=file.read(), filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        if not text.strip():
            return None, len(doc)
        return text, len(doc)
    except Exception:
        return "ERROR", 0

def calculate_statistics(text, page_count):
    """Calculates word count and estimated reading time."""
    word_count = len(text.split())
    reading_time = max(1, round(word_count / 200))
    return word_count, reading_time

def generate_summary(text, length_option):
    """Sends prompt to Groq API using the latest Llama 3.1 model."""
    if GROQ_API_KEY == "PUT_YOUR_GROQ_API_KEY_HERE" or not GROQ_API_KEY:
        st.error("❌ Invalid Groq API Key. Please update app.py with your key.")
        return None

    try:
        client = Groq(api_key=GROQ_API_KEY)
        
        if length_option == "Short Summary":
            prompt_instr = "Summarize the following text into 3 to 5 concise bullet points."
        elif length_option == "Medium Summary":
            prompt_instr = "Summarize the following text into 3 to 5 detailed paragraphs."
        else: # Long Summary
            prompt_instr = "Provide a detailed, structured executive summary with clear headings, sub-headings, and a concluding synthesis."

        # Truncate text to avoid context window issues
        context_text = text[:30000] 

        response = client.chat.completions.create(
            # UPDATED MODEL: llama-3.1-8b-instant
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are a professional document analyst and summarizer."},
                {"role": "user", "content": f"{prompt_instr}\n\nDocument Content:\n{context_text}"}
            ],
            temperature=0.5,
        )
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"❌ Error during AI generation: {str(e)}")
        return None

# ==========================================
# UI LAYOUT
# ==========================================

st.markdown("<h1 style='text-align: center; margin-bottom: 0;'>📄 AI PDF Summarizer</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 1.1rem;'>Summarize PDF reports, books, essays, notes and study materials using AI.</p>", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# Step 1: Upload
st.markdown("### Step 1: Upload Document")
uploaded_file = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")

if uploaded_file:
    with st.spinner("🔍 Reading document..."):
        # Reset file pointer for re-reading if necessary
        uploaded_file.seek(0)
        full_text, pages = extract_pdf_text(uploaded_file)
    
    if full_text == "ERROR":
        st.error("❌ Unable to read PDF. The file might be corrupted.")
    elif full_text is None:
        st.warning("❌ This PDF does not contain readable text (it might be a scanned image).")
    else:
        st.markdown('<div class="success-card">✅ PDF Uploaded Successfully</div>', unsafe_allow_html=True)
        
        words, r_time = calculate_statistics(full_text, pages)
        
        st.markdown(f"""
            <div class="info-card-container">
                <div class="info-card">
                    <span class="info-label">📄 Pages</span>
                    <span class="info-val">{pages}</span>
                </div>
                <div class="info-card">
                    <span class="info-label">📝 Total Words</span>
                    <span class="info-val">{words:,}</span>
                </div>
                <div class="info-card">
                    <span class="info-label">⏱ Reading Time</span>
                    <span class="info-val">{r_time} min</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

        # Step 2: Length Selection
        st.markdown("### Step 2: Choose Summary Length")
        length = st.select_slider(
            "Select Depth",
            options=["Short Summary", "Medium Summary", "Long Summary"],
            value="Medium Summary",
            label_visibility="collapsed"
        )
        
        desc_col1, desc_col2, desc_col3 = st.columns(3)
        with desc_col1: st.caption("🔹 3–5 bullet points")
        with desc_col2: st.caption("🔹 3–5 paragraphs")
        with desc_col3: st.caption("🔹 Detailed & structured")

        st.markdown("<br>", unsafe_allow_html=True)

        # Step 3: Generate
        if st.button("✨ Generate Summary"):
            with st.spinner("AI is understanding the context..."):
                summary_text = generate_summary(full_text, length)
            
            if summary_text:
                st.markdown("### 📝 AI Summary")
                st.markdown(f'<div class="summary-container">{summary_text}</div>', unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                st.download_button(
                    label="📥 Download Summary",
                    data=summary_text,
                    file_name="summary.txt",
                    mime="text/plain"
                )
                st.balloons()

# Footer
st.markdown("""
    <div class="footer">
        Powered by Streamlit • Groq AI • PyMuPDF<br>
        Built for Professional Accuracy
    </div>
""", unsafe_allow_html=True)