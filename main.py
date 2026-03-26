import streamlit as st
import pandas as pd
import numpy as np
import os

from app.preprocessing import parse_whatsapp_chat
from features.stylometry import (
    extract_features, get_author_style_profiles,
    extract_author_emojis, extract_author_vocabulary,
)
from models.classifier import AuthorshipClassifier
from chat.generator import StyleGenerator
from app.visualizations import (
    plot_message_length_comparison, plot_emoji_usage, plot_punctuation_usage,
    plot_confusion_matrix, plot_feature_importance, plot_style_radar,
    plot_vocabulary_richness,
)

# ─── Page Config ─────────────────────────────────────────
st.set_page_config(
    page_title="Stylometry Chat AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }
    .metric-card {
        background: linear-gradient(135deg, #1a1d23 0%, #2d1f3d 100%);
        border: 1px solid #333;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin: 5px 0;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #6366f1, #8b5cf6, #a855f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #aaa;
        margin-top: 4px;
    }
    .author-badge {
        display: inline-block;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        color: white;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 2px;
    }
    .confidence-bar {
        height: 8px;
        border-radius: 4px;
        background: #1a1d23;
        overflow: hidden;
        margin-top: 6px;
    }
    .confidence-fill {
        height: 100%;
        border-radius: 4px;
        background: linear-gradient(90deg, #6366f1, #a855f7);
    }
</style>
""", unsafe_allow_html=True)

# ─── Title ───────────────────────────────────────────────
st.markdown("""
# 🔍 Stylometry Chat AI
**Authorship Attribution & Personalized Chat Generation**
*Analyze writing styles, predict who wrote a message, and generate style-mimicking replies.*
""")

# ─── Session State Init ─────────────────────────────────
for key, default in {
    'model_trained': False,
    'features_df': None,
    'classifier': None,
    'style_gen': None,
    'chat_history': [],
    'raw_df': None,
    'accuracy': 0.0,
    'cv_scores': None,
    'confusion_matrix': None,
    'classes': None,
    'report': None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Sidebar ─────────────────────────────────────────────
with st.sidebar:
    st.header("📁 Upload Dataset")
    uploaded_file = st.file_uploader(
        "Upload WhatsApp Chat (.txt)",
        type=["txt"],
        help="Export your WhatsApp chat (without media) and upload the .txt file."
    )

    if uploaded_file is not None:
        content = uploaded_file.getvalue().decode("utf-8")
        st.success("✅ File uploaded!")

        st.markdown("---")
        st.subheader("⚙️ Model Settings")
        model_type = st.selectbox(
            "Classifier Type",
            ['rf', 'ensemble', 'lr', 'svm', 'gbm'],
            index=0,
            help="RF = fast & accurate. Ensemble = RF+LR+SVM combined. LR = fastest. GBM = slower but strong."
        )

        st.markdown("---")
        st.subheader("🤖 AI Chat Engine")
        ai_provider = st.radio("Choose Engine", ["Groq", "Grok", "Gemini"], index=0, horizontal=True)
        
        default_key = st.session_state.get('ai_api_key', '')
        # Determine placeholder based on provider
        p_hold = "gsk-..." if ai_provider == "Groq" else ("xai-..." if ai_provider == "Grok" else "AIza...")
        
        api_key = st.text_input(
            f"{ai_provider} API Key",
            type="password",
            value=default_key,
            help=f"Get a key for {ai_provider} and paste it here.",
            placeholder=p_hold
        )
        if api_key:
            st.session_state.ai_api_key = api_key
            st.session_state.ai_provider = ai_provider.lower()
            st.caption(f"🟢 {ai_provider} enabled")
        else:
            st.caption("🟡 No key — using Markov fallback")

        if st.button("🚀 Process & Train", type="primary", use_container_width=True):
            with st.spinner("Parsing WhatsApp data..."):
                df = parse_whatsapp_chat(content)

            if df.empty:
                st.error("❌ Could not parse. Ensure it's a valid WhatsApp export.")
            else:
                st.info(f"📊 Parsed **{len(df)}** messages from **{df['Author'].nunique()}** authors.")
                st.session_state.raw_df = df

                with st.spinner("Extracting stylometric features (30+ features)..."):
                    features_df = extract_features(df)
                    # Filter authors with too few messages
                    author_counts = features_df['Author'].value_counts()
                    valid_authors = author_counts[author_counts > 1].index
                    features_df = features_df[features_df['Author'].isin(valid_authors)]
                    st.session_state.features_df = features_df

                with st.spinner(f"Training {model_type.upper()} classifier with TF-IDF n-grams..."):
                    classifier = AuthorshipClassifier(model_type=model_type)
                    result = classifier.train_and_evaluate(features_df)
                    acc, cm, classes, cv_scores, report = result

                    st.session_state.classifier = classifier
                    st.session_state.model_trained = True
                    st.session_state.accuracy = acc
                    st.session_state.cv_scores = cv_scores
                    st.session_state.confusion_matrix = cm
                    st.session_state.classes = classes
                    st.session_state.report = report

                with st.spinner("Building chat generator + style profiles..."):
                    profiles = get_author_style_profiles(features_df)
                    style_gen = StyleGenerator(profiles, df)
                    
                    # Wire up LLM if API key is available
                    api_key = st.session_state.get('ai_api_key', '')
                    provider = st.session_state.get('ai_provider', 'grok')
                    if api_key:
                        ok, info = style_gen.set_api_key(api_key, provider=provider)
                        if ok:
                            st.session_state.ai_enabled = True
                            st.session_state.ai_model_info = info
                            st.info(f"🚀 Connected to **{info}** ({provider.title()})")
                        else:
                            st.error(f"❌ {provider.title()} Error: {info[:100]}...")
                            st.session_state.ai_enabled = False
                    else:
                        st.session_state.ai_enabled = False
                    
                    st.session_state.style_gen = style_gen
                    st.session_state.valid_authors = list(valid_authors)

                st.success(f"✅ Done! Training Accuracy: **{acc:.2%}**")
                if cv_scores is not None and cv_scores.mean() > 0:
                    st.info(f"📈 Cross-Val: **{cv_scores.mean():.2%}** ± {cv_scores.std():.2%}")


    # ── Sidebar info ──────────────────────────────────
    st.markdown("---")
    st.caption("Built with Streamlit • ML-powered Stylometry")


# ─── Main Content ────────────────────────────────────────
if st.session_state.model_trained:

    # ── Metrics row ───────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{st.session_state.accuracy:.1%}</div>
            <div class="metric-label">Training Accuracy</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        cv = st.session_state.cv_scores
        cv_display = f"{cv.mean():.1%}" if cv is not None and cv.mean() > 0 else "N/A"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{cv_display}</div>
            <div class="metric-label">Cross-Val Score</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        n_feats = len(st.session_state.classifier.feature_names or [])
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{n_feats}</div>
            <div class="metric-label">Features Used</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        n_authors = len(st.session_state.valid_authors)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{n_authors}</div>
            <div class="metric-label">Authors Detected</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("")

    # ── Tabs ──────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "💬 Chat Generator",
        "🎯 Authorship Prediction",
        "📊 Visualizations",
        "🧬 Model Details",
    ])

    # ── Tab 1: Chat ──────────────────────────────────
    with tab1:
        st.header("💬 Style-Mimicking Chat")
        # Show which engine is active
        if st.session_state.get('ai_enabled'):
            prov = st.session_state.get('ai_provider', 'unknown').title()
            model = st.session_state.get('ai_model_info', 'active')
            st.success(f"🤖 **{prov} ({model})** is generating replies → ML fingerprint applied")
        else:
            st.warning("🟡 **Markov fallback** — add a Grok/Gemini key in sidebar for smart AI replies")
        selected_author = st.selectbox(
            "Select person to chat as →",
            st.session_state.valid_authors,
            help="The AI will respond in this person's writing style."
        )

        # Show author style profile
        profile = st.session_state.style_gen.profiles.get(selected_author)
        if profile:
            with st.expander(f"📝 {selected_author}'s Style Profile", expanded=False):
                pcol1, pcol2, pcol3 = st.columns(3)
                with pcol1:
                    st.metric("Total Messages", profile.total)
                    st.metric("Caps Style", profile.caps_style.title())
                with pcol2:
                    fav_e = ' '.join(profile.fav_emojis[:3]) if profile.fav_emojis else 'None'
                    st.metric("Fav Emojis", fav_e)
                    st.metric("Fav Ending", profile.fav_punctuation or 'None')
                with pcol3:
                    fillers = ', '.join(profile.filler_words[:5]) if profile.filler_words else 'None'
                    st.metric("Filler Words", fillers)
                    vocab_size = len(profile.vocab) if hasattr(profile, 'vocab') else 0
                    st.metric("Vocab Size", vocab_size)

        # Clear chat
        col1, col2 = st.columns([8, 1])
        with col2:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

        # Chat history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if "author_label" in msg:
                    st.caption(f"Mimicking: {msg['author_label']} | Mood: {msg.get('mood', '?')} | Type: {msg.get('msg_type', '?')}")

        # Chat input
        if user_input := st.chat_input("Say something..."):
            with st.chat_message("user"):
                st.write(user_input)
            st.session_state.chat_history.append({"role": "user", "content": user_input})

            result = st.session_state.style_gen.generate_reply(
                user_input, selected_author, chat_history=st.session_state.chat_history
            )
            styled_reply, detected_mood, msg_type = result

            with st.chat_message("assistant"):
                st.write(styled_reply)
                st.caption(f"Mimicking: {selected_author} | Mood: {detected_mood} | Type: {msg_type}")
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": styled_reply,
                "author_label": selected_author,
                "mood": detected_mood,
                "msg_type": msg_type,
            })

    # ── Tab 2: Prediction ────────────────────────────
    with tab2:
        st.header("🎯 Authorship Prediction")
        st.markdown("Type a message and the model predicts who wrote it based on writing style.")

        test_msg = st.text_area("✍️ Test Message:", height=100, placeholder="Type a message here...")
        if st.button("🔮 Predict Author", type="primary"):
            if test_msg.strip():
                temp_df = pd.DataFrame([{"Author": "Unknown", "Message": test_msg}])
                feats = extract_features(temp_df)

                pred_result = st.session_state.classifier.predict(feats, return_proba=True)
                if isinstance(pred_result, tuple):
                    pred, proba = pred_result
                    st.success(f"### Predicted Author: **{pred[0]}**")

                    # Confidence breakdown
                    st.markdown("#### Confidence Scores:")
                    classes = st.session_state.classifier.classes_
                    proba_dict = {cls: prob for cls, prob in zip(classes, proba[0])}
                    sorted_proba = sorted(proba_dict.items(), key=lambda x: x[1], reverse=True)

                    for author, prob in sorted_proba:
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.progress(float(prob), text=f"{author}")
                        with col2:
                            st.write(f"**{prob:.1%}**")
                else:
                    pred = pred_result
                    st.success(f"### Predicted Author: **{pred[0]}**")
            else:
                st.warning("Please type a message first.")

    # ── Tab 3: Visualizations ────────────────────────
    with tab3:
        st.header("📊 Stylometry Visualizations")
        features_df = st.session_state.features_df

        vcol1, vcol2 = st.columns(2)
        with vcol1:
            st.subheader("Message Length Distribution")
            st.pyplot(plot_message_length_comparison(features_df))
        with vcol2:
            st.subheader("Emoji Usage")
            st.pyplot(plot_emoji_usage(features_df))

        vcol3, vcol4 = st.columns(2)
        with vcol3:
            st.subheader("Punctuation Usage")
            st.pyplot(plot_punctuation_usage(features_df))
        with vcol4:
            st.subheader("Vocabulary Richness")
            st.pyplot(plot_vocabulary_richness(features_df))

        # Style radar
        profiles = get_author_style_profiles(features_df)
        st.subheader("🕸️ Author Style Profiles (Radar)")
        st.pyplot(plot_style_radar(profiles))

        # Confusion matrix
        if st.session_state.confusion_matrix is not None:
            st.subheader("🔥 Confusion Matrix")
            st.pyplot(plot_confusion_matrix(
                st.session_state.confusion_matrix,
                st.session_state.classes,
            ))

    # ── Tab 4: Model Details ─────────────────────────
    with tab4:
        st.header("🧬 Model Details")

        classifier = st.session_state.classifier

        # Classification report
        if st.session_state.report:
            st.subheader("📋 Per-Class Metrics")
            report = st.session_state.report
            rows = []
            for cls in st.session_state.classes:
                if cls in report:
                    rows.append({
                        'Author': cls,
                        'Precision': f"{report[cls]['precision']:.2%}",
                        'Recall': f"{report[cls]['recall']:.2%}",
                        'F1-Score': f"{report[cls]['f1-score']:.2%}",
                        'Support': int(report[cls]['support']),
                    })
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Feature importances
        if classifier.feature_importances_ is not None:
            st.subheader("📊 Feature Importances")
            n_feats = min(len(classifier.feature_names), len(classifier.feature_importances_))
            st.pyplot(plot_feature_importance(
                classifier.feature_names[:n_feats],
                classifier.feature_importances_[:n_feats],
                top_n=15,
            ))

        # Cross-validation details
        if st.session_state.cv_scores is not None and st.session_state.cv_scores.mean() > 0:
            st.subheader("📈 Cross-Validation Scores")
            cv = st.session_state.cv_scores
            cv_df = pd.DataFrame({
                'Fold': [f'Fold {i+1}' for i in range(len(cv))],
                'Accuracy': [f'{s:.2%}' for s in cv],
            })
            st.dataframe(cv_df, use_container_width=True, hide_index=True)
            st.metric("Mean ± Std", f"{cv.mean():.2%} ± {cv.std():.2%}")

        # Model info
        st.subheader("ℹ️ Model Info")
        st.json({
            'Model Type': classifier.model_type.upper(),
            'Total Features': len(classifier.feature_names or []),
            'Classes': list(st.session_state.classes),
            'Training Samples': len(st.session_state.features_df),
        })

else:
    # ── Landing page ──────────────────────────────────
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        ### 🔬 Stylometric Analysis
        30+ features including vocabulary richness, typing patterns, character n-grams, and Hinglish detection.
        """)
    with col2:
        st.markdown("""
        ### 🤖 ML Pipeline
        Ensemble classifier (RF + GBM + SVM + LR) with TF-IDF n-grams and cross-validation.
        """)
    with col3:
        st.markdown("""
        ### 💬 Smart Chat
        Style-mimicking responses with mood detection, personality modeling, and contextual retrieval.
        """)
    st.info("👈 Upload a WhatsApp chat export from the sidebar to begin!")
