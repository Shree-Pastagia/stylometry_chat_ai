import streamlit as st
import pandas as pd
import os
from app.preprocessing import parse_whatsapp_chat
from features.stylometry import extract_features, get_author_style_profiles, extract_author_emojis, extract_author_vocabulary
from models.classifier import AuthorshipClassifier
from chat.generator import StyleGenerator
from app.visualizations import plot_message_length_comparison, plot_emoji_usage, plot_punctuation_usage

st.set_page_config(page_title="Stylometry Chat AI", layout="wide")

st.title("Authorship Attribution & Personalized Chat Generation")
st.markdown("Analyze WhatsApp chats, predict authorship based on stylometry, and generate style-mimicking replies.")

st.sidebar.header("1. Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload WhatsApp Chat (.txt)", type=["txt"])

if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'features_df' not in st.session_state:
    st.session_state.features_df = None
if 'classifier' not in st.session_state:
    st.session_state.classifier = None
if 'style_gen' not in st.session_state:
    st.session_state.style_gen = None

if uploaded_file is not None:
    # Read text 
    content = uploaded_file.getvalue().decode("utf-8")
    st.sidebar.success("File uploaded successfully!")
    
    if st.sidebar.button("Process & Train Models"):
        with st.spinner("Parsing WhatsApp data..."):
            df = parse_whatsapp_chat(content)
        
        if df.empty:
            st.error("Could not parse dataset. Please ensure it's a valid WhatsApp export.")
        else:
            st.write(f"Parsed {len(df)} valid messages.")
            with st.spinner("Extracting Stylometric Features..."):
                features_df = extract_features(df)
                
                # Filter authors with very few messages to keep the dropdown clean
                author_counts = features_df['Author'].value_counts()
                valid_authors = author_counts[author_counts > 1].index
                features_df = features_df[features_df['Author'].isin(valid_authors)]
                st.session_state.features_df = features_df
                
            st.write("Training Models...")
            classifier = AuthorshipClassifier(model_type='rf')
            acc, cm, classes = classifier.train_and_evaluate(features_df)
            
            # Save classifier
            st.session_state.classifier = classifier
            st.session_state.model_trained = True
            
            # Prepare chat generator
            profiles = get_author_style_profiles(features_df)
            
            style_gen = StyleGenerator(profiles, df)
            st.session_state.style_gen = style_gen
            st.session_state.valid_authors = list(valid_authors)
            
            st.success(f"Model Trained Successfully! Accuracy: {acc:.2f}")

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

if st.session_state.model_trained:
    tab1, tab2, tab3 = st.tabs(["Chat Generator", "Authorship Prediction", "Visualizations"])
    
    with tab1:
        st.header("Chat Session")
        selected_author = st.selectbox("Select Person to Chat With", st.session_state.valid_authors)
        
        # Clear chat button
        col1, col2 = st.columns([8, 1])
        with col2:
            if st.button("Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()
                
        # Display chat history in proper bubbles
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if "author_label" in msg:
                    st.caption(f"Mimicking: {msg['author_label']}")
        
        # Proper chat input bar
        if user_input := st.chat_input("Say something..."):
            # Render user message
            with st.chat_message("user"):
                st.write(user_input)
            st.session_state.chat_history.append({"role": "user", "content": user_input})
            
            # Generate responses using mood-aware + context-aware retrieval + Markov style
            result = st.session_state.style_gen.generate_reply(
                user_input, selected_author, chat_history=st.session_state.chat_history
            )
            styled_reply, detected_mood, msg_type = result
            
            # Render AI styled message
            with st.chat_message("assistant"):
                st.write(styled_reply)
                st.caption(f"Mimicking: {selected_author} | Mood: {detected_mood} | Type: {msg_type}")
            st.session_state.chat_history.append({
                "role": "assistant", 
                "content": styled_reply, 
                "author_label": selected_author
            })

    with tab2:
        st.header("Authorship Prediction")
        st.markdown("Type a message below and the model will predict who wrote it based on their style.")
        
        test_msg = st.text_area("Test Message:")
        if st.button("Predict Author"):
            if test_msg:
                # Extract features for a single message
                temp_df = pd.DataFrame([{"Author": "Unknown", "Message": test_msg}])
                feats = extract_features(temp_df)
                
                pred = st.session_state.classifier.predict(feats)
                st.info(f"The model predicts this message was written by: **{pred[0]}**")
                
    with tab3:
        st.header("Stylometry Visualizations")
        features_df = st.session_state.features_df
        
        if st.button("Show Visualizations"):
            st.pyplot(plot_message_length_comparison(features_df))
            st.pyplot(plot_emoji_usage(features_df))
            st.pyplot(plot_punctuation_usage(features_df))

else:
    st.info("Upload a dataset from the sidebar and click 'Process & Train Models' to begin.")
